"""
    A module for a view which reads parts of an array stored in a file, and may move its first axis.
"""
from __future__ import annotations

import math
import operator
import pathlib
import threading
import typing
import weakref

import numpy
import numpy.typing


_NDArray = numpy.typing.NDArray[typing.Any]

# the default moved_read_bytes of a view.
MOVED_READ_BYTES = 512 * 1024 * 1024


class StoredArrayView:
    """A read-only view of an array stored contiguously in a file, which reads each part of the array from the file when it is indexed.

    The array starts at offset in the file at file_path, and has data_shape and dtype in C order. move_axis, if provided,
    moves the first axis of the array to its last, as numpy.moveaxis does, and is (0, len(data_shape) - 1). Indexing
    returns a new array.

    When the first axis is moved, a row of the view is a slice of the second axis of the array, which the view reads as one
    run of items from each index of the first axis of the array. So that it reads the file in fewer, longer runs, the view
    reads ahead a block of rows, with the axes of the array, of up to moved_read_bytes, and keeps the block until it returns
    the last of its rows.

    The view keeps the file open until it is released.

    Raises EOFError if the file ends before the array does.
    """

    def __init__(self, file_path: pathlib.Path, offset: int, data_shape: typing.Sequence[int], dtype: numpy.typing.DTypeLike,
                 move_axis: tuple[int, int] | None = None) -> None:
        assert move_axis is None or move_axis == (0, len(data_shape) - 1), f"{move_axis=} {data_shape=}"
        self.__offset = offset
        self.__data_shape = tuple(data_shape)
        self.__dtype = numpy.dtype(dtype)
        self.__move_axis = move_axis
        self.__shape = self.__data_shape[1:] + self.__data_shape[:1] if move_axis is not None else self.__data_shape
        # check the size of the file before opening it, so that a reader fails before a caller starts to store the array, and
        # a view which fails leaves no file open.
        if file_path.stat().st_size < offset + math.prod(self.__data_shape) * self.__dtype.itemsize:
            raise EOFError("The file ends before the data does.")
        # read without a buffer, since each read is a whole run of items, which a buffer would only copy.
        self.__file = open(file_path, "rb", buffering=0)
        weakref.finalize(self, self.__file.close)

        # the most bytes which the view reads ahead when the first axis is moved. the read-ahead suits rows read in order, as
        # a copy in parts reads them, since each row read outside the block reads a new block of up to this many bytes.
        self.moved_read_bytes = MOVED_READ_BYTES

        # the block holds the rows which the view read ahead, with the axes of the array, from the row at block_start. the
        # lock protects the block, and the position of the file, which each read moves, from reads on other threads; it is
        # reentrant, since a read of the block reads the file.
        self.__block: _NDArray | None = None
        self.__block_start = 0
        self.__lock = threading.RLock()

    def __repr__(self) -> str:
        return f"<StoredArrayView {self.shape} {self.dtype}>"

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the view."""
        return self.__shape

    @property
    def dtype(self) -> numpy.dtype[typing.Any]:
        """Return the dtype of the array."""
        return self.__dtype

    def __len__(self) -> int:
        return self.__shape[0]

    # the key is anything numpy accepts as a basic index; new_dtype converts the result, as an h5py dataset's does.
    def __getitem__(self, key: typing.Any, new_dtype: numpy.typing.DTypeLike | None = None) -> typing.Any:
        keys = key if isinstance(key, tuple) else (key,)
        first_key = keys[0] if keys else slice(None)
        # read the rows of the first axis which the key selects, then index the rest in memory.
        if isinstance(first_key, slice) and first_key.step in (None, 1):
            start, stop, _ = first_key.indices(self.__shape[0])
            part = self.__read_rows(start, max(start, stop))[(slice(None),) + keys[1:]]
        elif isinstance(first_key, (int, numpy.integer)):
            index = operator.index(first_key)
            index = index + self.__shape[0] if index < 0 else index
            if not 0 <= index < self.__shape[0]:
                raise IndexError(f"Index {first_key} is out of range for an axis of length {self.__shape[0]}.")
            part = self.__read_rows(index, index + 1)[(0,) + keys[1:]]
        else:
            part = self.__read_rows(0, self.__shape[0])[keys]
        if new_dtype is not None:
            part = part.astype(new_dtype)
        return numpy.ascontiguousarray(part) if isinstance(part, numpy.ndarray) else part

    def __array__(self, dtype: numpy.typing.DTypeLike | None = None, /, copy: bool | None = None) -> _NDArray:
        return self.__read_rows(0, self.__shape[0]).astype(dtype or self.__dtype, copy=False)

    # return the rows from start to stop of the first axis of the view, as a new array.
    def __read_rows(self, start: int, stop: int) -> _NDArray:
        if self.__move_axis is None:
            part = numpy.empty((stop - start,) + self.__data_shape[1:], self.__dtype)
            self.__read_items(part, start * math.prod(self.__data_shape[1:]))
            return part
        block, block_start = self.__read_block(start, stop)
        # move the first axis of the rows to their last by transposing the rows of the block as a 2D array, a few rows at a
        # time, since numpy transposes a large array several times faster that way than in one step.
        columns = math.prod(self.__data_shape[2:])
        part_2d = block.reshape((self.__data_shape[0], -1))[:, (start - block_start) * columns:(stop - block_start) * columns]
        rows = numpy.empty((stop - start,) + self.__data_shape[2:] + self.__data_shape[:1], self.__dtype)
        rows_2d = rows.reshape((-1, self.__data_shape[0]))
        for row in range(0, self.__data_shape[0], 16):
            rows_2d[:, row:row + 16] = part_2d[row:row + 16].T
        return rows

    # return the block which holds the rows from start to stop of the view, with the axes of the array, and the row of the
    # view at which the block starts, reading a new block if the current one doesn't hold them.
    def __read_block(self, start: int, stop: int) -> tuple[_NDArray, int]:
        with self.__lock:
            block = self.__block
            if block is None or not (self.__block_start <= start and stop <= self.__block_start + block.shape[1]):
                # release the block before reading the next one, so that the view holds one block at a time.
                self.__block = block = None
                row_bytes = max(1, self.__data_shape[0] * math.prod(self.__data_shape[2:]) * self.__dtype.itemsize)
                block_stop = min(self.__shape[0], max(stop, start + self.moved_read_bytes // row_bytes))
                # read the rows from each index of the first axis of the array.
                block = numpy.empty((self.__data_shape[0], block_stop - start) + self.__data_shape[2:], self.__dtype)
                for index in range(self.__data_shape[0]):
                    self.__read_items(block[index], index * math.prod(self.__data_shape[1:]) + start * math.prod(self.__data_shape[2:]))
                self.__block = block
                self.__block_start = start
            block_start = self.__block_start
            # release the block once the view returns its last row, since a copy in parts reads each row once, in order.
            if stop == block_start + block.shape[1]:
                self.__block = None
            return block, block_start

    # fill the contiguous array part with the items which start at the item at item_index.
    def __read_items(self, part: _NDArray, item_index: int) -> None:
        with self.__lock:
            self.__file.seek(self.__offset + item_index * self.__dtype.itemsize)
            byte_count = self.__file.readinto(memoryview(part).cast("B"))
        if byte_count != part.nbytes:
            raise EOFError("The file ends before the data does.")
