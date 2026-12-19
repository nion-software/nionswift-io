from __future__ import annotations

import itertools
import math
import pathlib
import tempfile
import typing
import unittest

import numpy
import numpy.typing

from nion.io.DM_IO import StoredArray


class TestStoredArrayView(unittest.TestCase):

    def test_view_reads_parts(self) -> None:
        # Each case is the shape of the array as it is stored, and the axes which the view moves.
        cases = (
            ((64,), None),
            ((3, 2, 4, 5), None),
            ((40, 9), (0, 1)),  # spectra, stored with their energy axis first
            ((40, 3, 5), (0, 2)),  # a spectrum image, stored with its energy axis first
        )
        dtypes = (numpy.float32, numpy.complex64, numpy.int16)
        # Use spectra longer than the rows which the view transposes at a time, and not a multiple of them.
        for (data_shape, move_axis), dtype in itertools.product(cases, dtypes):
            with self.subTest(data_shape=data_shape, move_axis=move_axis, dtype=dtype), tempfile.TemporaryDirectory() as directory:
                file_path = pathlib.Path(directory) / "data.raw"
                # Give each element its own value, so that a test sees data read from the wrong place, and store the
                # array after a header, as a file format does.
                stored: numpy.typing.NDArray[typing.Any] = numpy.arange(math.prod(data_shape)).reshape(data_shape).astype(dtype)
                file_path.write_bytes(b"header" + stored.tobytes())
                view = StoredArray.StoredArrayView(file_path, 6, data_shape, dtype, move_axis)
                data = numpy.moveaxis(stored, move_axis[0], move_axis[1]) if move_axis else stored
                self.assertEqual(data.shape, view.shape)
                self.assertTrue(numpy.array_equal(data, numpy.asarray(view)))
                # Read ahead the whole array, then three rows at a time, then less than the two rows which a run reads.
                row_bytes = math.prod(data.shape[1:]) * data.itemsize
                for moved_read_bytes in (StoredArray.MOVED_READ_BYTES, 3 * row_bytes, row_bytes):
                    view.moved_read_bytes = moved_read_bytes
                    # Read runs of two rows in order, as a copy in parts does, so that some runs span two blocks.
                    self.assertTrue(numpy.array_equal(data, numpy.concatenate([view[start:start + 2] for start in range(0, data.shape[0], 2)])))
                    for start in range(data.shape[0]):
                        self.assertTrue(numpy.array_equal(data[start:start + 2], view[start:start + 2]))
                        self.assertTrue(numpy.array_equal(data[start], view[start]))
                        self.assertTrue(numpy.array_equal(data[-start - 1], view[-start - 1]))
                # Read with a conversion, as Swift's data handle does.
                converted_part = view.__getitem__(slice(1, 3), numpy.complex128)
                self.assertEqual(numpy.complex128, converted_part.dtype)
                self.assertTrue(numpy.array_equal(data[1:3], converted_part))
                # Release the view before the directory is deleted, since Windows refuses to delete a file which is open.
                del view

    def test_view_of_truncated_file_fails(self) -> None:
        # A file which ends inside the array, as a copy which stopped early does.
        with tempfile.TemporaryDirectory() as directory:
            file_path = pathlib.Path(directory) / "data.raw"
            file_path.write_bytes(numpy.arange(9, dtype=numpy.float32).tobytes())
            with self.assertRaises(EOFError):
                StoredArray.StoredArrayView(file_path, 0, (2, 5), numpy.float32)


if __name__ == "__main__":
    unittest.main()
