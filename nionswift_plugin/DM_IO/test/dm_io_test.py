# -*- coding: utf-8 -*-
from __future__ import annotations

import array
import datetime
import io
import itertools
import logging
import math
import pathlib
import pkgutil
import os
import unittest
import shutil
import tempfile
import types
import typing

import h5py
import numpy

from nion.io.DM_IO import parse_dm3
from nion.io.DM_IO import DM5IOHandler
from nion.io.DM_IO import dm3_image_utils
from nion.io.DM_IO import DM5Utils
from nion.io.DM_IO import StoredArray

from nion.data import Calibration
from nion.data import DataAndMetadata


def is_equal(r: typing.Any, data: typing.Any) -> bool:
    # we use this to compare the read and written data
    if isinstance(r, (list, tuple)):
        return len(r) == len(data) and all(is_equal(x, y) for x, y in zip(r, data))
    elif isinstance(r, dict):
        return r.keys() == data.keys() and all(is_equal(r[k], data[k]) for k in r)
    elif isinstance(r, array.array) and isinstance(data, parse_dm3.DataChunkWriter):
        return numpy.array_equal(numpy.array(r), data.data)
    else:
        return bool(r == data)


class TestParseDM3(unittest.TestCase):

    def check_write_then_read_matches(self, data: typing.Any, write_func: typing.Callable[..., typing.Any], read_func: typing.Callable[..., typing.Any], _assert: bool = True) -> typing.Any:
        # we confirm that reading a written element returns the same value
        s = io.BytesIO()
        header = write_func(s, data)
        s.seek(0)
        if header is not None:
            r, hy = read_func(s)
        else:
            r = read_func(s)
        if _assert:
            self.assertTrue(is_equal(r, data))
        return r

    def test_dm_read_struct_types(self) -> None:
        s = io.BytesIO()
        types = [2, 2, 2]
        parse_dm3.dm_write_struct_types(s, types)
        s.seek(0)
        in_types, headerlen = parse_dm3.dm_read_struct_types(s)
        self.assertEqual(in_types, types)

    def test_simpledata(self) -> None:
        self.check_write_then_read_matches(45, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('long')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('long')])
        self.check_write_then_read_matches(2**30, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('uint')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('uint')])
        self.check_write_then_read_matches(34.56, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('double')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('double')])

    def test_read_string(self) -> None:
        data = "MyString"
        ret = self.check_write_then_read_matches(data, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('array')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('array')], False)
        self.assertEqual(data, dm3_image_utils.fix_strings(ret))

    def test_array_simple(self) -> None:
        dat = parse_dm3.DataChunkWriter(numpy.array([0] * 256, dtype=numpy.int8))
        self.check_write_then_read_matches(dat, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('array')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('array')])

    def test_array_struct(self) -> None:
        dat = parse_dm3.StructArray(['h', 'h', 'h'])
        dat.raw_data = array.array('b', [0, 0] * 3 * 8)  # two bytes x 3 'h's x 8 elements
        self.check_write_then_read_matches(dat, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('array')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('array')])

    def test_tagdata(self) -> None:
        for d in [45, 2**30, 34.56, parse_dm3.DataChunkWriter(numpy.array([0] * 256, dtype=numpy.int8))]:
            self.check_write_then_read_matches(d, parse_dm3.dm_write_tag_data, parse_dm3.dm_read_tag_data)

    def test_tagroot_dict(self) -> None:
        mydata = dict[str, typing.Any]()
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_tag_root, parse_dm3.dm_read_tag_root)
        mydata = {"Bob": 45, "Henry": 67, "Joe": 56}
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_tag_root, parse_dm3.dm_read_tag_root)

    def test_tagroot_dict_complex(self) -> None:
        mydata = {"Bob": 45, "Henry": 67, "Joe": {
                  "hi": [34, 56, 78, 23], "Nope": 56.7, "d": parse_dm3.DataChunkWriter(numpy.array([0] * 32, dtype=numpy.uint16))}}
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_tag_root, parse_dm3.dm_read_tag_root)

    def test_tagroot_list(self) -> None:
        # note any strings here get converted to 'H' arrays!
        mydata = list[int]()
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_tag_root, parse_dm3.dm_read_tag_root)
        mydata = [45,  67,  56]
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_tag_root, parse_dm3.dm_read_tag_root)

    def test_struct(self) -> None:
        # note any strings here get converted to 'H' arrays!
        mydata = tuple[typing.Any]()
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('struct')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('struct')])
        mydata = (3, 4, 56.7)
        self.check_write_then_read_matches(mydata, parse_dm3.dm_write_types[parse_dm3.get_dmtype_for_name('struct')], parse_dm3.dm_read_types[parse_dm3.get_dmtype_for_name('struct')])

    def test_image(self) -> None:
        im = numpy.random.randint(low=0, high=65536, size=(32,), dtype=numpy.uint16)
        im_tag = {"Data": parse_dm3.DataChunkWriter(im),
                  "Dimensions": [23, 45]}
        s = io.BytesIO()
        parse_dm3.dm_write_tag_root(s, im_tag)
        s.seek(0)
        ret = parse_dm3.dm_read_tag_root(s)
        self.assertTrue(is_equal(ret["Data"], im_tag["Data"]))
        self.assertEqual(im_tag["Dimensions"], ret["Dimensions"])


class DMHandlerProtocol(typing.Protocol):
    @property
    def version(self) -> int:
        ...

    @property
    def max_chunk_items(self) -> int:
        ...

    @max_chunk_items.setter
    def max_chunk_items(self, value: int) -> None:
        ...

    def load_image(self, b_file: typing.BinaryIO) -> DataAndMetadata.DataAndMetadata:
        ...

    def save_image(self, data_and_metadata: DataAndMetadata.DataAndMetadata, file: typing.BinaryIO,
                   file_version: int) -> None:
        ...


class DM34Handler:
    def __init__(self, version: int) -> None:
        self.version: int = version

    def load_image(self, b_file: typing.BinaryIO) -> DataAndMetadata.DataAndMetadata:
        # write the file to disk, since the reader takes a path, and read its data whole, so that the file can be deleted.
        with tempfile.TemporaryDirectory() as directory:
            file_path = pathlib.Path(directory) / f"data.dm{self.version}"
            file_path.write_bytes(b_file.read())
            xdata = dm3_image_utils.load_image(file_path)
            xdata_whole = xdata.clone_with_data(numpy.asarray(xdata.data))
            # release the view before the directory is deleted, since Windows refuses to delete a file which is open.
            del xdata
        return xdata_whole

    def save_image(self, data_and_metadata: DataAndMetadata.DataAndMetadata, file: typing.BinaryIO,
                   file_version: int) -> None:
        return dm3_image_utils.save_image(data_and_metadata, file, file_version)

    @property
    def max_chunk_items(self) -> int:
        return parse_dm3.MAX_CHUNK_ITEMS

    @max_chunk_items.setter
    def max_chunk_items(self, value: int) -> None:
        parse_dm3.MAX_CHUNK_ITEMS = value


class DM5Handler:
    def __init__(self) -> None:
        self.version: int = 5

    def load_image(self, b_file: typing.BinaryIO) -> DataAndMetadata.DataAndMetadata:
        # write the file to disk, since the reader takes a path, and read its data whole, so that the file can be deleted.
        with tempfile.TemporaryDirectory() as directory:
            file_path = pathlib.Path(directory) / "data.dm5"
            file_path.write_bytes(b_file.read())
            xdata = DM5IOHandler.load_image(file_path)
            xdata_whole = xdata.clone_with_data(numpy.asarray(xdata.data))
            # release the view before the directory is deleted, since Windows refuses to delete a file which is open.
            del xdata
        return xdata_whole

    def save_image(self, data_and_metadata: DataAndMetadata.DataAndMetadata, file: typing.BinaryIO, _: int) -> None:
        return DM5IOHandler.save_image(data_and_metadata, file)

    @property
    def max_chunk_items(self) -> int:
        return DM5Utils.MAX_CHUNK_ITEMS

    @max_chunk_items.setter
    def max_chunk_items(self, value: int) -> None:
        DM5Utils.MAX_CHUNK_ITEMS = value


class TestDMHandlers(unittest.TestCase):
    dm_handlers:typing.Sequence[DMHandlerProtocol] = [DM34Handler(3), DM34Handler(4), DM5Handler()]

    @staticmethod
    def db_make_directory_if_needed(directory_path: str) -> None:
        if os.path.exists(directory_path):
            if not os.path.isdir(directory_path):
                raise OSError("Path is not a directory:", directory_path)
        else:
            os.makedirs(directory_path)

    class numpy_array_type:
        def __init__(self, shape: tuple[int, ...], dtype: numpy.typing.DTypeLike) -> None:
            # Give each element its own value, so that a test sees data written to the wrong place.
            self.data = numpy.arange(math.prod(shape)).reshape(shape).astype(dtype)

        def __enter__(self) -> TestDMHandlers.numpy_array_type:
            return self

        def __exit__(self, exception_type: typing.Optional[typing.Type[BaseException]], value: typing.Optional[BaseException], traceback: typing.Optional[types.TracebackType]) -> typing.Optional[bool]:
            return None

    class h5py_array_type:
        def __init__(self, shape: tuple[int, ...], dtype: numpy.typing.DTypeLike) -> None:
            current_working_directory = os.getcwd()
            self.__workspace_dir = os.path.join(current_working_directory, "__Test")
            TestDMHandlers.db_make_directory_if_needed(self.__workspace_dir)
            self.f = h5py.File(os.path.join(self.__workspace_dir, "file.h5"), "a")
            # Give each element its own value, so that a test sees data written to the wrong place.
            self.data = self.f.create_dataset("data", data=numpy.arange(math.prod(shape)).reshape(shape).astype(dtype))

        def __enter__(self) -> TestDMHandlers.h5py_array_type:
            return self

        def __exit__(self, exception_type: typing.Optional[typing.Type[BaseException]], value: typing.Optional[BaseException], traceback: typing.Optional[types.TracebackType]) -> typing.Optional[bool]:
            self.f.close()
            shutil.rmtree(self.__workspace_dir)
            return None

    def calibrations_equal(self, actual_dimension: Calibration.Calibration,
                           desired_dimension: Calibration.Calibration) -> None:
        """Check using assert almost equal to pass false negatives from floating point errors"""
        self.assertAlmostEqual(actual_dimension.offset, desired_dimension.offset, 6)
        self.assertAlmostEqual(actual_dimension.scale, desired_dimension.scale, 6)
        self.assertEqual(actual_dimension.units, desired_dimension.units)

    def dimension_calibrations_equal(self, actual: typing.Sequence[Calibration.Calibration],
                                     desired: typing.Sequence[Calibration.Calibration]) -> None:
        for actual_dimension, desired_dimension in zip(actual, desired):
            self.calibrations_equal(actual_dimension, desired_dimension)

    def metadata_equal(self, metadata_r: typing.Mapping[str, typing.Any],
                       metadata_l: typing.Mapping[str, typing.Any]) -> None:
        """Check whether the metadata dictionary is equivilent.

        The dm5 handler saves additional metadata so this has to be dropped.
        """
        metadata_r = dict(metadata_r)
        metadata_l = dict(metadata_l)
        if metadata_r.get("__dm_metadata__"):
            metadata_r.pop("__dm_metadata__")
        if metadata_l.get("__dm_metadata__"):
            metadata_l.pop("__dm_metadata__")
        self.assertEqual(metadata_r, metadata_l)

    def test_data_write_read_round_trip(self) -> None:
        array_types = TestDMHandlers.numpy_array_type, TestDMHandlers.h5py_array_type
        dtypes = (numpy.float32, numpy.float64, numpy.complex64, numpy.complex128, numpy.int16, numpy.uint16, numpy.int32, numpy.uint32)
        shape_data_descriptors = (
            ((6,), DataAndMetadata.DataDescriptor(False, 0, 1)),        # spectrum
            ((6, 4), DataAndMetadata.DataDescriptor(False, 1, 1)),      # 1d collection of spectra
            ((6, 8, 10), DataAndMetadata.DataDescriptor(False, 2, 1)),  # 2d collection of spectra
            ((6, 4), DataAndMetadata.DataDescriptor(True, 0, 1)),       # sequence of spectra
            ((6, 4), DataAndMetadata.DataDescriptor(False, 0, 2)),      # image
            ((6, 4, 2), DataAndMetadata.DataDescriptor(False, 1, 2)),   # 1d collection of images
            ((6, 5, 4, 2), DataAndMetadata.DataDescriptor(False, 2, 2)),   # 2d collection of images. not possible?
            ((6, 8, 10), DataAndMetadata.DataDescriptor(True, 0, 2)),   # sequence of images
        )
        for handler in self.dm_handlers:
            for array_type in array_types:
                for dtype in dtypes:
                    for shape, data_descriptor_in in shape_data_descriptors:
                        for signal_type in ((None, "eels") if data_descriptor_in.datum_dimension_count ==1 else (None,)):
                            # print(f"--- {array_type} {dtype} {shape} {data_descriptor_in} {signal_type}")
                            s = io.BytesIO()
                            with array_type(shape, dtype) as a:
                                data_in = a.data
                                dimensional_calibrations_in = list()
                                for index, dimension in enumerate(shape):
                                    dimensional_calibrations_in.append(Calibration.Calibration(1.0 + 0.1 * index, 2.0 + 0.2 * index, "µ" + "n" * index))
                                intensity_calibration_in = Calibration.Calibration(4, 5, "six")
                                metadata_in = dict[typing.Any, typing.Any]()
                                if signal_type:
                                    metadata_in.setdefault("hardware_source", dict())["signal_type"] = signal_type
                                xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
                                handler.save_image(xdata_in, s, handler.version)
                                s.seek(0)
                                xdata = handler.load_image(s)
                                self.assertTrue(numpy.array_equal(data_in, xdata.data))
                                self.assertEqual(data_descriptor_in, xdata.data_descriptor)
                                self.dimension_calibrations_equal(dimensional_calibrations_in, xdata.dimensional_calibrations)
                                self.calibrations_equal(intensity_calibration_in, xdata.intensity_calibration)

    def test_rgb_data_write_read_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = (numpy.random.randn(6, 4, 3) * 255).astype(numpy.uint8)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = [Calibration.Calibration(1, 2, "nm"), Calibration.Calibration(2, 3, u"µm")]
            intensity_calibration_in = Calibration.Calibration(4, 5, "six")
            metadata_in: dict[str, typing.Any] = {"abc": None, "": "", "one": [], "two": {}, "three": [1, None, 2]}
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            self.assertTrue(numpy.array_equal(data_in, xdata.data))
            self.assertEqual(data_descriptor_in, xdata.data_descriptor)

    def test_rgba_data_stored_in_hdf5_write_read_round_trip(self) -> None:
        data_in = numpy.zeros((6, 4, 4), numpy.uint8)
        for channel in range(4):
            data_in[..., channel] = 10 * (channel + 1)
        with tempfile.TemporaryDirectory() as directory, h5py.File(os.path.join(directory, "data.h5"), "w") as f:
            dataset = f.create_dataset("data", data=data_in)
            for handler in self.dm_handlers:
                s = io.BytesIO()
                xdata_in = DataAndMetadata.new_data_and_metadata(dataset, data_descriptor=DataAndMetadata.DataDescriptor(False, 0, 2))
                handler.save_image(xdata_in, s, handler.version)
                s.seek(0)
                xdata = handler.load_image(s)
                # dm3 and dm4 drop the alpha channel on load, so compare the color channels.
                self.assertTrue(numpy.array_equal(data_in[..., :3], xdata.data[..., :3]))

    def test_calibrations_write_read_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((6, 4), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = (Calibration.Calibration(1.1, 2.1, "nm"), Calibration.Calibration(2, 3, u"µm"))
            intensity_calibration_in = Calibration.Calibration(4.4, 5.5, "six")
            metadata_in = dict[str, typing.Any]()
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            self.dimension_calibrations_equal(dimensional_calibrations_in, xdata.dimensional_calibrations)
            self.calibrations_equal(intensity_calibration_in, xdata.intensity_calibration)

    def test_data_timestamp_write_read_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((6, 4), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = [Calibration.Calibration(1.1, 2.1, "nm"), Calibration.Calibration(2, 3, u"µm")]
            intensity_calibration_in = Calibration.Calibration(4.4, 5.5, "six")
            metadata_in = dict[str, typing.Any]()
            timestamp_in = datetime.datetime(2013, 11, 18, 14, 5, 4, 0)
            timezone_in = "America/Los_Angeles"
            timezone_offset_in = "-0700"
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in, timestamp=timestamp_in, timezone=timezone_in, timezone_offset=timezone_offset_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            self.assertEqual(timestamp_in, xdata.timestamp)
            self.assertEqual(timezone_in, xdata.timezone)
            self.assertEqual(timezone_offset_in, xdata.timezone_offset)

    def test_metadata_write_read_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((6, 4), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = [Calibration.Calibration(1, 2, "nm"), Calibration.Calibration(2, 3, u"µm")]
            intensity_calibration_in = Calibration.Calibration(4, 5, "six")
            metadata_in = {
                "abc": 1, "def": "abc",
                "efg": {
                    "one": 1, "two": "TWO",
                    "three": [3, 4, 5], "threef": [3.0, 4.0, 5.0],
                    "four": (32, 32), "fourf": (33.0, 34.0),
                    "six": ((1, 2), (3, 4)), "sixf": ((1.0, 2.0), (3.0, 4.0)),
                    "seven": [[1, 2], [3, 4]], "sevenf": [[1.0, 2.0], [3.0, 4.0]],
                    # the following will not work until there is a schema or other type hinting to distinguish
                    # this from the "six" case.
                    # "eight": (1, 2, 3, 4), "eightf": (1.0, 2.0, 3.0, 4.0),
                }
            }
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            self.metadata_equal(metadata_in, xdata.metadata)

    def test_metadata_difficult_types_write_read_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((6, 4), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = [Calibration.Calibration(1, 2, "nm"), Calibration.Calibration(2, 3, u"µm")]
            intensity_calibration_in = Calibration.Calibration(4, 5, "six")
            metadata_in: dict[str, typing.Any] = {"abc": None, "": "", "one": [], "two": {}, "three": [1, None, 2]}
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            metadata_expected = {"one": [], "two": {}, "three": [1, 2]}
            self.metadata_equal(metadata_expected, xdata.metadata)

    def test_metadata_export_large_integer(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((6, 4), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 2)
            dimensional_calibrations_in = [Calibration.Calibration(1, 2, "nm"), Calibration.Calibration(2, 3, u"µm")]
            intensity_calibration_in = Calibration.Calibration(4, 5, "six")
            metadata_in: dict[str, typing.Any] = {"abc": 999999999999}
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            metadata_expected = {"abc": 999999999999}
            self.metadata_equal(metadata_expected, xdata.metadata)

    def test_signal_type_round_trip(self) -> None:
        for handler in self.dm_handlers:
            s = io.BytesIO()
            data_in = numpy.ones((12,), numpy.float32)
            data_descriptor_in = DataAndMetadata.DataDescriptor(False, 0, 1)
            dimensional_calibrations_in = [Calibration.Calibration(1, 2, "eV")]
            intensity_calibration_in = Calibration.Calibration(4, 5, "e")
            metadata_in = {"hardware_source": {"signal_type": "EELS"}}
            xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor_in, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
            handler.save_image(xdata_in, s, handler.version)
            s.seek(0)
            xdata = handler.load_image(s)
            metadata_expected = {'hardware_source': {'signal_type': 'EELS'}, 'Meta Data': {'Format': 'Spectrum', 'Signal': 'EELS'}}
            self.metadata_equal(metadata_expected, xdata.metadata)

    def test_reference_images_load_properly(self) -> None:
        shape_data_descriptors = (
            ((3,), DataAndMetadata.DataDescriptor(False, 0, 1)),        # spectrum
            ((3, 2), DataAndMetadata.DataDescriptor(False, 1, 1)),      # 1d collection of spectra
            ((3, 4, 5), DataAndMetadata.DataDescriptor(False, 2, 1)),   # 2d collection of spectra
            ((3, 2), DataAndMetadata.DataDescriptor(True, 0, 1)),       # sequence of spectra
            ((3, 2), DataAndMetadata.DataDescriptor(False, 0, 2)),      # image
            ((4, 3, 2), DataAndMetadata.DataDescriptor(False, 1, 2)),   # 1d collection of images
            ((3, 4, 5), DataAndMetadata.DataDescriptor(True, 0, 2)),    # sequence of images
        )
        for handler, (shape, data_descriptor) in itertools.product(self.dm_handlers, shape_data_descriptors):
            dimensional_calibrations = list()
            for index, dimension in enumerate(shape):
                dimensional_calibrations.append(Calibration.Calibration(1.0 + 0.1 * index, 2.0 + 0.2 * index, "µ" + "n" * index))
            intensity_calibration = Calibration.Calibration(4, 5, "six")
            data = numpy.arange(numpy.prod(shape), dtype=numpy.float32).reshape(shape)

            name = f"ref_{'T' if data_descriptor.is_sequence else 'F'}_{data_descriptor.collection_dimension_count}_{data_descriptor.datum_dimension_count}.dm{handler.version}"

            # import pathlib
            # xdata = DataAndMetadata.new_data_and_metadata(data, dimensional_calibrations=dimensional_calibrations, intensity_calibration=intensity_calibration, data_descriptor=data_descriptor)
            # file_path = pathlib.Path(__file__).parent / "resources" / name
            # with file_path.open('wb') as f:
            #     handler.save_image(xdata, f, handler.version)
            try:
                _data = pkgutil.get_data(__name__, f"resources/{name}")
                assert _data is not None
                s = io.BytesIO(_data)
                xdata = handler.load_image(s)
                self.assertAlmostEqual(intensity_calibration.scale, xdata.intensity_calibration.scale, 6)
                self.assertAlmostEqual(intensity_calibration.offset, xdata.intensity_calibration.offset, 6)
                self.assertEqual(intensity_calibration.units, xdata.intensity_calibration.units)
                for c1, c2 in zip(dimensional_calibrations, xdata.dimensional_calibrations):
                    self.assertAlmostEqual(c1.scale, c2.scale, 6)
                    self.assertAlmostEqual(c1.offset, c2.offset, 6)
                    self.assertEqual(c1.units, c2.units)
                self.assertEqual(data_descriptor, xdata.data_descriptor)
                self.assertTrue(numpy.array_equal(data, xdata.data))
                # print(f"{name} {data_descriptor} PASS")
            except Exception as e:
                print(f"{name} {data_descriptor} FAIL")
                raise

    def test_dm5_view_returns_data(self) -> None:
        dtypes = (numpy.float32, numpy.complex64, numpy.int16, numpy.uint32)
        shape_data_descriptors = (
            ((64,), DataAndMetadata.DataDescriptor(False, 0, 1)),  # spectrum
            ((9, 40), DataAndMetadata.DataDescriptor(False, 1, 1)),  # 1d collection of spectra
            ((3, 5, 40), DataAndMetadata.DataDescriptor(False, 2, 1)),  # 2d collection of spectra
            ((4, 3, 2), DataAndMetadata.DataDescriptor(False, 1, 2)),  # 1d collection of images
            ((3, 2, 4, 5), DataAndMetadata.DataDescriptor(False, 2, 2)),  # 2d collection of images
        )
        for dtype, (shape, data_descriptor) in itertools.product(dtypes, shape_data_descriptors):
            with self.subTest(dtype=dtype, shape=shape), tempfile.TemporaryDirectory() as directory:
                file_path = pathlib.Path(directory) / "data.dm5"
                # Give each element its own value, so that a test sees data read from the wrong place.
                data: numpy.typing.NDArray[typing.Any] = numpy.arange(math.prod(shape)).reshape(shape).astype(dtype)
                with open(file_path, "wb") as f:
                    DM5IOHandler.save_image(DataAndMetadata.new_data_and_metadata(data, data_descriptor=data_descriptor), f)
                xdata = DM5IOHandler.load_image(file_path)
                self.assertIsInstance(xdata.data, StoredArray.StoredArrayView)
                self.assertEqual(data_descriptor, xdata.data_descriptor)
                self.assertTrue(numpy.array_equal(data, numpy.asarray(xdata.data)))
                # Release the view before the directory is deleted, since Windows refuses to delete a file which is open.
                del xdata

    def test_dm3_and_dm4_view_returns_data(self) -> None:
        dtypes = (numpy.float32, numpy.complex64, numpy.int16, numpy.uint32)
        shape_data_descriptors = (
            ((64,), DataAndMetadata.DataDescriptor(False, 0, 1)),  # spectrum
            ((9, 40), DataAndMetadata.DataDescriptor(False, 1, 1)),  # 1d collection of spectra
            ((3, 5, 40), DataAndMetadata.DataDescriptor(False, 2, 1)),  # 2d collection of spectra
            ((4, 3, 2), DataAndMetadata.DataDescriptor(False, 1, 2)),  # 1d collection of images
            ((3, 2, 4, 5), DataAndMetadata.DataDescriptor(False, 2, 2)),  # 2d collection of images
        )
        for version, dtype, (shape, data_descriptor) in itertools.product((3, 4), dtypes, shape_data_descriptors):
            with self.subTest(version=version, dtype=dtype, shape=shape), tempfile.TemporaryDirectory() as directory:
                file_path = pathlib.Path(directory) / f"data.dm{version}"
                # Give each element its own value, so that a test sees data read from the wrong place.
                data: numpy.typing.NDArray[typing.Any] = numpy.arange(math.prod(shape)).reshape(shape).astype(dtype)
                with open(file_path, "wb") as f:
                    dm3_image_utils.save_image(DataAndMetadata.new_data_and_metadata(data, data_descriptor=data_descriptor), f, version)
                xdata = dm3_image_utils.load_image(file_path)
                self.assertIsInstance(xdata.data, StoredArray.StoredArrayView)
                self.assertEqual(data_descriptor, xdata.data_descriptor)
                self.assertTrue(numpy.array_equal(data, numpy.asarray(xdata.data)))
                # Release the view before the directory is deleted, since Windows refuses to delete a file which is open.
                del xdata

    def disabled_test_specific_file(self) -> None:
        file_path = pathlib.Path("/path/to/test.dm3")
        xdata = dm3_image_utils.load_image(file_path)
        # file_path = "/path/to/test-new.dm3"
        # with open(file_path, "wb") as f:
        #     handler.save_image(xdata, f, 3)

    def test_dm_chunked_writer_preserves_data(self) -> None:
        """Test that the chunked data writer on a round trip.

        The MAX_CHUNK_ITEMS is set to low enough that chunking will happen which is compared to the input data.
        """
        array_types = TestDMHandlers.numpy_array_type, TestDMHandlers.h5py_array_type
        dtypes = (numpy.float32, numpy.float64, numpy.complex64, numpy.complex128, numpy.int16, numpy.uint16, numpy.int32, numpy.uint32)
        # Use odd row counts, so that a writer which reads several rows at a time ends with a partly full chunk.
        shape_data_descriptors = (
            ((64,), DataAndMetadata.DataDescriptor(False, 0, 1)),  # spectrum
            ((9, 8), DataAndMetadata.DataDescriptor(False, 1, 1)),  # 1d collection of spectra
            ((2, 5, 8), DataAndMetadata.DataDescriptor(False, 2, 1)),  # 2d collection of spectra
        )
        old_max_items = parse_dm3.MAX_CHUNK_ITEMS
        # Limit a chunk with moved axes to fewer bytes than 16 items of the larger data types, so that a chunk holds two rows,
        # one row or part of a row, depending on the data type.
        self.addCleanup(setattr, DM5Utils, "MAX_MOVED_CHUNK_BYTES", DM5Utils.MAX_MOVED_CHUNK_BYTES)
        self.addCleanup(setattr, parse_dm3, "MAX_MOVED_CHUNK_BYTES", parse_dm3.MAX_MOVED_CHUNK_BYTES)
        DM5Utils.MAX_MOVED_CHUNK_BYTES = 64
        parse_dm3.MAX_MOVED_CHUNK_BYTES = 64

        for handler in self.dm_handlers:
            handler.max_chunk_items = 16  # Decrease the max size
            for array_type in array_types:
                for dtype, shape_data_descriptor in itertools.product(dtypes, shape_data_descriptors):
                    shape, data_descriptor = shape_data_descriptor
                    bytes_stream = io.BytesIO()
                    with array_type(shape, dtype) as array_context:
                        data_in = array_context.data
                        dimensional_calibrations_in = list()
                        for index, dimension in enumerate(shape):
                            dimensional_calibrations_in.append(Calibration.Calibration(1.0 + 0.1 * index, 2.0 + 0.2 * index, "µ" + "n" * index))
                        intensity_calibration_in = Calibration.Calibration(4, 5, "six")
                        metadata_in = dict[typing.Any, typing.Any]()
                        xdata_in = DataAndMetadata.new_data_and_metadata(data_in, data_descriptor=data_descriptor, dimensional_calibrations=dimensional_calibrations_in, intensity_calibration=intensity_calibration_in, metadata=metadata_in)
                        handler.save_image(xdata_in, bytes_stream, handler.version)
                        bytes_stream.seek(0)
                        xdata = handler.load_image(bytes_stream)
                        self.assertTrue(numpy.array_equal(data_in, xdata.data))
                        self.assertEqual(data_descriptor, xdata.data_descriptor)
                        self.dimension_calibrations_equal(dimensional_calibrations_in, xdata.dimensional_calibrations)
                        self.calibrations_equal(intensity_calibration_in, xdata.intensity_calibration)
            handler.max_chunk_items = old_max_items

if __name__ == "__main__":
    logging.getLogger().setLevel(logging.DEBUG)
    unittest.main()
