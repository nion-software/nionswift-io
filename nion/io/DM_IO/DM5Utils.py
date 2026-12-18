from __future__ import annotations

import dataclasses
import datetime
import json
import enum
import types
import typing

import h5py
import numpy
import pytz

from nion.data import DataAndMetadata
from nion.data import Calibration

NP_NUMERICAL_TYPES = numpy.uint8 | numpy.uint16 | numpy.uint64 | numpy.uint32 | numpy.float32 | numpy.float64 | numpy.int16 | numpy.int32 | numpy.int64
DM_FILE_TYPES = numpy.ndarray | numpy.void | numpy.bytes_ | NP_NUMERICAL_TYPES | numpy.bool_
VOID_FIELD_DICT_TYPES = dict[str, dict[str, str | int]]
DM_DICT_TYPES = typing.Tuple[int, ...] | int | str | typing.List[typing.Any] | float | bytes | dict[str, VOID_FIELD_DICT_TYPES]
SEQUENCE_TYPES = tuple['SEQUENCE_TYPES', ...] | list['SEQUENCE_TYPES'] | numpy.generic | float | int | bool | str | bytes
FieldInfo: typing.TypeAlias = typing.Union[tuple[numpy.dtype[typing.Any], int], tuple[numpy.dtype[typing.Any], int, typing.Any]]
DTypeLike = typing.Union[numpy.dtype[typing.Any], type[numpy.generic], str]
MAX_CHUNK_ITEMS = 64 * 1024 * 1024  # Max number of items for a single chunk of the chunked data writer
MAX_MOVED_CHUNK_BYTES = 128 * 1024 * 1024  # Max number of bytes for a chunk whose axes the chunked data writer moves

class DMTypeIDs(enum.IntEnum):
    """Enum for type IDs specified in the Data Type List in https://www.gatan.com/dm5-documentation"""
    SIGNED_INT16_DATA = 1
    REAL4_DATA = 2
    COMPLEX8_DATA = 3
    PACKED_DATA = 5
    UNSIGNED_INT8_DATA = 6
    SIGNED_INT32_DATA = 7
    RGB_DATA = 8
    SIGNED_INT8_DATA = 9
    UNSIGNED_INT16_DATA = 10
    UNSIGNED_INT32_DATA = 11
    REAL8_DATA = 12
    COMPLEX12_DATA = 13
    BINARY_DATA = 14
    RGB_UINT8_0_DATA = 15  # RGB
    RGB_UINT8_1_DATA = 16  # BGR
    RGB_UINT16 = 17
    RGB_FLOAT32_DATA = 18
    RGB_FLOAT64_DATA = 19
    RGBA_UINT8_0_DATA = 20  # ARGB
    RGBA_UINT8_1_DATA = 21  # BRG
    RGBA_UINT8_2_DATA = 22  # ?
    RGBA_UINT8_3_DATA = 23  # ABGR
    RGBA_UINT16_DATA = 24
    RGBA_FLOAT32_DATA = 25
    RGBA_FLOAT64_DATA = 26
    COMPLEX8_PACKED_DATA = 27
    COMPLEX16_PACKED_DATA = 28


# Map numpy types to the DM Type IDs
_DM_DataType_ID_Mapping = {
    numpy.int16: DMTypeIDs.SIGNED_INT16_DATA,
    numpy.float32: DMTypeIDs.REAL4_DATA,
    numpy.complex64: DMTypeIDs.COMPLEX8_DATA,
    numpy.uint8: DMTypeIDs.UNSIGNED_INT8_DATA,
    numpy.int32: DMTypeIDs.SIGNED_INT32_DATA,
    numpy.int8: DMTypeIDs.SIGNED_INT8_DATA,
    numpy.uint16: DMTypeIDs.UNSIGNED_INT16_DATA,
    numpy.uint32: DMTypeIDs.UNSIGNED_INT32_DATA,
    numpy.float64: DMTypeIDs.REAL8_DATA,
    numpy.complex128: DMTypeIDs.COMPLEX12_DATA,
    numpy.bytes_: DMTypeIDs.BINARY_DATA,
}

# Map the RGB channel numpy type to the DM Data Type
# RGB_UINT8_1_DATA is accessed by adding the order to RGB_UINT8_0_DATA.
_DM_RGB_DataType_ID_Mapping = {
    numpy.uint8: DMTypeIDs.RGB_UINT8_0_DATA,
    numpy.uint16: DMTypeIDs.RGB_UINT16,
    numpy.float32: DMTypeIDs.RGB_FLOAT32_DATA,
    numpy.float64: DMTypeIDs.RGB_FLOAT64_DATA,
}

# Map the RGBA channel numpy type to the DM Data Type
# RGBA_UINT8_1_DATA, RGBA_UINT8_2_DATA, RGBA_UINT8_3_DATA are accessed by adding the order to RGBA_UINT8_0_DATA.
_DM_RGBA_DataType_ID_Mapping = {
    numpy.uint8: DMTypeIDs.RGBA_UINT8_0_DATA,
    numpy.uint16: DMTypeIDs.RGBA_UINT16_DATA,
    numpy.float32: DMTypeIDs.RGBA_FLOAT32_DATA,
    numpy.float64: DMTypeIDs.RGBA_FLOAT64_DATA,
}

# DM conversion


@dataclasses.dataclass
class DMFormatDataAndMetadata:
    """Configuration for storing DataAndMetadata in DM's data format."""
    data: numpy.ndarray[tuple[typing.Any, ...], numpy.dtype[typing.Any]]
    metadata: dict[str, DM_DICT_TYPES]
    dm_metadata: dict[str, DM_DICT_TYPES]
    data_descriptor: DataAndMetadata.DataDescriptor
    dimensional_calibrations: typing.Sequence[Calibration.Calibration]
    collection_dimension_count: int
    datum_dimension_count: int
    is_two_dimensional_spectrum: bool
    is_summed_image: bool
    is_sequence: bool
    dm_datatype_id: int
    move_axis: tuple[int, int] | None
    data_shape: tuple[int, ...]


def get_dm_datatype_id(channels_per_pixel: int, data: numpy.ndarray[tuple[typing.Any, ...], numpy.dtype[typing.Any]], pixel_channel_order: int = 0) -> int:
    """Get the DM Type ID from the numpy data type, the number of channels per pixel, and the pixel channel order."""
    dtype_id = None
    if data.dtype.type != numpy.uint8:
        if channels_per_pixel == 3:
            if pixel_channel_order != 0 and pixel_channel_order != 1:
                print(f"WARNING: Invalid Pixel Channel Order {pixel_channel_order}.")
                pixel_channel_order = 0
        elif not 0 <= pixel_channel_order <= 3:
            print(f"WARNING: Invalid Pixel Channel Order {pixel_channel_order}.")
            pixel_channel_order = 0

    if channels_per_pixel == 3:
        dtype_id = _DM_RGB_DataType_ID_Mapping.get(data.dtype.type)
    elif channels_per_pixel == 4:
        dtype_id = _DM_RGBA_DataType_ID_Mapping.get(data.dtype.type)

    if dtype_id is not None:
        dtype_id = DMTypeIDs(dtype_id.value + pixel_channel_order)  # The DM Type ID for other orders are accessed by adding the order number to the initial type.
    else:
        dtype_id = _DM_DataType_ID_Mapping.get(data.dtype.type)

    if dtype_id is None:
        print(f"WARNING: Unknown dm datatype id for {data.dtype}")
        dtype_id = DMTypeIDs.UNSIGNED_INT8_DATA
    return dtype_id


def get_stored_dm_metadata(data_and_metadata: DataAndMetadata.DataAndMetadata) -> typing.Tuple[dict[str, DM_DICT_TYPES], dict[str, DM_DICT_TYPES]]:
    metadata = dict(data_and_metadata.metadata)  # In order to preserve as much of a dm5 file structure as possible the importer stores a dict representation in the metadata
    dm_metadata = metadata.pop('__dm_metadata__', dict())  # The dict representation is removed, with the rest of the metadata being used for ImageTags
    return metadata, dm_metadata


def get_dm_format_data_and_metadata(data_and_metadata: DataAndMetadata.DataAndMetadata) -> DMFormatDataAndMetadata:
    """Get the configuration to apply to the DataAndMetadata in order to convert it to the form DM files store it"""
    data: numpy.ndarray[tuple[typing.Any, ...], numpy.dtype[typing.Any]] = data_and_metadata.data
    dimensional_calibrations: typing.Sequence[Calibration.Calibration] = data_and_metadata.dimensional_calibrations
    collection_dimension_count: int = data_and_metadata.collection_dimension_count
    datum_dimension_count: int = data_and_metadata.datum_dimension_count
    move_axis: tuple[int, int] | None = None
    data_shape = list(data.shape)
    if data_and_metadata.data.dtype != numpy.uint8 and data_and_metadata.datum_dimension_count == 1:
        if len(data_and_metadata.data.shape) == 3:
            # Move the last axis in front of the first two axes.
            move_axis = (2, 0)
            dimensional_calibrations = (data_and_metadata.dimensional_calibrations[2],) + tuple(data_and_metadata.dimensional_calibrations[0:2])
        if len(data_and_metadata.data.shape) == 2:
            # Reverse the shape, then insert an axis shape 1 in the middle.
            data_shape.insert(0, 1)  # Since moveaxis puts the last axis in front, inserting the new axis at the front before moving will result in the new axis being in the middle after the move.
            move_axis = (2, 0)
            dimensional_calibrations = (data_and_metadata.dimensional_calibrations[1], Calibration.Calibration(), data_and_metadata.dimensional_calibrations[0])
            collection_dimension_count, datum_dimension_count = (2, 1)

    is_two_dimensional_spectrum = (collection_dimension_count == 2 and datum_dimension_count == 1)
    is_summed_image = is_two_dimensional_spectrum or (collection_dimension_count + (1 if data_and_metadata.data_descriptor.is_sequence else 0)) == 1
    metadata, dm_metadata = get_stored_dm_metadata(data_and_metadata)
    data_descriptor = data_and_metadata.data_descriptor
    is_sequence = data_descriptor.is_sequence

    channels_per_pixel = 1
    if len(data_shape) - collection_dimension_count - datum_dimension_count - (1 if is_sequence else 0) == 1:  # There is one extra dimension in the data.
        channels_per_pixel = data_shape[-1]  # The channels per pixel is the last dimension in the data shape.

    if move_axis:
        source = data_shape.pop(move_axis[0])
        data_shape.insert(move_axis[1], source)  # Move the axes so the shape will match what will be written by the chunked writer

    dtype_id = get_dm_datatype_id(channels_per_pixel, data)
    return DMFormatDataAndMetadata(data, metadata, dm_metadata, data_descriptor, dimensional_calibrations, collection_dimension_count,
                                   datum_dimension_count, is_two_dimensional_spectrum, is_summed_image, is_sequence, dtype_id, move_axis, tuple(data_shape))


def get_datetime_as_str(modified: datetime.datetime | None, timezone: str | None, timezone_offset: str | None) -> tuple[str | None, str | None]:
    if modified:
        timezone_str = None
        if timezone:
            try:
                tz = pytz.timezone(timezone)
                timezone_str = tz.tzname(modified)
            except (pytz.AmbiguousTimeError, pytz.NonExistentTimeError):
                timezone_str = None

        if timezone_str is None and timezone_offset:
            timezone_str = timezone_offset

        timezone_str = "" if timezone_str is None else " " + timezone_str
        return modified.strftime("%x"), modified.strftime("%X") + timezone_str
    return None, None


def _convert_sequence_to_void(sequence_value: SEQUENCE_TYPES) \
        -> tuple[numpy.dtype | None, (DM_FILE_TYPES | None) | tuple[DM_FILE_TYPES, ...]]:
    """Converts a tuple/list to a form that can be stored in a numpy.void. Returns numpy.dtype, and a tuple of values to use to create the void.

    Stores a recursive dictionary of the original container type (list or tuple) in the dtype metadata so it the original data can be rebuilt from the numpy void.
    """
    if not isinstance(sequence_value, (list, tuple)):
        np_dtype = None
        numpy_value = None
        if isinstance(sequence_value, numpy.generic):
            np_dtype = sequence_value.dtype
            numpy_value = np_dtype.type(sequence_value)
        elif isinstance(sequence_value, bool):
            np_dtype = numpy.dtype(numpy.bool_)
            numpy_value = numpy.bool_(sequence_value)
        elif isinstance(sequence_value, int):
            np_dtype = numpy.min_scalar_type(sequence_value)
            numpy_value = np_dtype.type(sequence_value)
        elif isinstance(sequence_value, float):
            np_dtype = numpy.result_type(sequence_value)
            numpy_value = np_dtype.type(sequence_value)
        elif isinstance(sequence_value, str):
            np_dtype = numpy.dtype(f"U{len(sequence_value)}")  # Array-protocol str from numpy
            numpy_value = numpy.str_(sequence_value)
        elif isinstance(sequence_value, bytes):
            np_dtype = numpy.dtype(f"S{len(sequence_value)}")
            numpy_value = numpy.bytes_(sequence_value)

        if np_dtype is not None and numpy_value is not None:
            return np_dtype, typing.cast(DM_FILE_TYPES, numpy_value)  # base case of recursion
        else:
            return None, None

    # The data is a list or tuple
    fields: typing.List[typing.Tuple[str, typing.Any]] = []
    values: typing.List[typing.Any] = []
    children_meta: typing.List[dict[str, typing.Any]] = []

    for i, element in enumerate(sequence_value):
        name = f"f{i}"
        np_dtype, value = _convert_sequence_to_void(element)
        if value is None or np_dtype is None:
            continue  # Don't store unsupported types
        fields.append((name, np_dtype))
        values.append(value)
        if np_dtype.metadata and "container" in np_dtype.metadata:
            children_meta.append({
                "container": np_dtype.metadata["container"],
                "children": np_dtype.metadata.get("children", [])
            })
        else:
            children_meta.append({"container": "scalar"})

    container_type = "list" if isinstance(sequence_value, list) else "tuple"
    metadata = {"container": container_type, "children": children_meta}

    np_dtype = numpy.dtype(fields, metadata=metadata)
    value = tuple(values)

    return np_dtype, value


def _convert_void_to_sequence(void: numpy.void, np_dtype: numpy.dtype, meta: dict[str, typing.Any]) \
        -> list[typing.Any] | tuple[typing.Any, ...] | typing.Any:
    """Recursively convert a void to a list or tuple, using metadata dictionary to determine the container type"""
    if np_dtype.fields is None:
        return void.item()
    assert np_dtype.names is not None
    sequence: list[typing.Any] = []
    container = meta.get("container", "list")
    for i, name in enumerate(np_dtype.names):
        child_field = dict(np_dtype.fields).get(name)

        child_dtype = child_field[0] if child_field is not None else None
        field_val = void[name]

        if child_dtype and child_dtype.fields is not None:
            child_meta = meta.get('children', [])[i]
            sequence.append(_convert_void_to_sequence(field_val, child_dtype, child_meta))
        else:
            if isinstance(field_val, numpy.generic):
                sequence.append(field_val.item())
            else:
                sequence.append(field_val)

    return sequence if container == "list" else tuple(sequence)


# h5py utility functions


def decode_bytes_to_str(data: bytes) -> str:
    """Attempt to decode bytes as UTF-8, with a fallback to latin1 (ISO-8859-1) as dm5 files could contain either."""
    try:
        return data.decode()
    except UnicodeDecodeError:
        return data.decode('latin1')  # latin1 has to be used in place of utf-8 because sometimes there are non utf-8 bytes in dm5 files


def get_or_create_group(base_group: h5py.Group, name: str) -> h5py.Group:
    """Creates a group if one doesn't already exist and returns it or return the existing group."""
    group = base_group.get(name)
    if group is None:
        return base_group.create_group(name)
    return group


def create_dataset_chunked_writer(data_group: h5py.Group, dataset_name: str, data: numpy.typing.NDArray[typing.Any],
                                  move_axis: tuple[int, int] | None = None, dimension_count: int = 0) \
        -> h5py.Dataset:
    """Create a named dataset in a group then write the data in chunks to avoid using too much memory.

    The data is read only by indexing, one chunk at a time, so it may also be an array stored in a file, such as an h5py dataset.
    If dimension_count is greater than the number of dimensions of the data, axes of length 1 are inserted in front of the data's axes to reach it.
    If move_axis is provided, the axis at its first element is then moved to its second element, as numpy.moveaxis does.
    Returns the dataset.
    """

    # Find the shape of the data with the inserted axes, and the order in which the dataset stores those axes.
    inserted_count = max(dimension_count - data.ndim, 0)
    source_shape = (1,) * inserted_count + tuple(data.shape)
    axes = list(range(len(source_shape)))
    if move_axis:
        axes.insert(move_axis[1], axes.pop(move_axis[0]))

    # Create the dataset, preallocate space.
    ds = data_group.create_dataset(dataset_name, shape=tuple(source_shape[axis] for axis in axes), dtype=data.dtype)

    def write_chunk(selection: tuple[slice, ...]) -> None:
        # Read the chunk at the selection of the source, then write it with its axes moved into the matching region of the dataset.
        chunk = numpy.asarray(data[selection[inserted_count:]])
        chunk = chunk.reshape((1,) * inserted_count + chunk.shape)
        ds[tuple(selection[axis] for axis in axes)] = numpy.transpose(chunk, axes)

    # Limit a chunk with moved axes to MAX_MOVED_CHUNK_BYTES as well as MAX_CHUNK_ITEMS, since writing it holds two copies of it.
    is_moved = axes != sorted(axes)
    max_items = max(min(MAX_CHUNK_ITEMS, MAX_MOVED_CHUNK_BYTES // data.dtype.itemsize), 1) if is_moved else MAX_CHUNK_ITEMS

    # Search backwards through the shape for the trailing axes whose chunk size is at most max_items items.
    split_axis = len(source_shape)
    chunk_size = 1
    while split_axis > 0 and chunk_size * source_shape[split_axis - 1] <= max_items:
        split_axis -= 1
        chunk_size *= source_shape[split_axis]

    if split_axis == 0:
        write_chunk((slice(None),) * len(source_shape))
    else:
        # Read the axis before the trailing axes in blocks of rows, and each axis before it one index at a time. With moved axes, a chunk of
        # one row lands in many small pieces of the dataset, so read as many rows as fit in a chunk.
        block_axis = split_axis - 1
        row_count = source_shape[block_axis]
        rows_per_chunk = max(max_items // chunk_size, 1) if is_moved else 1
        for index in numpy.ndindex(*source_shape[:block_axis]):
            for start in range(0, row_count, rows_per_chunk):
                rows = slice(start, min(start + rows_per_chunk, row_count))
                write_chunk(tuple(slice(i, i + 1) for i in index) + (rows,) + (slice(None),) * (len(source_shape) - split_axis))

    return ds


def get_from_nested_dict(dictionary: dict[str, typing.Any], path: list[str], default: typing.Any = None) -> typing.Any:
    current_dict = dictionary
    for key in path:
        item = current_dict.get(key)
        if isinstance(item, dict):
            current_dict = item
        elif item is None:
            return default
        else:
            return item

    if current_dict is None:
        return default

    if isinstance(current_dict, dict):
        if current_dict.get('__data__'):
            return current_dict['__data__']
    return current_dict


def save_attr_to_group(name: str, value: SEQUENCE_TYPES | DM_FILE_TYPES, group: h5py.Group,
                       dtype: DTypeLike | list[tuple[str, ...]] | None = None) -> None:
    """Save data to a group's attribute, converting python types to numpy types."""
    dm_value: DM_FILE_TYPES | None = None
    existing_attr = group.attrs.get(name)
    if isinstance(value, DM_FILE_TYPES):
        dm_value = value
    elif isinstance(value, str):
        dm_value = numpy.bytes_(value.encode())
    elif isinstance(value, bool):
        if dtype == numpy.bool_:
            dm_value = numpy.bool_(value)
        else:
            dm_value = numpy.uint8(1 if value else 0)
    elif isinstance(value, (float, int)):
        if dtype is None:
            if existing_attr and numpy.can_cast(numpy.min_scalar_type(value), existing_attr.dtype):  # Default to the current dtype
                dtype = existing_attr.dtype
            elif isinstance(value, float):  # Otherwise as a signed 64 bit value
                dtype = numpy.float64
            else:
                dtype = numpy.int64
        dm_value = numpy.asarray(value, dtype=dtype)[()]
    elif isinstance(value, (tuple, list)):
        if dtype is not None:
            np_dtype = numpy.dtype(dtype)
            if np_dtype.fields is None:
                raise TypeError(f"Expected a structured dtype for sequence data {type(value)}.")
            dm_value = numpy.array(tuple(value), dtype=np_dtype)[()]  # Construction of void type
        else:
            void_dtype, data = _convert_sequence_to_void(value)
            if void_dtype is not None and hasattr(void_dtype, "metadata") and isinstance(void_dtype.metadata, types.MappingProxyType):
                # dtype metadata is not saved by h5py so instead the metadata is saved as an attribute named '__meta__'
                meta = dict(void_dtype.metadata) or {"container": "scalar", "children": []}
                save_attr_to_group(name=name + ".__meta__", value=json.dumps(meta), group=group)
                if data:
                    dm_value = numpy.array(data, dtype=void_dtype)[()]
                else:  # If the data is an empty tuple h5py throws an error unless it is done without the dtype
                    dm_value = numpy.array(data)[()]

    if dm_value is not None:
        try:
            if existing_attr is not None:
                group.attrs[name] = dm_value
            else:
                group.attrs.create(name, dm_value)
        except OSError as e:
            print(f"Failed to save {name}, {e}")
    else:
        raise TypeError(f"{value!r}, {type(value)!r} is not supported.")

# Serialization Functions


def _serialize_dm_attrs_into_metadata_dict(data: DM_FILE_TYPES | int | float) \
        -> typing.Dict[str, DM_DICT_TYPES | dict[str, typing.Any]] | int | float:
    """Converts data in dm5 attrs, DM_FILE_TYPES, into a dict with the data at dict['__data__'] in a type that can be stored
    in the metadata dictionary.

    Information to rebuild the original type is stored in the dict with the converted data.
    Data can be int or float when there is a recursive call in the ndarray or void, otherwise it is a DM_FILE_TYPE.
    This will raise a TypeError if the type of data was not in DM_FILE_TYPES as an unhandled case.
    """

    def _serialize_void_dtype_into_metadata_dict(fields: typing.Optional[typing.Mapping[str, FieldInfo]]) \
            -> VOID_FIELD_DICT_TYPES:

        void_dict: VOID_FIELD_DICT_TYPES = {}
        if fields is None:
            return void_dict

        for name, info in fields.items():
            dtype, alignment = info[0], info[1]
            void_dict[name] = {
                '__dtype__': dtype.str,
                '__alignment__': alignment,
            }
        return void_dict

    serialized: typing.Dict[str, DM_DICT_TYPES | dict[str, typing.Any]]
    if isinstance(data, numpy.ndarray):
        serialized = {
            '__data__': [_serialize_dm_attrs_into_metadata_dict(x) for x in data.tolist()],
            '__dtype__': data.dtype.str,
            '__shape__': data.shape,
        }
    elif isinstance(data, numpy.void) and data.dtype.fields is not None:
        serialized = {
            '__data__': {
                '__data__': [_serialize_dm_attrs_into_metadata_dict(x) for x in data.tolist()],
                '__fields__': _serialize_void_dtype_into_metadata_dict(data.dtype.fields),
            },
            '__dtype__': data.dtype.str,
            '__shape__': data.shape,
        }
    elif isinstance(data, numpy.bytes_):
        serialized = {
            '__data__': decode_bytes_to_str(data),
            '__dtype__': data.dtype.str,
        }
    elif isinstance(data, (numpy.integer, numpy.bool_, numpy.floating)):
        serialized = {
            '__data__': data.item(),
            '__dtype__': data.dtype.str,
        }
    elif isinstance(data, (float, int)):
        return data
    else:
        raise TypeError(f"{data}, {type(data)} is not supported.")
    return serialized


def _deserialize_dm_attrs_from_metadata_dict(serialized: typing.Mapping[str, DM_DICT_TYPES]) \
        -> DM_FILE_TYPES:
    """Convert the metadata dictionary back to dm5 attrs data that was serialized using serialize_dm_attrs_into_metadata_dict.

    Uses the stored information in the dict about the original type, and then converts the data to be that type again.
    This will raise an exception if the dictionary passed was not one of the possible serialized versions from serialize_dm_attrs_into_metadata_dict.
    """

    def deserialize_dtype(serialized_void: VOID_FIELD_DICT_TYPES) -> numpy.dtype | None:

        names: list[str] = []
        formats: list[numpy.dtype[typing.Any]] = []
        offsets: list[int] = []

        for name, value in serialized_void.items():
            if isinstance(value, dict):
                dtype_value = value.get('__dtype__')
                if isinstance(dtype_value, str):
                    names.append(name)
                    formats.append(numpy.dtype(dtype_value))
                    alignment = value.get('__alignment__')
                    if isinstance(alignment, int):
                        offsets.append(alignment)
                    else:
                        offsets.append(0)

        if not names:
            return None

        if any(offsets):
            return numpy.dtype({'names': names, 'formats': formats, 'offsets': offsets})
        else:
            return numpy.dtype(list(zip(names, formats)))

    shape = serialized.get('__shape__')
    dtype = serialized.get('__dtype__')
    data = serialized.get('__data__')

    assert isinstance(dtype, str)  # Can only be false if the function was misused
    assert data is not None
    np_dtype = numpy.dtype(dtype) if dtype else None
    return_data: DM_FILE_TYPES | None = None
    assert np_dtype is not None
    if isinstance(np_dtype, numpy.dtypes.VoidDType):
        assert isinstance(data, dict)
        void_value = data.get('__data__')
        if isinstance(void_value, tuple):
            void_data = void_value
        elif isinstance(void_value, list):
            void_data = tuple(void_value)
        else:
            void_data = (void_value, )
            if np_dtype.fields is None or not hasattr(np_dtype.fields, "keys") or len(void_data) != len(np_dtype.fields.keys()):
                raise ValueError(f"Unable to deserialize {data}: Mismatched number of fields.")
        void_fields = data.get('__fields__')
        if isinstance(void_fields, dict):
            data_dtype = deserialize_dtype(void_fields)
            return_data = numpy.array(void_data, dtype=data_dtype)[()]
    elif numpy.issubdtype(np_dtype, numpy.ndarray):
        shape = typing.cast(typing.Tuple[int], shape)
        return_data = numpy.array(data).reshape(shape)
    elif numpy.issubdtype(np_dtype, numpy.bytes_):
        data = typing.cast(str, data)
        return_data = numpy.bytes_(data.encode())
    elif numpy.issubdtype(np_dtype, numpy.bool_):
        return_data = numpy.bool_(data)
    elif numpy.issubdtype(np_dtype, numpy.integer) or numpy.issubdtype(np_dtype, numpy.floating):
        return_data = numpy.asarray(data, dtype=np_dtype)[()]

    if return_data is not None:
        return return_data
    raise TypeError(f"{dtype!r}, {shape!r} {data!r} {type(data)!r} is not supported.")


def squash_metadata_dict(metadata_dict: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Removes the stored serialized types made by serialize_dm_attrs_into_metadata_dict leaving only the data in the metadata dict.

    This is done so the metadata dictionary structure for everything but dm_metadata is identical to what would be seen in dm3/4.
    """

    def _convert_attrs(attrs_dict: typing.Dict[str, typing.Any], base_dict: dict[str, typing.Any]) -> None:
        for key, value in attrs_dict.items():
            if isinstance(value, dict):
                data = value.get('__data__')  # Serialized attributes store the value at the key data
                if data is not None:
                    while isinstance(data, dict) and data.get('__data__') is not None:
                        data = data['__data__']  # The np.void data is another level deeper
                    value = data
            assert (isinstance(key, str))
            base_dict.update({key: value})

    def _recursive_squash_dict(base_dict: dict[str, typing.Any]) -> dict[str, typing.Any]:
        new_dict: dict[str, int | float | dict[str, typing.Any]] = {}
        for key, value in base_dict.items():
            if key == '__attrs__':
                _convert_attrs(value, new_dict)
            elif isinstance(value, dict):
                new_dict[key] = _recursive_squash_dict(base_dict[key])
        return new_dict

    return _recursive_squash_dict(metadata_dict)

# h5py Groups to dictionaries


def convert_group_to_dict(group: h5py.Group) -> dict[str, typing.Any]:
    """Converts h5py groups to a dict, with nested groups becoming nested dicts, and stores attrs as a nested dict, ignores datasets.

    Recursively visit all the nodes in the group converting attrs data to a type that can be stored in metadata dictionary DM_DICT_TYPES.
    """
    def _convert_attrs_to_dict(attrs: h5py.AttributeManager) -> dict[str, typing.Any]:
        """Converts group attributes into a dict, serializing the data from dm5 types"""
        attrs_dict: dict[str, typing.Any] = dict()
        for key, value in attrs.items():
            if isinstance(key, bytes):  # Some of the keys were encoded so this was required
                key = decode_bytes_to_str(key)
            assert (isinstance(key, str))
            if '.__meta__' in key:
                continue
            if isinstance(value, numpy.void) and key + '.__meta__' in attrs.keys():
                meta_value = attrs[key + '.__meta__']
                if isinstance(meta_value, (numpy.bytes_, bytes, bytearray)):
                    meta_json = decode_bytes_to_str(bytes(meta_value))
                else:
                    meta_json = str(meta_value)
                meta = json.loads(meta_json)
                value = _convert_void_to_sequence(value, value.dtype, meta)
            else:
                value = _serialize_dm_attrs_into_metadata_dict(value)

            attrs_dict[key] = value

        return attrs_dict

    def _recursive_group_to_dict(base_group: h5py.Group) -> dict[str, typing.Any]:
        base_dict: dict[str, typing.Any] = dict()
        attributes = base_group.attrs
        if len(attributes.items()) != 0:
            base_dict['__attrs__'] = _convert_attrs_to_dict(attributes)
        for key, value in base_group.items():
            if isinstance(value, h5py.Group):
                base_dict[key] = _recursive_group_to_dict(value)
            elif isinstance(value, h5py.Dataset):
                pass
            else:
                raise TypeError(f"Unknown type found in group {base_group}, value: {value} type: {type(value)}")
        return base_dict

    return _recursive_group_to_dict(group)


def convert_dict_to_group(base_dict: typing.Dict[str, typing.Any], group: h5py.Group) -> h5py.Group:
    """Converts a dict to group going though any nested dicts rebuilding the groups, and attached attrs. Datasets are currently ignored.

    If a nested dict named attrs is encountered then it will use that to create attributes for the parent group
    """
    def _convert_dict_to_attrs(attrs_dict: typing.Dict[str, typing.Any], base_group: h5py.Group) -> None:
        for key, value in attrs_dict.items():
            if isinstance(value, dict):
                value = _deserialize_dm_attrs_from_metadata_dict(value)
            save_attr_to_group(name=key, value=value, group=base_group)

    def _recursive_dict_to_group(recursive_dict: typing.Dict[str, typing.Any], top_group: h5py.Group) -> h5py.Group:
        for key, value in recursive_dict.items():
            if key is None or key == '':  # ensure the key is a valid name for h5py
                continue
            if key == '__attrs__':
                _convert_dict_to_attrs(value, top_group)
            elif isinstance(value, dict):
                new_group = get_or_create_group(top_group, key)
                _recursive_dict_to_group(recursive_dict[key], new_group)
            elif isinstance(value, (str, list, tuple, float, int)):
                save_attr_to_group(name=key, value=value, group=top_group)
        return top_group

    return _recursive_dict_to_group(base_dict, group)
