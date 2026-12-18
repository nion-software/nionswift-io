# Time importing large DM files through Swift's import, and measure the peak memory each import allocates.
#
# The script first creates a project in a temporary directory with a spectrum image, a 2D spectrum (a stack of spectra)
# and a 4D data item of images, each of about --megabytes of float32 data, and a complex image of about --megabytes of
# complex64 data, which the project stores in HDF5 at that size. --kinds selects some of them. It exports each of them
# to the DM files it imports, along with a small data item of each kind. This is not timed. Each import then runs in a
# new Python process, which opens the project, loads the DM plug-in as Swift does, and imports one file into the project
# as a user's import does, reading the file and writing its data into the project's storage. It first imports the small
# data item of the same kind, which is not measured, so that the measurement leaves out the costs of a first import, such
# as loading modules. It records how long the import takes, then imports the file again while tracemalloc traces memory,
# and records the most memory which the allocations of the import hold at once. tracemalloc sees the arrays of numpy, but
# not memory which a library allocates itself, such as the buffers of HDF5. The process deletes the data which each import
# writes into the project.
#
# DM stores the spectra of a spectrum image and a 2D spectrum with their energy axis first, so the reader moves the axes
# of those data items; the 4D data item keeps its axes and is a reference for the others. DM3 and DM4 store complex data
# as a struct array, unlike the other data types. Creating the complex image needs a Swift which can reserve complex
# data in HDF5.
#
# The standard case is 2048 MB of each kind, imported from DM5 and from DM4, three times each:
#     python dm_import.py
import argparse
import asyncio
import cProfile
import datetime
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import pstats
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import typing

import numpy

from nion.data import DataAndMetadata
from nion.swift import Facade
from nion.swift.model import DataItem
from nion.swift.model import DocumentModel
from nion.swift.model import ImportExportManager
from nion.swift.model import PlugInManager
from nion.swift.model import Profile
from nion.swift.model import Project
from nionswift_plugin import DM_IO

NAME = "dm_import"

# the revision of the measured work.
REVISION = 1

# the packages whose versions the report lists.
PACKAGES = ("nionswift-io", "nionswift", "niondata", "h5py")

# an import prints its result on a line which starts with this, and the script reads it back.
RESULT_PREFIX = "RESULT "

# the writer of each format, which creates the files, and its file extension.
FORMATS = {"dm5": ("dm5-io-handler", "dm5"), "dm4": ("dm-io-handler", "dm4")}

# the data items of the project, in the order of the measurements, with the data type of each.
KINDS = {"spectrum_image": numpy.float32, "spectra_2d": numpy.float32, "images_4d": numpy.float32, "complex_image": numpy.complex64}

# the size in MB of the small data item of each kind which an import process imports first.
WARM_UP_MEGABYTES = 1


def positive_int(text: str) -> int:
    """Return text as an integer, for an option which must be at least one."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def get_statistics(times: typing.Sequence[float]) -> tuple[float, float, float]:
    """Return the median, 90th percentile and interquartile range of times, in milliseconds."""
    times_ms = sorted(time_s * 1000 for time_s in times)
    quartiles = statistics.quantiles(times_ms, n=4) if len(times_ms) > 1 else [times_ms[0]] * 3
    iqr_ms = quartiles[2] - quartiles[0]
    return statistics.median(times_ms), times_ms[int(len(times_ms) * 0.9)], iqr_ms


def get_version(distribution_name: str) -> str:
    """Return the installed version of a distribution."""
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        # a checkout on the path which is not installed has no version.
        return "not installed"


def print_report(parser: argparse.ArgumentParser, arguments: argparse.Namespace, measurements: typing.Sequence[tuple[str, typing.Sequence[float], typing.Sequence[int]]],
                 details: typing.Mapping[str, int | float | str]) -> None:
    """Print the report of a run, then one table row for each measurement unless the run was profiled.

    measurements holds the name of each measurement, its times in seconds and its peak memory in bytes. details
    holds counts which confirm that the run measured what it intends.
    """
    date_text = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    options_text = " ".join(f"{name}={','.join(value) if isinstance(value, list) else value}" for name, value in vars(arguments).items()
                            if name not in ("label", "profile") and value != parser.get_default(name)) or "defaults"
    versions = {distribution_name: get_version(distribution_name) for distribution_name in PACKAGES}
    print(f"{NAME}, revision {REVISION}")
    print(f"date      {date_text}")
    if arguments.label:
        print(f"label     {arguments.label}")
    print(f"machine   {platform.node()}, {platform.platform()}, {os.cpu_count()} processors")
    print(f"software  Python {platform.python_version()}, numpy {numpy.__version__}, " + ", ".join(f"{name} {version}" for name, version in versions.items()))
    print(f"options   {options_text}")
    if details:
        print("details   " + ", ".join(f"{name} {value}" for name, value in details.items()))
    rows = list[str]()
    for measurement_name, times, peak_memories in measurements:
        median_ms, p90_ms, iqr_ms = get_statistics(times)
        peak_memory_mib = statistics.median(peak_memories) / 2**20
        print(f"{measurement_name:19} median {median_ms:.3f} ms  p90 {p90_ms:.3f} ms  iqr {iqr_ms:.3f} ms  peak memory {peak_memory_mib:.0f} MiB  ({len(times)} samples)")
        rows.append(f"| {date_text} | {platform.node()} | nionswift-io {versions['nionswift-io']} | {arguments.label} | {options_text} | {measurement_name} | {len(times)} "
                    f"| {median_ms:.3f} | {p90_ms:.3f} | {iqr_ms:.3f} | {peak_memory_mib:.0f} |")
    if arguments.profile:
        print("The profiler inflates the times, so there are no table rows.")
    else:
        print()
        print("\n".join(rows))


def parse_arguments() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Return the parser and the options from the command line."""
    parser = argparse.ArgumentParser(description="Time importing large DM files through Swift's import, and measure the peak memory each import allocates.")
    parser.add_argument("--label", default="", help="a label for the results, such as a branch name")
    parser.add_argument("--profile", action="store_true", help="print the functions taking the most time, which inflates the times")
    parser.add_argument("--imports", type=positive_int, default=3, help="the imports timed for each data item and format, each in a new process")
    parser.add_argument("--formats", choices=("both", *FORMATS), default="both", help="the formats imported")
    parser.add_argument("--megabytes", type=positive_int, default=2048, help="the size of each data item in MB")
    parser.add_argument("--kinds", nargs="+", choices=tuple(KINDS), default=list(KINDS), help="the data items imported")
    # an import runs this script in a new process, with the directory of the project, the data item and the format.
    parser.add_argument("--import-directory", type=pathlib.Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--import-kind", choices=tuple(KINDS), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--import-format", choices=tuple(FORMATS), default=None, help=argparse.SUPPRESS)
    return parser, parser.parse_args()


def get_kinds(arguments: argparse.Namespace) -> typing.Sequence[str]:
    """Return the kinds of data item in --kinds, each once, in the order of KINDS."""
    return [kind for kind in KINDS if kind in arguments.kinds]


def get_shape_and_data_descriptor(kind: str, megabytes: int) -> tuple[tuple[int, ...], DataAndMetadata.DataDescriptor]:
    """Return the shape and the data descriptor of a data item of the given kind and about the given size."""
    item_count = megabytes * 1_000_000 // numpy.dtype(KINDS[kind]).itemsize
    if kind == "spectrum_image":
        side = max(int(math.sqrt(item_count / 1024)), 1)
        return (side, side, 1024), DataAndMetadata.DataDescriptor(False, 2, 1)
    if kind == "spectra_2d":
        return (max(item_count // 1024, 1), 1024), DataAndMetadata.DataDescriptor(False, 1, 1)
    if kind == "complex_image":
        side = max(int(math.sqrt(item_count)), 1)
        return (side, side), DataAndMetadata.DataDescriptor(False, 0, 2)
    side = max(int(math.sqrt(item_count / (256 * 256))), 1)
    return (side, side, 256, 256), DataAndMetadata.DataDescriptor(False, 2, 2)


def append_data_item(document_model: DocumentModel.DocumentModel, kind: str, title: str, megabytes: int) -> int:
    """Append a data item of the given kind, title and size in MB, with random data, to document_model.

    Returns the size of the data in bytes.
    """
    shape, data_descriptor = get_shape_and_data_descriptor(kind, megabytes)
    dtype = numpy.dtype(KINDS[kind])
    data_item = DataItem.DataItem(large_format=True)
    data_item.title = title
    document_model.append_data_item(data_item)
    try:
        data_item.reserve_data(data_shape=shape, data_dtype=dtype, data_descriptor=data_descriptor)
    except ValueError:
        # h5py refuses the fill value which an earlier Swift gives a complex dataset.
        sys.exit(f"This Swift can't reserve {dtype} data in HDF5. Leave {kind} out of --kinds.")
    # write the data in parts of about 64 MB, so that creating the project doesn't hold a whole data item.
    row_bytes = int(numpy.prod(shape[1:])) * dtype.itemsize
    rows_per_part = max(64_000_000 // row_bytes, 1)
    random_generator = numpy.random.default_rng(0)
    with data_item.data_ref() as data_ref:
        data = data_ref.data
        assert data is not None
        for start in range(0, shape[0], rows_per_part):
            row_count = min(rows_per_part, shape[0] - start)
            part_shape = (row_count,) + shape[1:]
            part = random_generator.random(part_shape, dtype=numpy.float32)
            if dtype.kind == "c":
                part = part + 1j * random_generator.random(part_shape, dtype=numpy.float32)
            data[start:start + row_count] = part
    return math.prod(shape) * dtype.itemsize


def create_project(arguments: argparse.Namespace, work_directory: pathlib.Path, export_formats: typing.Sequence[str]) -> tuple[int, int]:
    """Create a profile and a project in work_directory with one data item of each kind in --kinds, and a small one of each
    kind to import first, and export each of them to a file of each format in the files directory of work_directory.

    Returns the total size in bytes of the data items which are measured, and the total size in bytes of their files.
    """
    (work_directory / "Profiles").mkdir(parents=True)
    (work_directory / "files").mkdir()
    event_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(event_loop)
    # start the DM plug-in's extension through the API broker, as Swift does when it loads the plug-in.
    Facade.initialize()
    dm_extension = DM_IO.DM3IOExtension(PlugInManager.APIBroker())
    profile, _ = Profile.establish_profile(work_directory / "Profiles" / "Benchmark.nsprof", event_loop)
    assert profile
    project_reference = profile.create_project(work_directory / "Projects", "Benchmark")
    assert project_reference
    profile.read_project(project_reference)
    document_model = project_reference.document_model
    assert document_model
    total_bytes = 0
    file_bytes = 0
    for kind in get_kinds(arguments):
        append_data_item(document_model, kind, f"warm_up_{kind}", WARM_UP_MEGABYTES)
        total_bytes += append_data_item(document_model, kind, kind, arguments.megabytes)
    for data_item in document_model.data_items:
        display_item = document_model.get_display_item_for_data_item(data_item)
        assert display_item
        for export_format in export_formats:
            writer_id, extension = FORMATS[export_format]
            writer = ImportExportManager.ImportExportManager().get_writer_by_id(writer_id)
            assert writer
            file_path = work_directory / "files" / f"{data_item.title}.{extension}"
            writer.write_display_item(display_item, file_path, extension)
            if not data_item.title.startswith("warm_up_"):
                file_bytes += file_path.stat().st_size
    project_reference.unload_project()
    profile.close()
    dm_extension.close()
    event_loop.close()
    return total_bytes, file_bytes


def import_file(project: Project.Project, file_path: pathlib.Path) -> None:
    """Import the file into the project as Swift's import does, then delete the data which the import writes."""
    import_data = ImportExportManager.ImportExportManager().read_import_data(file_path, project.project_storage_system)
    assert len(import_data.storage_handlers) == 1
    for storage_handler in import_data.storage_handlers:
        storage_file_path = pathlib.Path(storage_handler.reference)
        storage_handler.close()
        storage_file_path.unlink()


def import_data_item(arguments: argparse.Namespace) -> None:
    """Open the project in --import-directory, import the file of --import-kind in --import-format, and print the result."""
    event_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(event_loop)
    # start the DM plug-in's extension through the API broker, as Swift does when it loads the plug-in.
    Facade.initialize()
    dm_extension = DM_IO.DM3IOExtension(PlugInManager.APIBroker())
    profile, _ = Profile.establish_profile(arguments.import_directory / "Profiles" / "Benchmark.nsprof", event_loop)
    assert profile
    project_reference = profile.project_references[0]
    profile.read_project(project_reference)
    project = project_reference.project
    assert project
    _, extension = FORMATS[arguments.import_format]
    files_directory = arguments.import_directory / "files"
    import_file(project, files_directory / f"warm_up_{arguments.import_kind}.{extension}")
    file_path = files_directory / f"{arguments.import_kind}.{extension}"
    profiler = cProfile.Profile() if arguments.profile else None
    if profiler:
        profiler.enable()
    start = time.perf_counter()
    import_file(project, file_path)
    import_time = time.perf_counter() - start
    if profiler:
        profiler.disable()
        pstats.Stats(profiler).sort_stats("tottime").print_stats(15)
    # import again while tracing memory, since tracing slows allocations and would inflate the time.
    tracemalloc.start()
    import_file(project, file_path)
    peak_memory = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    project_reference.unload_project()
    profile.close()
    dm_extension.close()
    event_loop.close()
    print(RESULT_PREFIX + json.dumps({"time": import_time, "peak_memory": peak_memory}))


def main() -> None:
    parser, arguments = parse_arguments()
    if arguments.import_directory:
        import_data_item(arguments)
        return
    export_formats = tuple(FORMATS) if arguments.formats == "both" else (arguments.formats,)
    kinds = get_kinds(arguments)
    measurements = {f"{kind}_{export_format}": (list[float](), list[int]()) for export_format in export_formats for kind in kinds}
    with tempfile.TemporaryDirectory() as temporary_directory:
        work_directory = pathlib.Path(temporary_directory)
        total_bytes, file_bytes = create_project(arguments, work_directory, export_formats)
        # alternate the measurements in each round, so that drift over time affects them alike.
        for _ in range(arguments.imports):
            for export_format in export_formats:
                for kind in kinds:
                    command = [sys.executable, __file__, "--import-directory", str(work_directory), "--import-kind", kind, "--import-format", export_format]
                    if arguments.profile:
                        command.append("--profile")
                    completed = subprocess.run(command, capture_output=True, text=True, check=False)
                    result_lines = [line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)]
                    if completed.returncode != 0 or not result_lines:
                        sys.exit(f"An import failed.\n{completed.stdout}{completed.stderr}")
                    if arguments.profile:
                        print("\n".join(line for line in completed.stdout.splitlines() if not line.startswith(RESULT_PREFIX)))
                    result = json.loads(result_lines[-1][len(RESULT_PREFIX):])
                    times, peak_memories = measurements[f"{kind}_{export_format}"]
                    times.append(result["time"])
                    peak_memories.append(result["peak_memory"])
    details = {"data_megabytes": round(total_bytes / 1e6), "file_megabytes": round(file_bytes / 1e6)}
    print_report(parser, arguments, [(name, times, peak_memories) for name, (times, peak_memories) in measurements.items()], details)


if __name__ == "__main__":
    main()
