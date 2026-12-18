# Performance Scripts

Each script in this directory measures one part of nionswift-io, using the nionswift and nionswift-io which are
installed, and prints a report and one table row for each of its measurements. The rows are meant for a table in a wiki
or a spreadsheet, so that the results of one machine can be followed from release to release. The scripts follow the
conventions of the performance scripts of nionswift, in its `performance` directory.

| Script | Measures |
|---|---|
| `dm_export.py` | Exporting a spectrum image, a 2D spectrum, a 4D data item and a complex image of 2048 MB each, stored in HDF5, to DM5 and DM4: the time, and the peak memory which each export allocates |
| `dm_import.py` | Importing DM5 and DM4 files of a spectrum image, a 2D spectrum, a 4D data item and a complex image of 2048 MB each into a project: the time, and the peak memory which each import allocates |

The comment at the top of each script describes its work and its standard case in more detail.

## Running

Run a script with the Python environment which has Nion Swift and nionswift-io installed, on a machine with nothing else
running:

    python dm_export.py

The defaults are the standard case, and `--help` lists the options. Every script accepts `--label`, which adds a label
such as a branch name to the report and the rows, and `--profile`, which prints the functions taking the most time. The
profiler inflates the times, so a profiled run prints no rows.

## Recording

A run prints a report, then a row for each measurement. The rows fit a table with this header, one table for each
script:

    | Date | Machine | Software | Label | Options | Measurement | Samples | Median ms | P90 ms | IQR ms | Peak memory MiB |
    |---|---|---|---|---|---|---|---|---|---|---|

Peak memory is the median of the most memory which the allocations of an export or an import hold at once, as Python's
`tracemalloc` traces it. It includes the arrays of numpy, but not memory which a library allocates itself, such as the
buffers of HDF5. The scripts measure it in a second, untimed export or import, since tracing slows allocations.

Run each script three times and record all three rows. Compare rows only when they come from the same machine, script
revision, options and measurement. To compare two branches, alternate them for three rounds and label each run with its
branch.
