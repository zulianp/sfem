#!/usr/bin/env python3
"""Merges runs of the operators' benchmark into one recorded file, a row for each function measured.

    record.py <run.csv>... > gh200.csv

The time of a row is the median over the runs, `seconds_slowest_run` the largest of them: single rows of the host differ
by more than 5 % between two runs of one build, and check.py must not take that for a loss.  Every run has to have
every row.
"""

import csv
import statistics
import sys

from check import KEY


def main():
    runs = []
    for path in sys.argv[1:]:
        with open(path, newline="") as file:
            runs.append({tuple(row[name] for name in KEY): row for row in csv.DictReader(file)})
    if not runs or any(run.keys() != runs[0].keys() for run in runs):
        sys.exit("give one or more runs of the same cases")
    if len({row["commit"] for run in runs for row in run.values()}) != 1:
        sys.exit("the runs are of different commits")
    writer = None
    for key, row in runs[0].items():
        seconds = [float(run[key]["seconds_median"]) for run in runs]
        row = dict(row, seconds_median="%.6g" % statistics.median(seconds),
                   seconds_min=min((run[key]["seconds_min"] for run in runs), key=float),
                   mdof_per_s="%.5g" % (1e-6 * float(row["dofs"]) / statistics.median(seconds)),
                   seconds_slowest_run="%.6g" % max(seconds), runs=len(runs))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
