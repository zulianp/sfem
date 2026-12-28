#!/usr/bin/env python3
"""Compares a run of the operators' benchmark with a recorded one.

    check.py <recorded.csv> <new.csv> [--slower 0.05]

A row is one function of one operator on one mesh.  It fails where the new rate is more than `--slower` below the
recorded one, and where the new file does not have it: a function that is not measured any more is not one that is
as fast as before.  Exit status 1 if any row fails.
"""

import argparse
import csv
import sys

KEY = ("machine", "space", "threads", "real_bits", "scalar_bits", "element", "level", "geometry", "distort", "layout",
       "operator", "function", "dofs")


def rows_of(path):
    """The rows of a file by what was measured; the fastest of those measured more than once."""
    rows = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(row[name] for name in KEY)
            if key not in rows or float(row["seconds_median"]) < float(rows[key]["seconds_median"]):
                rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recorded")
    parser.add_argument("new")
    parser.add_argument("--slower", type=float, default=0.05, help="the loss that fails, as a fraction (default 0.05)")
    options = parser.parse_args()

    recorded, new = rows_of(options.recorded), rows_of(options.new)
    failed = 0
    for key in sorted(recorded):
        name = " ".join(value for value in key if value)
        if key not in new:
            failed += 1
            print("not measured: %s" % name)
            continue
        ratio = float(recorded[key]["seconds_median"]) / float(new[key]["seconds_median"])
        if ratio < 1 - options.slower:
            failed += 1
            print("%.2fx: %s, %s -> %s MDOF/s" % (ratio, name, recorded[key]["mdof_per_s"], new[key]["mdof_per_s"]))
    commits = ["/".join(sorted({row["commit"] for row in rows.values()})) for rows in (recorded, new)]
    print("%d rows of %s against %s: %d failed, %d new ones" % (
        len(recorded), commits[1], commits[0], failed, len(new.keys() - recorded.keys())))
    return 1 if failed or not recorded else 0


if __name__ == "__main__":
    sys.exit(main())
