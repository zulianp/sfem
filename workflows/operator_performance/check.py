#!/usr/bin/env python3
"""Compares a run of the operators' benchmark with a recorded one.

    check.py <recorded.csv> <new.csv>... [--slower 0.05]

A row is one function of one operator on one mesh.  It fails where the new rate, the best of the new files, is more than
`--slower` below that of the slowest recorded run (a run that took over 1.25 of the median counts as 1.25), where its
result is further from that of the operator it stands for than it was (`difference`, of the stored tangents), and where no
new file has it: a function that is not measured any more is not one that is as fast as before.  Exit status 1 if any row
fails.
"""

import argparse
import csv
import sys

KEY = ("machine", "space", "threads", "real_bits", "scalar_bits", "element", "level", "geometry", "distort", "layout",
       "operator", "function", "dofs")

#: A recorded run that took longer than this, in medians, was disturbed: it is no measure of the build.
OUTLIER = 1.25

#: How much the difference of a result may grow, as a factor, and what is rounding whatever it was before.
LESS_ACCURATE, ROUNDING = 1.2, 1e-6


def rows_of(*paths):
    """The rows of the files by what was measured; the fastest of those measured more than once."""
    rows = {}
    for path in paths:
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                key = tuple(row[name] for name in KEY)
                if key not in rows or float(row["seconds_median"]) < float(rows[key]["seconds_median"]):
                    rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recorded")
    parser.add_argument("new", nargs="+")
    parser.add_argument("--slower", type=float, default=0.05, help="the loss that fails, as a fraction (default 0.05)")
    options = parser.parse_args()

    recorded, new = rows_of(options.recorded), rows_of(*options.new)
    failed = 0
    for key in sorted(recorded):
        name = " ".join(value for value in key if value)
        if key not in new:
            failed += 1
            print("not measured: %s" % name)
            continue
        median = float(recorded[key]["seconds_median"])
        slowest = min(float(recorded[key].get("seconds_slowest_run") or median), OUTLIER * median)
        ratio = slowest / float(new[key]["seconds_median"])
        if ratio < 1 - options.slower:
            failed += 1
            print("%.2fx: %s, %s -> %s MDOF/s" % (ratio, name, recorded[key]["mdof_per_s"], new[key]["mdof_per_s"]))
        before, now = float(recorded[key]["difference"]), float(new[key]["difference"])
        if before >= 0 and not now <= max(LESS_ACCURATE * before, ROUNDING):
            failed += 1
            print("difference %g -> %g: %s" % (before, now, name))
    commits = ["/".join(sorted({row["commit"] for row in rows.values()})) for rows in (recorded, new)]
    print("%d rows of %s against %s: %d failed, %d new ones" % (
        len(recorded), commits[1], commits[0], failed, len(new.keys() - recorded.keys())))
    return 1 if failed or not recorded else 0


if __name__ == "__main__":
    sys.exit(main())
