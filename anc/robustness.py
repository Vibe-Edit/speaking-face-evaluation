"""Exact pooled ranking intervals, deletion checks and follow-up diagnostics."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from sensitivity import DETECTORS, outcome


def steps(rows, rule):
    # A correct vote with maximum m counts throughout (0,m], including m.
    events = defaultdict(Counter)
    counts = Counter({r["source"]: 0 for r in rows})
    for r in rows:
        for d, sign in zip(DETECTORS, (1, -1)):
            if r[d + "_" + rule + "_label"] == "C":
                m = float(r[d + "_" + rule])
                if m > 0:
                    events[m][r["source"]] += sign
                    counts[r["source"]] += sign
    lo = 0
    events[1.0]
    for hi, removed in sorted(events.items()):
        gap = sum(counts.values())
        yield lo, hi, gap, gap - max(counts.values()), gap - min(counts.values())
        counts.subtract(removed)
        lo = hi


def intervals(rows, rule, delete=False):
    runs = []
    for lo, hi, gap, low, high in steps(rows, rule):
        if not delete:
            low = high = gap
        sign = "YuNet" if low > 0 else "Haar" if high < 0 else "tie or unstable"
        if runs and runs[-1][2] == sign:
            runs[-1] = (runs[-1][0], hi, sign)
        else:
            runs.append((lo, hi, sign))
    return runs


def prefixes(rows, detector, rule):
    """Min and max correct at each positive-overlap prefix, allowing arbitrary tie order."""
    groups = defaultdict(Counter)
    for row in rows:
        value = row[detector + "_" + rule]
        if value != "-" and float(value) > 0:
            groups[float(value)][row[detector + "_" + rule + "_label"]] += 1
    above = 0
    for _, group in sorted(groups.items(), reverse=True):
        for n in range(1, group.total() + 1):
            yield above + max(0, n - group["W"]), above + min(n, group["C"])
        above += group["C"]


def bounds(rows, rule):
    for (yl, yh), (hl, hh) in zip(*(prefixes(rows, d, rule) for d in DETECTORS)):
        yield yl - hh, yh - hl


def write_bounds(rows):
    import sys

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["k", "b_min", "b_max", "j_min", "j_max"])
    for k, (b, j) in enumerate(
        zip(bounds(rows, "b"), bounds(rows, "j"), strict=True), 1
    ):
        writer.writerow([k, *b, *j])


def coverage(rows, rule):
    runs = []
    for k, (lo, hi) in enumerate(bounds(rows, rule), 1):
        sign = "YuNet" if lo > 0 else "Haar" if hi < 0 else "tie possible"
        if runs and runs[-1][2] == sign:
            runs[-1] = (runs[-1][0], k, sign)
        else:
            runs.append((k, k, sign))
    return runs


def report(rows):
    for rule in ("b", "j"):
        print("equal count", rule, coverage(rows, rule))
    for rule in ("b", "j"):
        for delete in (False, True):
            print(rule, "omit one", delete, intervals(rows, rule, delete))
    if "bin" not in rows[0]:
        return
    offsets = [abs(float(r["offset_ms"])) for r in rows]
    print(
        "absolute decode offset in ms, median and maximum",
        median(offsets),
        max(offsets),
    )
    for d in DETECTORS:
        for rule in ("b", "j"):
            print(d, "central", rule, Counter(r[d + "_central_" + rule] for r in rows))
        for group in ("correct", "lost"):
            sub = [
                r
                for r in rows
                if outcome(r, d, "b") == "C"
                and (group == "correct" or outcome(r, d, "j") == "U")
            ]
            print(
                d,
                group,
                len(sub),
                "median width and height ratios",
                *[
                    median(float(r[d + "_" + k + "_ratio"]) for r in sub)
                    for k in ("width", "height")
                ],
            )
        impossible = [
            r
            for r in rows
            if outcome(r, d, "b") == "C"
            and outcome(r, d, "j") == "U"
            and r[d + "_feasible"] == "no"
        ]
        print(
            d,
            "expanded after infeasible translation",
            Counter(outcome(r, d, "expanded") for r in impossible),
        )


def grid(rows):
    import sys
    from bisect import bisect_left

    keys = [d + "_" + rule for rule in ("b", "j") for d in DETECTORS]
    scores = {
        k: sorted(float(r[k]) for r in rows if r[k + "_label"] == "C") for k in keys
    }
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["index", "n", *keys])
    for i in range(1, 741):
        out.writerow(
            [i, len(rows), *(len(a) - bisect_left(a, i / 740) for a in scores.values())]
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--grid", action="store_true")
    opts.add_argument("--bounds", action="store_true")
    args = parser.parse_args()
    with args.pairs.open() as f:
        (grid if args.grid else write_bounds if args.bounds else report)(
            list(csv.DictReader(f))
        )
