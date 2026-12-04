"""Exploratory threshold and common-subset checks on the paired frame data."""

import argparse
import csv
from pathlib import Path

DETECTORS = ("yunet", "haar")


def outcome(row, detector, rule, threshold=0.5):
    score = row[detector + "_" + rule]
    if score == "-":
        return "A"
    return row[detector + "_" + rule + "_label"] if float(score) >= threshold else "U"


def top_k(rows, detector, rule, k):
    # Give tied samples at the boundary equal inclusion probability.
    pairs = sorted(
        (
            (
                float(r[detector + "_" + rule]),
                r[detector + "_" + rule + "_label"] == "C",
            )
            for r in rows
            if r[detector + "_" + rule] != "-"
        ),
        reverse=True,
    )
    cutoff = pairs[k - 1][0]
    if cutoff <= 0:
        raise ValueError("Too few positive overlaps for this comparison")
    above = [c for score, c in pairs if score > cutoff]
    tied = [c for score, c in pairs if score == cutoff]
    slots = k - len(above)
    lower = sum(above) + max(0, slots - tied.count(False))
    upper = sum(above) + min(slots, sum(tied))
    expected = sum(above) + slots * sum(tied) / len(tied)
    return cutoff, len(tied), lower, expected, upper


def report(rows):
    n = len(rows)
    print("Threshold, YuNet and Haar correct counts, difference in percentage points")
    for rule in ("b", "j"):
        for t in (0.3, 0.4, 0.5, 0.6, 0.7):
            y, h = [sum(outcome(r, d, rule, t) == "C" for r in rows) for d in DETECTORS]
            print(rule, t, y, h, round(100 * (y - h) / n, 3))
    both = [r for r in rows if all(r[d + "_b"] != "-" for d in DETECTORS)]
    common = [
        r for r in both if all(outcome(r, d, "j") in ("C", "W") for d in DETECTORS)
    ]
    for name, subset in (
        ("both answer", both),
        ("both match under both rules", common),
    ):
        print(name, len(subset))
        for rule in ("b", "j"):
            print(
                rule,
                [sum(outcome(r, d, rule) == "C" for r in subset) for d in DETECTORS],
            )
    for d in DETECTORS:
        retained = [r for r in rows if outcome(r, d, "j") in ("C", "W")]
        print(
            d,
            "different winning entity among retained",
            sum(r[d + "_same"] == "0" for r in retained),
            "of",
            len(retained),
        )
        print(
            "containment winners correct on IoU-matched subset",
            sum(outcome(r, d, "b") == "C" for r in retained),
        )
    k = n // 5
    print(
        "Top",
        k,
        "by maximum overlap. Cutoff, tie size, minimum, expected and maximum correct",
    )
    for d in DETECTORS:
        for rule in ("b", "j"):
            print(d, rule, top_k(rows, d, rule, k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    with parser.parse_args().pairs.open() as stream:
        report(list(csv.DictReader(stream)))
