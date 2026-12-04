"""Exploratory comparisons of detector rankings. The unit of resampling is a video."""

import csv
import random
from pathlib import Path
from statistics import mean, quantiles

from frames import count

RULES = ("contain", "iou", "expanded")


def differences(rows):
    by_detector = [[r for r in rows if r["detector"] == d] for d in ("yunet", "haar")]
    n, m = map(count, by_detector)
    if n != m or not n:
        raise ValueError("Require a common nonempty frame denominator")
    return [
        100
        * (count(by_detector[0], **{rule: "C"}) - count(by_detector[1], **{rule: "C"}))
        / n
        for rule in RULES
    ]


def by_video(rows):
    return {
        s: differences([r for r in rows if r["source"] == s])
        for s in sorted({r["source"] for r in rows})
    }


def describe(rows):
    videos = by_video(rows)
    vectors = [(*v, v[0] - v[1]) for v in videos.values()]
    print("YuNet minus Haar in percentage points, containment / IoU / expanded")
    print("pooled", differences(rows))
    print(
        "strict + to - reversals", sum(b > 0 and j < 0 for b, j, _ in videos.values())
    )
    print(
        "strict - to + reversals", sum(b < 0 and j > 0 for b, j, _ in videos.values())
    )
    for rule, values in zip(
        (*RULES, "containment minus IoU difference"), zip(*vectors)
    ):
        n = len(values)
        rng = random.Random(20261204)
        samples = [sum(rng.choices(values, k=n)) / n for _ in range(20000)]
        q = quantiles(samples, n=40, method="inclusive")
        omitted = [(sum(values) - v) / (n - 1) for v in values]
        print(
            rule,
            "equal-video mean, central 95% resampling range, leave-one-out range",
            [
                round(x, 3)
                for x in (mean(values), q[0], q[-1], min(omitted), max(omitted))
            ],
        )
    for source, vector in videos.items():
        print(source, *(round(v, 3) for v in vector))


if __name__ == "__main__":
    with Path(__file__).with_name("frames.csv").open() as stream:
        data = [r for r in csv.DictReader(stream) if r["contain"] != "missing"]
    describe(data)
    for group in ("single", "multiple"):
        print(group, "pooled", differences([r for r in data if r["faces"] == group]))
