"""Recompute all new-video comparisons from aggregate transition counts."""

import csv
import itertools
import random
import statistics
from collections import Counter

from transfer import DETECTORS, HERE


def total(rows, **filters):
    return sum(int(r["n"]) for r in rows if all(r[k] == v for k, v in filters.items()))


def vector(rows):
    y = [r for r in rows if r["detector"] == "yunet"]
    h = [r for r in rows if r["detector"] == "haar"]
    n = total(y)
    if n != total(h) or not n:
        raise ValueError("Expected a common positive denominator")
    return n, *(
        total(y, **{rule: "C"}) - total(h, **{rule: "C"})
        for rule in ("b", "j", "scaled")
    )


def percentages(v):
    return tuple(100 * x / v[0] for x in v[1:])


def pooled(vectors):
    return tuple(map(sum, zip(*vectors, strict=True)))


def bootstrap(vectors, draws=20000):
    rng = random.Random(20261204)
    samples = [
        percentages(pooled(rng.choices(vectors, k=len(vectors)))) for _ in range(draws)
    ]
    intervals = []
    for col in zip(*samples, strict=True):
        q = statistics.quantiles(col, n=40, method="inclusive")
        intervals.append((q[0], q[-1]))
    return intervals


def ranking_draw(totals):
    """Each detector contributes containment and IoU correct counts."""
    b, j = zip(*totals, strict=True)
    dy, dj = b[0] - b[1], j[0] - j[1]
    reversals = sum(
        (b[a] - b[c]) * (j[a] - j[c]) < 0
        for a, c in itertools.combinations(range(len(DETECTORS)), 2)
    )
    winners = all(
        col[DETECTORS.index(d)] == max(col) and col.count(max(col)) == 1
        for col, d in [(b, "buffalo"), (j, "ssd")]
    )
    return dy - dj, dy > 0 > dj, winners, reversals


def ranking_bootstrap(rows, draws=20000):
    """Post hoc checks using identical paired draws to the primary analysis."""
    grouped = {}
    for r in rows:
        grouped.setdefault(r["source"], []).append(r)
    videos = [
        (
            total(group, detector="yunet"),
            *(
                total(group, detector=d, **{rule: "C"})
                for d in DETECTORS
                for rule in ("b", "j")
            ),
        )
        for _, group in sorted(grouped.items())
    ]
    rng = random.Random(20261204)
    shifts = []
    predicted = winners = 0
    counts = Counter()
    for _ in range(draws):
        n, *flat = pooled(rng.choices(videos, k=len(videos)))
        shift, reversal, both, count = ranking_draw(
            list(zip(flat[::2], flat[1::2], strict=True))
        )
        shifts.append(100 * shift / n)
        predicted += reversal
        winners += both
        counts[count] += 1
    q = statistics.quantiles(shifts, n=40, method="inclusive")
    return (q[0], q[-1]), predicted, winners, counts


def transitions(rows):
    lost = total(rows, b="C", j="U")
    switches = total(rows, b="W", j="C") - total(rows, b="C", j="W")
    return lost, switches


def comparisons(rows):
    values = {
        d: tuple(total(rows, detector=d, **{k: "C"}) for k in ("b", "j"))
        for d in DETECTORS
    }
    for a, b in itertools.combinations(DETECTORS, 2):
        x, y = (i - j for i, j in zip(values[a], values[b], strict=True))
        yield a, b, x, y, "reversal" if x * y < 0 else "tie" if x * y == 0 else "same"


def pair_stability(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["source"], []).append(row)
    local = [list(comparisons(group)) for group in groups.values()]
    for i, (a, b, x, y, kind) in enumerate(comparisons(rows)):
        margins = [(v[i][2], v[i][3]) for v in local]
        same = sum(u * v > 0 for u, v in margins)
        opposite = sum(u * v < 0 for u, v in margins)
        tied = len(margins) - same - opposite
        stable = sum((x - u) * x > 0 and (y - v) * y > 0 for u, v in margins)
        yield a, b, x, y, kind, same, opposite, tied, stable


def by_source(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["source"], []).append(r)
    return {s: vector(group) for s, group in sorted(groups.items())}


def report(all_rows):
    print("Missing decodes", total(all_rows, detector="yunet", b="missing"))
    rows = [r for r in all_rows if r["b"] != "missing"]
    print(
        "Pair, pooled margins and ordering, same/reversed/tied videos, omissions preserving both strict signs"
    )
    for row in pair_stability(rows):
        print(*row)
    vectors = list(by_source(rows).values())
    sums = pooled(vectors)
    print(
        "Pooled N, YuNet minus Haar count margins (containment, IoU, scaled IoU)", sums
    )
    print("Pooled percentage points", percentages(sums))
    print("Central 95% source resampling ranges", bootstrap(vectors))
    print(
        "Post hoc paired shift interval, predicted reversal draws, both unique winners, reversal histogram",
        ranking_bootstrap(rows),
    )
    leave = [
        percentages(tuple(x - y for x, y in zip(sums, v, strict=True))) for v in vectors
    ]
    print("Omit one ranges", [(min(c), max(c)) for c in zip(*leave, strict=True)])
    print(
        "Video signs in the same order",
        Counter(tuple((x > 0) - (x < 0) for x in v[1:]) for v in vectors),
    )
    for name, subset in [
        ("all", rows),
        ("single", [r for r in rows if r["faces"] == "single"]),
        ("multiple", [r for r in rows if r["faces"] == "multiple"]),
        ("both original detectors answer", [r for r in rows if r["both"] == "yes"]),
    ]:
        print(name, "N and margins", vector(subset))
        for d in DETECTORS:
            data = [r for r in subset if r["detector"] == d]
            print(
                d,
                "C/W/U/A",
                *[
                    tuple(total(data, **{k: v}) for v in "CWUA")
                    for k in (
                        ("b", "j", "scaled") if d in ("yunet", "haar") else ("b", "j")
                    )
                ],
                "losses, net switches",
                transitions(data),
            )
        for pair in comparisons(subset):
            print(*pair)


if __name__ == "__main__":
    with (HERE / "transfer.csv").open() as f:
        report(list(csv.DictReader(f)))
