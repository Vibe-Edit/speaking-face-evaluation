"""Regenerate the paper's counts and percentages from the anonymous contingency table."""

import csv
from collections import Counter
from pathlib import Path

with Path(__file__).with_name("counts.csv").open() as stream:
    rows = list(csv.DictReader(stream))
single = [r for r in rows if r["audible"] == "1"]


def count(data):
    return sum(int(r["words"]) for r in data)


def report(data, field):
    counts = Counter()
    for r in data:
        counts[r[field]] += int(r["words"])
    n, c, w, u = count(data), counts["C"], counts["W"], counts["U"]
    assert n == c + w + u + counts["-"]
    print(
        f"{field:14} n={n:4} correct={c:4} wrong={w:3} unmatched={u:3} absent={counts['-']:3}"
        f" agreement={(100 * c / (c + w) if c + w else float('nan')):6.2f}% yield={100 * c / n:6.2f}%"
    )
    return c, w, u


for source in sorted({r["source"] for r in rows}) + ["pooled"]:
    data = [r for r in single if source in ("pooled", r["source"])]
    print(source)
    for field in (
        "contain2",
        "iou2",
        "contain0",
        "iou0",
        "iou30_2",
        "iou70_2",
        "large_contain",
        "large_iou",
    ):
        report(data, field)
    print(
        "correct to unmatched",
        count(r for r in data if r["contain2"] == "C" and r["iou2"] == "U"),
    )
print("Both methods emit a candidate")
paired = [r for r in single if r["support"] != "0" and r["large_contain"] != "-"]
for field in ("contain2", "large_contain", "iou2", "large_iou"):
    report(paired, field)
for k in (1, 2, 3, 5):
    print("Minimum frames", k)
    kept = [r for r in single if int(r["support"][0]) >= k]
    for field in ("contain2", "iou2"):
        c, w, u = report(kept, field)
        print(f"correct / all eligible = {100 * c / count(single):.2f}%")
for group in ("0", "1", "2"):
    data = [r for r in rows if r["audible"] == group]
    print(
        "Audible group",
        group,
        "with candidate / total",
        count(r for r in data if r["support"] != "0"),
        count(data),
    )
lost = [r for r in single if r["contain2"] == "C" and r["iou2"] == "U"]
for source in sorted({r["source"] for r in rows}) + ["pooled"]:
    data = [r for r in lost if source in ("pooled", r["source"])]
    print(
        source,
        "lost by translation feasibility",
        {
            k: count(r for r in data if r["translation_possible"] == k)
            for k in ("yes", "no", "-")
        },
    )
print(
    "All intervals",
    count(rows),
    "with nearby annotation",
    count(r for r in rows if r["audible"] != "NA"),
)
print("Paired transitions at 0.50")
for pair in sorted({(r["contain2"], r["iou2"]) for r in single}):
    print(pair, count(r for r in single if (r["contain2"], r["iou2"]) == pair))
print("Expansion at fixed track selection")
report(single, "expanded2")
print("Expansion among losses")
report(lost, "expanded2")
print(
    "Every detection smaller than half the target area",
    count(r for r in lost if r["all_small"] == "yes"),
)
for group in ("single", "multiple"):
    data = [r for r in single if r["faces"] == group]
    print("Annotated faces", group)
    for field in ("contain2", "iou2", "expanded2", "large_contain", "large_iou"):
        report(data, field)
print("Leave-one-video-out change in C/N (percentage points)")
for source in sorted({r["source"] for r in single}):
    data = [r for r in single if r["source"] != source]
    print(
        source,
        100
        * (
            count(r for r in data if r["contain2"] == "C")
            - count(r for r in data if r["iou2"] == "C")
        )
        / count(data),
    )
