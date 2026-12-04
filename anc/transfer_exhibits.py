"""Data-dependent exhibits for the separate-video test and opening comparison."""

import csv

from transfer import HERE
from transfer_report import (
    bootstrap,
    by_source,
    pair_stability,
    percentages,
    total,
    transitions,
    vector,
)

LABELS = {
    "yunet": "YuNet",
    "haar": "Haar",
    "mtcnn": "MTCNN",
    "ssd": "SSD",
    "buffalo": "SCRFD",
}


def read(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def margins(rows):
    discovery = read("frames.csv")
    easy = [r for r in read("audiovisual.csv") if r["selector"] == "largest"]

    def gap(data, column, multiplicity, key):
        def count(d, only_correct=False):
            return sum(
                int(r[multiplicity])
                for r in data
                if r[key] == d and (not only_correct or r[column] == "C")
            )

        assert count("yunet") == count("haar")
        return 100 * (count("yunet", True) - count("haar", True)) / count("yunet")

    return [
        (
            "AVA discovery",
            gap(discovery, "contain", "frames", "detector"),
            gap(discovery, "iou", "frames", "detector"),
        ),
        ("AVA follow-up", *percentages(vector(rows))[:2]),
        (
            "EasyCom, heads",
            gap(easy, "head_b", "n", "proposals"),
            gap(easy, "head_j", "n", "proposals"),
        ),
    ]


def overview(rows):
    data = margins(rows)

    def x(v):
        return 109 + (v + 15) * 6.85

    yield r"\begin{picture}(420,118)\sffamily\small"
    yield r"\put(109,106){\makebox(103,10)[l]{Haar leads}}"
    yield r"\put(212,106){\makebox(188,10)[r]{YuNet leads}}"
    for v in (-10, 0, 10, 20):
        shade = "black!65" if not v else "black!16"
        yield rf"\put({x(v):.2f},24){{\textcolor{{{shade}}}{{\rule{{.5pt}}{{77pt}}}}}}"
        yield rf"\put({x(v):.2f},11){{\makebox(0,10){{{v}}}}}"
    for i, (name, b, j) in enumerate(data):
        y = 90 - 27 * i
        yield rf"\put(0,{y - 5}){{\makebox(100,10)[l]{{{name}}}}}"
        yield rf"\put({x(min(b, j)):.2f},{y}){{\textcolor{{black!40}}{{\rule{{{abs(x(b) - x(j)):.2f}pt}}{{1pt}}}}}}"
        for value, color, mark in [
            (b, "ink", r"\circle*{6}"),
            (j, "rust", r"\circle{6}"),
        ]:
            pos, anchor = (
                (x(value) - 7, "r") if value == min(b, j) else (x(value) + 7, "l")
            )
            yield rf"\put({x(value):.2f},{y}){{\color{{{color}}}{mark}}}"
            yield rf"\put({pos:.2f},{y - 5}){{\makebox(0,10)[{anchor}]{{\textcolor{{{color}}}{{{value:+.2f}}}}}}}"
    yield r"\put(108,0){\makebox(294,10){YuNet minus Haar in percentage points}}"
    yield r"\end{picture}"


def ranking(rows):
    n = vector(rows)[0]
    pct = {
        (d, k): 100 * total(rows, detector=d, **{k: "C"}) / n
        for d in LABELS
        for k in ("b", "j")
    }
    ranks = {k: sorted(LABELS, key=lambda d: -pct[d, k]) for k in ("b", "j")}
    yield r"\begin{picture}(395,151)\sffamily\small"
    yield r"\put(0,135){\makebox(120,10)[r]{Containment}}"
    yield r"\put(275,135){\makebox(120,10)[l]{IoU}}"
    for d, label in LABELS.items():
        a, b = (115 - 25 * ranks[k].index(d) for k in ("b", "j"))
        color = {"yunet": "ink", "haar": "rust"}.get(d, "black!75")
        yield r"{\color{" + color + "}"
        yield rf"\put(0,{a - 5}){{\makebox(68,10)[r]{{{label}}}}}"
        yield rf"\put(70,{a - 5}){{\makebox(50,10)[r]{{{pct[d, 'b']:.2f}\%}}}}"
        yield rf"\put(275,{b - 5}){{\makebox(50,10)[l]{{{pct[d, 'j']:.2f}\%}}}}"
        yield rf"\put(327,{b - 5}){{\makebox(68,10)[l]{{{label}}}}}"
        yield rf"\put(131,{a}){{\circle*{{4}}}}\put(264,{b}){{\circle*{{4}}}}"
        yield rf"\linethickness{{1pt}}\qbezier(131,{a})(197.5,{(a + b) / 2})(264,{b})"
        yield "}"
    yield r"\end{picture}"


def table(rows):
    for d, label in LABELS.items():
        subset = [r for r in rows if r["detector"] == d]
        lost, net = transitions(subset)
        nums = [
            total(subset, b="A"),
            total(subset, b="C"),
            total(subset, b="W"),
            lost,
            net,
            total(subset, j="C"),
            total(subset, j="W"),
        ]
        yield label + " & " + " & ".join(f"${n:,}$" for n in nums) + r"\\"


def pair_rows(rows):
    for a, b, x, y, kind, same, opposite, tied, stable in pair_stability(rows):
        yield (
            f"{LABELS[a]} vs. {LABELS[b]} & ${x:+,}$ & ${y:+,}$ & {opposite} & {tied} & {stable}"
            + r"\\"
        )


def predictions(rows):
    values = list(by_source(rows).values())
    ranges = bootstrap(values)
    gaps = percentages(vector(rows))
    for i, (rule, label) in enumerate(
        [("b", "Containment"), ("j", "IoU"), ("scaled", "IoU after adjustment")]
    ):
        y, h = [total(rows, detector=d, **{rule: "C"}) for d in ("yunet", "haar")]
        lo, hi = ranges[i]
        yield (
            f"{label} & {y:,} & {h:,} & ${gaps[i]:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$"
            + r"\\"
        )


def emit(macro):
    rows = [r for r in read("transfer.csv") if r["b"] != "missing"]
    macro("Predictions", predictions(rows))
    macro("Overview", overview(rows))
    macro("Ranking", ranking(rows))
    macro("TransferRows", table(rows))
    macro("PairRows", pair_rows(rows))
