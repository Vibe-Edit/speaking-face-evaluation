"""Write the manuscript's data-dependent exhibits to standard output."""

import csv
import math
from pathlib import Path

from contrasts import by_video
from frames import count, outcomes
from transfer_exhibits import emit

HERE = Path(__file__).resolve().parent
with (HERE / "frames.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["contain"] != "missing"]
names = (("yunet", "YuNet"), ("haar", "Haar"))
rules = (
    ("contain", "Containment"),
    ("iou", "IoU"),
    ("expanded", "IoU after expansion"),
)
data = {d: [r for r in rows if r["detector"] == d] for d, _ in names}


def macro(name, lines):
    print("\\newcommand{\\" + name + "}{%")
    print("\n".join(lines))
    print("}")


def table():
    for d, label in names:
        for rule, title in rules:
            c, w, u, a = outcomes(data[d], rule)
            yield (
                f"{label} & {title} & {c:,} & {w:,} & {u:,} & {a:,} & "
                f"{100 * c / (c + w):.2f} & {100 * c / count(data[d]):.2f}" + r"\\"
            )
        if d == "yunet":
            yield r"\midrule"


def grouped():
    for group, title in (("single", "One"), ("multiple", "Several")):
        for d, label in names:
            sub = [r for r in data[d] if r["faces"] == group]
            results = []
            for rule, _ in rules:
                c, w, _, _ = outcomes(sub, rule)
                results.append(f"{c:,} / {w:,}")
            yield f"{title} & {label} & {count(sub):,} & " + " & ".join(results) + r"\\"
        if group == "single":
            yield r"\midrule"


def scatter():
    points = list(by_video(rows).values())
    lo = 10 * math.floor((min(min(p[:2]) for p in points) - 1) / 10)
    hi = 10 * math.ceil((max(max(p[:2]) for p in points) + 1) / 10)
    scale = 235 / (hi - lo)
    axis = lambda x: 38 + (x - lo) * scale
    yield r"\begin{picture}(300,296)\sffamily\footnotesize"
    yield r"\put(38,282){\makebox(235,10)[l]{Difference under IoU (percentage points)}}"
    yield r"\put(38,0){\makebox(235,10){Difference under containment (percentage points)}}"
    for i in range(lo, hi + 1, 10):
        p = axis(i)
        color = "black!65" if i == 0 else "black!13"
        yield rf"\put({p:.2f},38){{\textcolor{{{color}}}{{\rule{{.45pt}}{{235pt}}}}}}"
        yield rf"\put(38,{p:.2f}){{\textcolor{{{color}}}{{\rule{{235pt}}{{.45pt}}}}}}"
        yield rf"\put({p:.2f},20){{\makebox(0,10){{{i}}}}}"
        yield rf"\put(29,{p - 5:.2f}){{\makebox(0,10)[r]{{{i}}}}}"
    for x, y, _ in points:
        style = r"\color{rust}\circle*{5}" if x * y < 0 else r"\color{ink}\circle{5}"
        yield rf"\put({axis(x):.2f},{axis(y):.2f}){{{style}}}"
    yield r"\end{picture}"


macro("FrameRows", table())
macro("GroupRows", grouped())
emit(macro)
macro("VideoPlot", scatter())


def video_rows():
    for source, vector in by_video(rows).items():
        n = count(data["yunet"], source=source)
        label = source.replace("_", r"\_")
        yield (
            r"\texttt{"
            + label
            + "} & "
            + str(n)
            + " & "
            + " & ".join(f"${v:+.2f}$" for v in vector)
            + r"\\"
        )


macro("VideoRows", video_rows())


with (HERE / "grid.csv").open() as stream:
    grid = list(csv.DictReader(stream))


def sweep():
    for row in grid:
        if int(row["index"]) not in (222, 296, 370, 444, 518):
            continue
        cells = [f"{int(row['index']) / 740:.2f}"]
        for rule in ("b", "j"):
            y, h = [int(row[d + "_" + rule]) for d, _ in names]
            cells.extend(
                [f"{y:,}", f"{h:,}", f"${100 * (y - h) / int(row['n']):+.2f}$"]
            )
        yield " & ".join(cells) + r"\\"


macro("SweepRows", sweep())


def curve():
    yield r"\begin{picture}(415,149)\sffamily\footnotesize"
    yield r"\put(30,138){YuNet minus Haar (percentage points)}"
    for v in (-10, 0, 10, 20):
        y = 66 + 3 * v
        color = "black!60" if v == 0 else "black!15"
        yield rf"\put(22,{y - 4}){{\makebox(0,8)[r]{{{v}}}}}"
        yield rf"\put(30,{y}){{\textcolor{{{color}}}{{\rule{{370pt}}{{.5pt}}}}}}"
    for i in range(11):
        x = 30 + 37 * i
        yield rf"\put({x},14){{\makebox(0,9){{{i / 10:.1f}}}}}"
    yield r"\put(30,0){\makebox(370,10){Overlap threshold}}"
    yield r"\put(215,26){\textcolor{black!30}{\rule{.5pt}{105pt}}}"
    for rule, color in [("b", "ink"), ("j", "rust")]:
        yield r"{\color{" + color + "}"
        for row in grid:
            i = int(row["index"])
            y = 66 + 300 * (int(row["yunet_" + rule]) - int(row["haar_" + rule])) / int(
                row["n"]
            )
            yield rf"\put({30 + i / 2},{y:.2f}){{\circle*{{1.65}}}}"
        yield "}"
    yield r"\put(262,124){\textcolor{ink}{Containment}}"
    yield r"\put(284,43){\textcolor{rust}{IoU}}"
    yield r"\end{picture}"


macro("RankCurve", curve())


def margin_plot():
    with (HERE / "bounds.csv").open() as stream:
        bounds = list(csv.DictReader(stream))
    assert all(r["j_min"] == r["j_max"] for r in bounds)
    yield r"\begin{picture}(414,135)\sffamily\footnotesize"
    yield r"\put(25,126){Correct links for YuNet minus correct links for Haar}"
    for end, left, width, zero, scale, ticks, levels, title in [
        (100, 25, 143, 66, 8, (1, 25, 50, 75, 100), (-3, 0, 3, 6), "First 100 counts"),
        (
            2245,
            208,
            195,
            44,
            1.12,
            (1, 500, 1000, 1500, 2245),
            (0, 20, 40, 60),
            "Full range",
        ),
    ]:
        yield rf"\put({left},115){{\textcolor{{ink}}{{{title}}}}}"
        for v in levels:
            y = zero + scale * v
            shade = "black!60" if not v else "black!15"
            yield rf"\put({left - 6},{y - 4:.2f}){{\makebox(0,8)[r]{{{v}}}}}"
            yield rf"\put({left},{y:.2f}){{\textcolor{{{shade}}}{{\rule{{{width}pt}}{{.5pt}}}}}}"
        for k in ticks:
            x = left + width * (k - 1) / (end - 1)
            yield rf"\put({x:.2f},17){{\makebox(0,9){{{k:,}}}}}"
        size = 2.3 if end == 100 else 1.1
        yield r"{\color{ink}"
        for row in bounds[:end]:
            x = left + width * (int(row["k"]) - 1) / (end - 1)
            y = zero + scale * int(row["j_min"])
            yield rf"\put({x:.2f},{y:.2f}){{\circle*{{{size}}}}}"
        yield "}"
    yield r"\put(25,0){\makebox(378,10){Matches retained per pipeline, ranked by IoU}}"
    yield r"\end{picture}"


macro("MarginPlot", margin_plot())
