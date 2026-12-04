"""Summarize validation counts or rerun the public frame experiment."""

import argparse
import csv
import statistics
from pathlib import Path

from validation import FIELDS, run, write_pairs

HERE = Path(__file__).resolve().parent
BASE = "https://s3.amazonaws.com/ava-dataset/trainval/"
VIDEOS = (HERE / "videos.txt").read_text().splitlines()


def regenerate(annotations, model, output, local):
    output.mkdir(parents=True, exist_ok=True)
    for name in VIDEOS:
        source = Path(name).stem
        target = output / (source + ".csv")
        if target.exists():
            continue
        print("Scoring", source, flush=True)
        pairs = []
        result = run(
            str(local / name) if local else BASE + name,
            annotations / (source + "-activespeaker.csv"),
            model,
            pairs,
        )
        write_pairs(output / (source + ".pairs.csv"), source, pairs)
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            for key, n in sorted(result.items()):
                writer.writerow([source, *key, n])
        tmp.replace(target)


def combine(folder, destination):
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for video in VIDEOS:
            with (folder / (Path(video).stem + ".csv")).open() as source:
                writer.writerows(csv.DictReader(source))


def count(rows, **filters):
    return sum(
        int(r["frames"]) for r in rows if all(r[k] == v for k, v in filters.items())
    )


def outcomes(rows, field):
    return tuple(count(rows, **{field: k}) for k in "CWUA")


def gap(rows):
    return 100 * (count(rows, contain="C") - count(rows, iou="C")) / count(rows)


def report(rows):
    sources = sorted({r["source"] for r in rows})
    for detector in ("yunet", "haar"):
        data = [r for r in rows if r["detector"] == detector]
        print(
            detector, "sampled", count(data), "missing", count(data, contain="missing")
        )
        data = [r for r in data if r["contain"] != "missing"]
        for group in ("all", "single", "multiple"):
            subset = [r for r in data if group == "all" or r["faces"] == group]
            print(group, count(subset))
            for field in ("contain", "iou", "expanded"):
                c, w, u, a = outcomes(subset, field)
                rate = 100 * c / (c + w) if c + w else float("nan")
                print(
                    f"  {field:9} C W U A = {c} {w} {u} {a}   C/N {100 * c / count(subset):.2f}   agreement {rate:.2f}"
                )
        for first, second in (("contain", "iou"), ("iou", "expanded")):
            print(first, "to", second, "columns C W U A")
            for state in "CWUA":
                print(state, outcomes([r for r in data if r[first] == state], second))
        lost = [r for r in data if r["contain"] == "C" and r["iou"] == "U"]
        print("translation impossible", count(lost, feasible="no"), "of", count(lost))
        print("expanded outcome among those losses", outcomes(lost, "expanded"))
        gaps, leave = [], []
        for source in sources:
            subset = [r for r in data if r["source"] == source]
            gaps.append(gap(subset))
            leave.append(gap([r for r in data if r["source"] != source]))
            print(
                source,
                count(subset),
                outcomes(subset, "contain"),
                outcomes(subset, "iou"),
                outcomes(subset, "expanded"),
                round(gaps[-1], 3),
            )
        print(
            "positive", sum(x > 0 for x in gaps), "zero", gaps.count(0), "of", len(gaps)
        )
        print(
            "pooled, mean, median, min, max, leave-one-video-out range",
            [
                round(x, 3)
                for x in (
                    gap(data),
                    statistics.mean(gaps),
                    statistics.median(gaps),
                    min(gaps),
                    max(gaps),
                    min(leave),
                    max(leave),
                )
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, metavar="ANNOTATIONS")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--local", type=Path, help="Optional directory of CVDF videos")
    parser.add_argument("--output", type=Path, default=Path("reproduction"))
    args = parser.parse_args()
    path = HERE / "frames.csv"
    if args.rerun:
        if not args.model:
            parser.error("--rerun needs --model")
        regenerate(args.rerun, args.model, args.output, args.local)
        path = args.output / "frames.csv"
        combine(args.output, path)
        with (args.output / "pairs.csv").open("w", newline="") as stream:
            for i, video in enumerate(VIDEOS):
                with (args.output / (Path(video).stem + ".pairs.csv")).open() as source:
                    if i:
                        next(source)
                    stream.writelines(source)
    with path.open() as stream:
        report(list(csv.DictReader(stream)))
