"""Independent AVA frame experiment. See protocol.txt and README.txt."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from geometry import can_reach_half, overlap

MODEL = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FIELDS = [
    "source",
    "detector",
    "faces",
    "contain",
    "iou",
    "expanded",
    "feasible",
    "frames",
]


def samples(path):
    frames = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            frames[float(row[1])].append(
                (list(map(float, row[2:6])), row[7], row[6] == "SPEAKING_AUDIBLE")
            )
    chosen = {}
    for t, refs in sorted(frames.items()):
        audible = {k for _, k, speaking in refs if speaking}
        if len(audible) == 1:
            chosen.setdefault(int(t // 5), (t, refs, next(iter(audible))))
    return list(chosen.values())


def decoded(video, times):
    import av

    with av.open(video, timeout=(30, 45)) as container:
        stream = container.streams.video[0]
        origin = (container.start_time or 0) / av.time_base
        container.seek(int((times[0] + origin) * av.time_base))
        previous = None
        index = 0
        for frame in container.decode(stream):
            current = (float(frame.pts * frame.time_base) - origin, frame)
            while index < len(times) and times[index] <= current[0]:
                t = times[index]
                best = min(
                    [current] if previous is None else [previous, current],
                    key=lambda pair: (round(abs(pair[0] - t), 9), pair[0]),
                )
                yield best if abs(best[0] - t) <= 0.080000001 else None
                index += 1
                if index == len(times):
                    return
            previous = current
        for t in times[index:]:
            yield (
                previous if previous and abs(previous[0] - t) <= 0.080000001 else None
            )


def clip(x, y, u, v):
    return [min(1.0, max(0.0, float(z))) for z in (x, y, u, v)]


def largest(rows, width, height):
    boxes = [
        clip(x / width, y / height, (x + w) / width, (y + h) / height)
        for x, y, w, h in rows
    ]
    return min(boxes, key=lambda b: (-(b[2] - b[0]) * (b[3] - b[1]), b), default=None)


def evidence(box, refs, target):
    if box is None:
        return ["-"] * 8

    def best(d, iou):
        return max((overlap(d, r, iou), k) for r, k, _ in refs)

    x, y, u, v = box
    dx, dy = 0.2 * (u - x), 0.2 * (v - y)
    expanded = clip(x - dx, y - dy, u + dx, v + dy)
    feasible = any(can_reach_half(box, r) for r, k, _ in refs if k == target)
    winners = [best(box, False), best(box, True), best(expanded, True)]
    values = [
        item
        for value, key in winners
        for item in (str(value), "C" if key == target else "W")
    ]
    return [
        *values,
        "yes" if feasible else "no",
        str(int(winners[0][1] == winners[1][1])),
    ]


def classify(box, refs, target):
    values = evidence(box, refs, target)
    if values[0] == "-":
        return ("A", "A", "A", "-")
    return (
        *(values[i + 1] if float(values[i]) >= 0.5 else "U" for i in (0, 2, 4)),
        values[6],
    )


def run(video, annotations, model, pairs=None):
    import cv2

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        raise ValueError("YuNet checkpoint checksum mismatch")
    net = cv2.FaceDetectorYN.create(str(model), "", (640, 360), 0.9, 0.3, 5000)
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    targets = samples(annotations)
    outcomes = Counter()
    for (t, refs, target), decoded_pair in zip(
        targets, decoded(video, [t for t, _, _ in targets]), strict=True
    ):
        group = "single" if len({k for _, k, _ in refs}) == 1 else "multiple"
        if decoded_pair is None:
            for detector in ("yunet", "haar"):
                outcomes[detector, group, "missing", "-", "-", "-"] += 1
            continue
        pts, frame = decoded_pair
        w, h = 640, round(640 * frame.height / frame.width)
        image = cv2.resize(
            frame.to_ndarray(format="bgr24"), (w, h), interpolation=cv2.INTER_LINEAR
        )
        net.setInputSize((w, h))
        faces = net.detect(image)[1]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        pair = [group, int(t // 5), round(1000 * (pts - t), 6)]
        for detector, boxes in (
            ("yunet", [] if faces is None else faces[:, :4].tolist()),
            ("haar", haar.detectMultiScale(gray, 1.1, 5)),
        ):
            box = largest(boxes, w, h)
            outcomes[detector, group, *classify(box, refs, target)] += 1
            if pairs is not None:
                pair.extend(evidence(box, refs, target))
                ref = next(r for r, k, speaking in refs if k == target and speaking)
                pair.extend(
                    ["-", "-"]
                    if box is None
                    else [(box[i + 2] - box[i]) / (ref[i + 2] - ref[i]) for i in (0, 1)]
                )
                candidates = [largest([b], w, h) for b in boxes]
                center = min(
                    candidates,
                    key=lambda b: ((b[0] + b[2] - 1) ** 2 + (b[1] + b[3] - 1) ** 2, b),
                    default=None,
                )
                pair.extend(classify(center, refs, target)[:2])
        if pairs is not None:
            pairs.append(pair)
    return outcomes


def write_pairs(path, source, pairs):
    fields = [
        "b",
        "b_label",
        "j",
        "j_label",
        "expanded",
        "expanded_label",
        "feasible",
        "same",
        "width_ratio",
        "height_ratio",
        "central_b",
        "central_j",
    ]
    with path.open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "source",
                "faces",
                "bin",
                "offset_ms",
                *(d + "_" + f for d in ("yunet", "haar") for f in fields),
            ]
        )
        for row in sorted(pairs):
            out.writerow([source, *row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="CVDF video path or URL")
    parser.add_argument("annotations", type=Path, help="Source annotation CSV")
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--pairs", type=Path, help="Optional paired overlaps for decoded frames"
    )
    args = parser.parse_args()
    import sys

    out = csv.writer(sys.stdout, lineterminator="\n")
    pairs = [] if args.pairs else None
    results = run(args.video, args.annotations, args.model, pairs)
    if args.pairs:
        write_pairs(args.pairs, Path(args.video).stem, pairs)
    out.writerow(FIELDS)
    for key, n in sorted(results.items()):
        out.writerow([Path(args.video).stem, *key, n])
