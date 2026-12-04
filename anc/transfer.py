"""Repeat the fixed comparison on a separate sample. See transfer_protocol.txt."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from validation import MODEL, classify, clip, decoded, largest, samples

HERE = Path(__file__).resolve().parent
VIDEOS = (HERE / "transfer_videos.txt").read_text().splitlines()
DETECTORS = ("yunet", "haar", "mtcnn", "ssd", "buffalo")
FIELDS = ["source", "faces", "both", "detector", "b", "j", "scaled", "n"]
DIV = {
    "yunet": (0.6403751518243791, 0.7540832410415534),
    "haar": (0.7898138998682478, 0.6970044384385564),
}
HASHES = {
    "yunet.onnx": MODEL,
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "deploy.prototxt": "dcd661dc48fc9de0a341db1f666a2164ea63a67265c7f779bc12d6b3f2fa67e9",
    "ssd.caffemodel": "2a56a11a57a4a295956b0660b4a3d76bbdca2206c4961cea8efe7d95c7cb2f2d",
}


def rescale(box, divisors):
    if box is None:
        return None
    x, y, u, v = box
    w, h = (u - x) / divisors[0], (v - y) / divisors[1]
    return clip((x + u - w) / 2, (y + v - h) / 2, (x + u + w) / 2, (y + v + h) / 2)


def widest_area(boxes):
    valid = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    return min(valid, key=lambda b: (-(b[2] - b[0]) * (b[3] - b[1]), b), default=None)


def detectors(folder):
    import cv2
    import onnxruntime as ort
    import torch
    from facenet_pytorch import MTCNN
    from insight_detector.retinaface import RetinaFace

    for name, digest in HASHES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    yunet = cv2.FaceDetectorYN.create(
        str(folder / "yunet.onnx"), "", (640, 360), 0.9, 0.3, 5000
    )
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    mtcnn = MTCNN(keep_all=True, device="cpu").eval()
    ssd = cv2.dnn.readNetFromCaffe(
        str(folder / "deploy.prototxt"), str(folder / "ssd.caffemodel")
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "det_10g.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    buffalo = RetinaFace(session=session)

    def select(image):
        h, w = image.shape[:2]

        def norm(rows):
            return widest_area(
                [clip(x / w, y / h, u / w, v / h) for x, y, u, v in rows]
            )

        yunet.setInputSize((w, h))
        y = yunet.detect(image)[1]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cascade = haar.detectMultiScale(gray, 1.1, 5)
        m = mtcnn.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))[0]
        ssd.setInput(
            cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
        )
        boxes = ssd.forward()[0, 0]
        f = buffalo.detect(image, input_size=(640, 640))[0]
        return {
            "yunet": largest([] if y is None else y[:, :4].tolist(), w, h),
            "haar": largest(cascade, w, h),
            "mtcnn": norm([] if m is None else m.tolist()),
            "ssd": widest_area([clip(*b[3:7]) for b in boxes if b[2] >= 0.5]),
            "buffalo": norm(f[:, :4].tolist()),
        }

    return select


def score(video, annotations, select):
    import cv2

    targets = samples(annotations)
    counts = Counter()
    for (_, refs, target), pair in zip(
        targets, decoded(video, [t for t, _, _ in targets]), strict=True
    ):
        group = "multiple" if len({k for _, k, _ in refs}) > 1 else "single"
        if pair is None:
            for d in DETECTORS:
                counts[group, "-", d, "missing", "missing", "-"] += 1
            continue
        _, frame = pair
        image = cv2.resize(
            frame.to_ndarray(format="bgr24"),
            (640, round(640 * frame.height / frame.width)),
        )
        picks = select(image)
        both = "yes" if all(picks[d] is not None for d in DIV) else "no"
        for d, box in picks.items():
            b, j = classify(box, refs, target)[:2]
            scaled = (
                classify(rescale(box, DIV[d]), refs, target)[1] if d in DIV else "-"
            )
            counts[group, both, d, b, j, scaled] += 1
    return counts


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(FIELDS)
        out.writerows(rows)
    tmp.replace(path)


def combine(folder, dest):
    rows = []
    for name in VIDEOS:
        with (folder / (Path(name).stem + ".csv")).open() as f:
            data = list(csv.reader(f))
        if data[0] != FIELDS or not data[1:]:
            raise ValueError(name)
        rows.extend(data[1:])
    save(dest, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--one", choices=VIDEOS)
    p.add_argument("--combine-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.combine_only:
        if not args.models or not args.annotations:
            p.error("Specify --models and --annotations")
        select = detectors(args.models)
        for name in [args.one] if args.one else VIDEOS:
            source = Path(name).stem
            dest = args.output / (source + ".csv")
            if dest.exists():
                continue
            print("Scoring", source, flush=True)
            video = (
                str(args.local / name)
                if args.local
                else "https://s3.amazonaws.com/ava-dataset/trainval/" + name
            )
            counts = score(
                video, args.annotations / (source + "-activespeaker.csv"), select
            )
            save(dest, ([source, *key, n] for key, n in sorted(counts.items())))
    if not args.one:
        combine(args.output, args.output / "transfer.csv")
