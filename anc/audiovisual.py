"""EasyCom follow-up. The aggregate report requires only the standard library."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from geometry import overlap
from validation import MODEL, largest

WEIGHTS = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
FIELDS = [
    "session",
    "proposals",
    "selector",
    "identity",
    "face_b",
    "face_j",
    "head_b",
    "head_j",
    "n",
]


def references(path, origin, left):
    frames = {}
    for row in json.loads(path.read_text()):
        i = int(row["Frame_Number"]) - origin
        if i % 20 != 10:
            continue
        items = row["Participants"]
        if isinstance(items, dict):
            items = [items] if items else []
        valid = []
        for p in items:
            b = (
                max(0, p["x1"] - left),
                max(0, p["y1"]),
                min(1920, p["x2"] - left),
                min(1080, p["y2"]),
            )
            if b[0] < b[2] and b[1] < b[3]:
                valid.append((int(p["Participant_ID"]), b))
        counts = Counter(k for k, _ in valid)
        frames[i] = {k: b for k, b in valid if counts[k] == 1}
    return frames


def eligible(i, face, head, speech):
    active = {
        int(r["Participant_ID"])
        for r in speech
        if r["Start_Frame"] <= i + 1 <= r["End_Frame"]
    }
    common = face.keys() & head.keys()
    if len(active) != 1 or len(common) < 2 or not active <= common:
        return None
    return next(iter(active)), [
        {k: boxes[k] for k in sorted(common)} for boxes in (face, head)
    ]


def result(box, refs, target, iou):
    if box is None:
        return "A"
    value, k = max((overlap(box, b, iou), k) for k, b in refs.items())
    return "U" if value < 0.5 else "C" if k == target else "W"


def load_model(root):
    import torch

    sys.path.insert(0, str(root.resolve()))
    from model.Model import ASD_Model

    path = root / "weight/pretrain_AVA_CVPR.model"
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Light-ASD weights")
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = ASD_Model()
    fc = torch.nn.Linear(128, 2)
    for layer, prefix in [(net, "model."), (fc, "lossAV.FC.")]:
        layer.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        layer.eval()
    return net, fc


def logits(model, frames, audio, boxes):
    import cv2
    import numpy as np
    import python_speech_features as psf
    import torch

    net, fc = model
    gray = [
        cv2.cvtColor(frames[int((j + 0.5) * 20 / 25)], cv2.COLOR_BGR2GRAY)
        for j in range(25)
    ]
    crops = []
    for b in boxes:
        x, y, u, v = map(round, b)
        crops.append([cv2.resize(im[y:v, x:u], (112, 112)) for im in gray])
    with torch.inference_mode():
        v = net.forward_visual_frontend(
            torch.tensor(np.asarray(crops), dtype=torch.float32)
        )
        for segment in audio:
            features = psf.mfcc(segment, 16000, numcep=13, winlen=0.025, winstep=0.010)
            features = np.pad(features, ((0, 100 - len(features)), (0, 0)), mode="edge")
            a = net.forward_audio_frontend(
                torch.tensor(features[None], dtype=torch.float32)
            )
            scores = fc(
                net.forward_audio_visual_backend(a.expand(len(boxes), -1, -1), v)
            ).reshape(len(boxes), 25, 2)
            yield dict(zip(boxes, scores[:, 12, 1].tolist(), strict=True))


def detect(image, net, haar):
    import cv2

    im = cv2.resize(image, (640, 360))
    y = net.detect(im)[1]
    h = haar.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 1.1, 5)
    for name, rows in (("yunet", [] if y is None else y[:, :4].tolist()), ("haar", h)):
        boxes = [largest([row], 640, 360) for row in rows]

        def pixels(b):
            return tuple(t * size for t, size in zip(b, (1920, 1080, 1920, 1080)))

        yield (
            name,
            [pixels(b) for b in boxes],
            pixels(largest(rows, 640, 360)) if boxes else None,
        )


def run(args):
    import cv2
    import numpy as np
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if hashlib.sha256(args.yunet.read_bytes()).hexdigest() != MODEL:
        raise ValueError("YuNet weights")
    net = cv2.FaceDetectorYN.create(str(args.yunet), "", (640, 360), 0.9, 0.3, 5000)
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    model = load_model(args.light)
    counts = Counter()
    changes = Counter()
    joint = Counter()
    for session in args.sessions:
        folder = Path("Session_" + str(session))
        files = sorted((args.main / "Face_Bounding_Boxes" / folder).glob("*.json"))
        rel = folder / files[len(files) // 2].name
        video = (args.media or args.main) / "Video_Compressed" / rel.with_suffix(".mp4")
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened() or cap.get(5) != 20 or cap.get(4) != 1080:
            raise ValueError(video)
        left = int(cap.get(3)) - 1920
        face = references(args.main / "Face_Bounding_Boxes" / rel, 1, left)
        head = references(args.main / "Head_Bounding_Boxes" / rel, 0, left)
        speech = json.loads(
            (args.main / "Speech_Transcriptions" / rel).read_text(encoding="latin1")
        )
        audio = np.frombuffer(
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "s16le",
                    "-",
                ]
            ),
            dtype="<i2",
        )
        seconds = int(cap.get(7)) // 20
        if len(audio) < seconds * 16000:
            raise ValueError("short audio")
        for sec in range(seconds):
            i = 20 * sec + 10
            sample = eligible(i, face.get(i, {}), head.get(i, {}), speech)
            frames = []
            for _ in range(20):
                if not cap.grab():
                    raise ValueError("short video")
                if sample:
                    frames.append(cap.retrieve()[1][:, left:])
            if not sample:
                continue
            target, refs = sample
            detected = list(detect(frames[10], net, haar))
            boxes = sorted(set(refs[0].values()).union(*(bs for _, bs, _ in detected)))
            segments = [
                audio[t * 16000 : (t + 1) * 16000] for t in (sec, (sec + 30) % seconds)
            ]
            picks = [(name, "largest", big, "-") for name, _, big in detected]
            paired = {}
            for selector, scores in zip(
                ("audio_visual", "shifted"),
                logits(model, frames, segments, boxes),
                strict=True,
            ):
                key = max(refs[0], key=lambda k, scores=scores: (scores[refs[0][k]], k))
                paired["provided", selector] = (key, "C" if key == target else "W")
                picks.append(
                    ("provided", selector, refs[0][key], "C" if key == target else "W")
                )
                for name, bs, _ in detected:
                    best = min(
                        bs, key=lambda b, scores=scores: (-scores[b], b), default=None
                    )
                    picks.append((name, selector, best, "-"))
                    paired[name, selector] = (best, result(best, refs[0], target, True))
            for name in ("provided", "yunet", "haar"):
                before, x = paired[name, "audio_visual"]
                after, y = paired[name, "shifted"]
                changes[name, int(before != after), x, y] += 1
            for name, selector, box, identity in picks:
                states = tuple(
                    result(box, r, target, j) for r in refs for j in (False, True)
                )
                counts[session, name, selector, identity, *states] += 1
                if name != "provided" and all(
                    big is not None for _, _, big in detected
                ):
                    joint[name, selector, *states] += 1
        cap.release()
        print("Processed", rel, seconds, file=sys.stderr, flush=True)
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.changes:
        with args.changes.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["proposals", "changed", "aligned", "shifted", "n"])
            for key, n in sorted(changes.items()):
                writer.writerow([*key, n])
        with args.changes.with_suffix(".joint.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["proposals", "selector", *FIELDS[4:]])
            for key, n in sorted(joint.items()):
                writer.writerow([*key, n])
    out.writerow(FIELDS)
    for key, n in sorted(counts.items()):
        out.writerow([*key, n])


def report(rows):
    for name, sel in sorted({(r["proposals"], r["selector"]) for r in rows}):
        data = [r for r in rows if (r["proposals"], r["selector"]) == (name, sel)]
        print(name, sel, sum(int(r["n"]) for r in data))
        for field in FIELDS[3:-1]:
            c = Counter()
            for r in data:
                c[r[field]] += int(r["n"])
            print(field, dict(c))
        if name == "provided":
            for field in ("head_b", "head_j"):
                print(
                    "directly correct to unmatched",
                    field,
                    sum(
                        int(r["n"])
                        for r in data
                        if r["identity"] == "C" and r[field] == "U"
                    ),
                )

    for sel in ("largest", "audio_visual", "shifted"):
        for ref in ("face", "head"):
            signs = Counter()
            for session in sorted({r["session"] for r in rows}):
                subset = [
                    r for r in rows if r["session"] == session and r["selector"] == sel
                ]
                gaps = [
                    sum(
                        int(r["n"])
                        * {"yunet": 1, "haar": -1, "provided": 0}[r["proposals"]]
                        for r in subset
                        if r[ref + "_" + rule] == "C"
                    )
                    for rule in ("b", "j")
                ]
                signs[tuple((x > 0) - (x < 0) for x in gaps)] += 1
            print(
                sel,
                ref,
                "session counts by sign of YuNet minus Haar (containment, IoU)",
                dict(signs),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("main", "media", "light", "yunet"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--changes", type=Path, help="Write pooled paired audio transitions")
    p.add_argument("--sessions", type=int, nargs="+", default=list(range(1, 13)))
    args = p.parse_args()
    if args.main:
        if not args.light or not args.yunet:
            p.error("Supply --light and --yunet")
        run(args)
    else:
        with Path(__file__).with_suffix(".csv").open() as f:
            report(list(csv.DictReader(f)))
