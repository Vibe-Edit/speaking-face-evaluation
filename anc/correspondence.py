"""Evaluate correspondence against EasyCom IDs. Run with Main to rebuild CSV."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from geometry import overlap


def read(path, origin):
    frames = {}
    for row in json.loads(path.read_text()):
        index = int(row["Frame_Number"]) - origin
        if index < 0 or index % 20:
            continue
        items = row["Participants"]
        if isinstance(items, dict):
            items = [items] if items else []
        grouped = defaultdict(list)
        for p in items:
            b = tuple(p[k] for k in ("x1", "y1", "x2", "y2"))
            if b[2] > b[0] and b[3] > b[1]:
                grouped[int(p["Participant_ID"])].append(b)
        if index in frames:
            raise ValueError((path, index))
        frames[index] = {k: v[0] for k, v in grouped.items() if len(v) == 1}
    return frames


def match(box, refs, key, iou):
    scores = [(overlap(box, b, iou), k) for k, b in refs.items()]
    value, winner = max(scores)
    false = any(s >= 0.5 for s, k in scores if k != key)
    return ("U" if value < 0.5 else "C" if winner == key else "W"), false


def evaluate(root):
    faces = root / "Face_Bounding_Boxes"
    heads = root / "Head_Bounding_Boxes"
    paths = sorted(p.relative_to(faces) for p in faces.glob("Session_*/*.json"))
    if not paths or set(paths) != {
        p.relative_to(heads) for p in heads.glob("Session_*/*.json")
    }:
        raise ValueError("Expected paired annotation files")
    counts = defaultdict(Counter)
    for p in paths:
        a, b = read(faces / p, 1), read(heads / p, 0)
        for i in a.keys() & b.keys():
            for direction, q, r in [
                ("face_to_head", a[i], b[i]),
                ("head_to_face", b[i], a[i]),
            ]:
                for k in q.keys() & r.keys():
                    (x, fx), (y, fy) = [match(q[k], r, k, j) for j in (False, True)]
                    counts[
                        p.parent.name,
                        direction,
                        x,
                        y,
                        int(len(r) > 1),
                        int(fx),
                        int(fy),
                    ]["n"] += 1
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ["session", "direction", "b", "j", "distractor", "false_b", "false_j", "n"]
    )
    for key, c in sorted(counts.items()):
        out.writerow([*key, c["n"]])
    print(len(paths), "clips", file=sys.stderr)


def report(rows):
    for direction in sorted({r["direction"] for r in rows}):
        sub = [r for r in rows if r["direction"] == direction]

        def total(sub=sub, **kw):
            return sum(
                int(r["n"]) for r in sub if all(r[k] == v for k, v in kw.items())
            )

        print(direction, total(), "with distractors", total(distractor="1"))
        for rule in ("b", "j"):
            print(
                rule,
                [total(**{rule: v}) for v in "CWU"],
                "false accepts",
                total(**{"false_" + rule: "1"}),
            )
        print("C to U", total(b="C", j="U"))
        for s in sorted({r["session"] for r in sub}):
            n = total(session=s)
            print(
                s,
                n,
                round(100 * (total(session=s, b="C") - total(session=s, j="C")) / n, 3),
            )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        evaluate(Path(sys.argv[1]))
    else:
        with Path(__file__).with_suffix(".csv").open() as f:
            report(list(csv.DictReader(f)))
