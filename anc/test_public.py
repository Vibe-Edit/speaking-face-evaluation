import csv
import tempfile
import unittest
from pathlib import Path

import audiovisual
import correspondence
from frames import VIDEOS, count
from geometry import overlap
from robustness import intervals, prefixes, steps
from sensitivity import top_k
from validation import classify, samples

HERE = Path(__file__).resolve().parent


class Matching(unittest.TestCase):
    def test_published_bounds(self):
        with (HERE / "bounds.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["k"]) for r in rows], list(range(1, 2246)))
        for rule in ("b", "j"):
            for r in rows:
                self.assertLessEqual(int(r[rule + "_min"]), int(r[rule + "_max"]))
        self.assertEqual(max(int(r["k"]) for r in rows if int(r["j_min"]) <= 0), 69)
        self.assertTrue(
            all(int(r["b_min"]) <= 0 <= int(r["b_max"]) for r in rows[:2223])
        )
        self.assertEqual(int(rows[1045]["j_min"]), 49)

    def test_paired_audio_margins(self):
        from collections import Counter

        with (HERE / "audiovisual.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (HERE / "changes.csv").open() as f:
            changes = list(csv.DictReader(f))
        with (HERE / "changes.joint.csv").open() as f:
            joint = list(csv.DictReader(f))
        ns = []
        for name in ("provided", "yunet", "haar"):
            field = "identity" if name == "provided" else "face_j"
            for condition, selector in (
                ("aligned", "audio_visual"),
                ("shifted", "shifted"),
            ):
                a, b = Counter(), Counter()
                for r in rows:
                    if r["proposals"] == name and r["selector"] == selector:
                        a[r[field]] += int(r["n"])
                for r in changes:
                    if r["proposals"] == name:
                        b[r[condition]] += int(r["n"])
                        if r["changed"] == "0":
                            self.assertEqual(r["aligned"], r["shifted"])
                self.assertEqual(a, b)
            if name != "provided":
                for selector in ("largest", "audio_visual", "shifted"):
                    sub = [
                        r
                        for r in joint
                        if r["proposals"] == name and r["selector"] == selector
                    ]
                    self.assertTrue(all(r["face_j"] != "A" for r in sub))
                    ns.append(sum(int(r["n"]) for r in sub))
        self.assertGreater(min(ns), 0)
        self.assertEqual(len(set(ns)), 1)

    def test_audio_denominators(self):
        with (HERE / "audiovisual.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({int(r["session"]) for r in rows}, set(range(1, 13)))
        for session in range(1, 13):
            counts = {}
            for r in rows:
                if int(r["session"]) != session:
                    continue
                key = (r["proposals"], r["selector"])
                counts[key] = counts.get(key, 0) + int(r["n"])
                if r["proposals"] == "provided":
                    self.assertEqual(r["identity"], r["face_j"])
                for ref in ("face", "head"):
                    if r[ref + "_b"] in ("A", "U"):
                        self.assertEqual(r[ref + "_j"], r[ref + "_b"])
            self.assertEqual(len(counts), 8)
            self.assertEqual(len(set(counts.values())), 1)

    def test_activity_and_correspondence(self):
        boxes = {1: (0, 0, 3, 3), 2: (5, 5, 9, 9)}
        speech = [{"Start_Frame": 11, "End_Frame": 11, "Participant_ID": 2}]
        self.assertIsNone(audiovisual.eligible(9, boxes, boxes, speech))
        self.assertEqual(audiovisual.eligible(10, boxes, boxes, speech)[0], 2)
        self.assertIsNone(audiovisual.eligible(10, boxes, {2: boxes[2]}, speech))
        self.assertEqual(audiovisual.result(boxes[1], boxes, 2, True), "W")
        self.assertEqual(audiovisual.result(None, boxes, 2, True), "A")

    def test_direction_and_distractors(self):
        face, head = (0, 0, 6, 6), (0, 0, 10, 10)
        self.assertEqual(correspondence.match(face, {1: head}, 1, False), ("C", False))
        self.assertEqual(correspondence.match(head, {1: face}, 1, False), ("U", False))
        self.assertEqual(correspondence.match(face, {1: head}, 1, True), ("U", False))
        self.assertEqual(
            correspondence.match(face, {1: head, 2: face}, 1, True), ("W", True)
        )

    def test_frame_origins_and_singleton_objects(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            item = {"Participant_ID": 4, "x1": 1, "y1": 2, "x2": 8, "y2": 9}
            path.write_text(
                json.dumps(
                    [
                        {"Frame_Number": 1, "Participants": item},
                        {"Frame_Number": 21, "Participants": [item, item]},
                    ]
                )
            )
            self.assertEqual(
                correspondence.read(path, 1), {0: {4: (1, 2, 8, 9)}, 20: {}}
            )
            self.assertEqual(correspondence.read(path, 0), {})

    def test_sweep_ties_and_deletions(self):
        def row(src, y, h):
            return {
                "source": src,
                "yunet_j": str(y),
                "haar_j": str(h),
                "yunet_j_label": "C",
                "haar_j_label": "C",
            }

        rows = [row("a", 0.5, 0.2), row("b", 0.5, 0.7)]
        self.assertEqual(
            list(steps(rows, "j")),
            [
                (0, 0.2, 0, 0, 0),
                (0.2, 0.5, 1, 0, 1),
                (0.5, 0.7, -1, -1, 0),
                (0.7, 1.0, 0, 0, 0),
            ],
        )
        self.assertEqual(intervals(rows, "j", True), [(0, 1.0, "tie or unstable")])

    def test_equal_count_bounds(self):
        rows = [
            {"yunet_j": str(m), "yunet_j_label": k}
            for m, k in [(1, "C"), (0.5, "C"), (0.5, "W"), (0, "C")]
        ]
        self.assertEqual(list(prefixes(rows, "yunet", "j")), [(1, 1), (1, 2), (2, 2)])
        for k, (lo, hi) in enumerate(prefixes(rows, "yunet", "j"), 1):
            result = top_k(rows, "yunet", "j", k)
            self.assertEqual((lo, hi), (result[2], result[4]))

    def test_nested_boxes(self):
        d, r = [0.2, 0.2, 0.8, 0.8], [0, 0, 1, 1]
        self.assertEqual(overlap(d, r, False), 1)
        self.assertAlmostEqual(overlap(d, r, True), 0.36)
        refs = {11: [(r, "a", True)]}
        self.assertEqual(classify(d, refs[11], "a"), ("C", "U", "C", "no"))

    def test_bound(self):
        self.assertEqual(
            classify([0, 0, 0.5, 1], [([0, 0, 1, 1], 1, True)], 1)[1::2], ("C", "yes")
        )

    def test_first_eligible_sample_in_each_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            path.write_text(
                "".join(
                    f"s,{t},0,0,1,1,SPEAKING_AUDIBLE,{k}\n"
                    for t, k in [(1, 1), (1, 2), (4, 1), (3, 1), (5, 1)]
                )
            )
            self.assertEqual([t for t, _, _ in samples(path)], [3, 5])

    def test_equal_count_ties(self):
        rows = [
            {"yunet_b": str(x), "yunet_b_label": c}
            for x, c in [(1, "C"), (0.8, "W"), (0.8, "C"), (0.1, "W")]
        ]
        self.assertEqual(top_k(rows, "yunet", "b", 2), (0.8, 2, 1, 1.5, 2))

    def test_public_denominators(self):
        with (HERE / "frames.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["source"] for r in rows}, {Path(v).stem for v in VIDEOS})
        self.assertEqual(len(VIDEOS), 33)
        for video in VIDEOS:
            data = [r for r in rows if r["source"] == Path(video).stem]
            for group in ("single", "multiple"):
                for missing in (True, False):
                    subset = [
                        r
                        for r in data
                        if r["faces"] == group
                        and (r["contain"] == "missing") == missing
                    ]
                    self.assertEqual(
                        count(subset, detector="yunet"), count(subset, detector="haar")
                    )
        for r in rows:
            if r["contain"] == "A":
                self.assertEqual((r["iou"], r["expanded"]), ("A", "A"))
            if r["contain"] == "U":
                self.assertEqual(r["iou"], "U")


if __name__ == "__main__":
    unittest.main()
