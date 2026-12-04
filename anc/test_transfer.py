"""Run offline with python3 test_transfer.py."""

import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path

from transfer import DETECTORS, DIV, HERE, VIDEOS, rescale, widest_area
from transfer_report import by_source, comparisons, pooled, total, transitions, vector


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE / "transfer.csv").open() as stream:
            cls.all = list(csv.DictReader(stream))
        cls.rows = [r for r in cls.all if r["b"] != "missing"]

    def test_fixed_sample(self):
        expected = {
            "transfer_protocol.txt": "41551aea2d23671145b0698f482c6fc5a91146c63a870f3d2ccd7f067d7df58d",
            "transfer_videos.txt": "28205ca2ab2612ec7c3129e165a83d780d068aa30294817ba34608638c1fcf54",
        }
        for name, digest in expected.items():
            self.assertEqual(
                hashlib.sha256((HERE / name).read_bytes()).hexdigest(), digest
            )
        sources = {Path(f).stem for f in VIDEOS}
        self.assertEqual(len(sources), 40)
        self.assertEqual({r["source"] for r in self.all}, sources)
        with (HERE / "counts.csv").open() as stream:
            other = {r["source"] for r in csv.DictReader(stream)}
        other.update(
            Path(f).stem for f in (HERE / "videos.txt").read_text().splitlines()
        )
        self.assertTrue(sources.isdisjoint(other))

    def test_paired_denominators(self):
        counts = Counter()
        for r in self.all:
            self.assertIn(r["detector"], DETECTORS)
            self.assertGreater(int(r["n"]), 0)
            counts[
                r["source"], r["faces"], r["both"], r["b"] == "missing", r["detector"]
            ] += int(r["n"])
            if r["b"] in ("A", "U", "missing"):
                self.assertEqual(r["b"], r["j"])
            if r["detector"] in DIV and r["both"] == "yes":
                self.assertNotEqual(r["b"], "A")
        for *group, _ in counts:
            self.assertEqual(len({counts[(*group, d)] for d in DETECTORS}), 1)
        self.assertEqual(vector(self.rows), pooled(by_source(self.rows).values()))

    def test_accounting(self):
        self.assertEqual(len(list(comparisons(self.rows))), 10)
        for d in DETECTORS:
            rows = [r for r in self.rows if r["detector"] == d]
            lost, net = transitions(rows)
            self.assertEqual(total(rows, j="C") - total(rows, b="C"), net - lost)
            if d in DIV:
                self.assertEqual(total(rows, b="A"), total(rows, scaled="A"))

    def test_pair_stability(self):
        from transfer_report import pair_stability

        by_video = {}
        for row in self.rows:
            by_video.setdefault(row["source"], []).append(row)
        for a, b, x, y, kind, same, opposite, tied, stable in pair_stability(self.rows):
            self.assertEqual(same + opposite + tied, len(by_video))
            if (a, b) == ("yunet", "haar"):
                leave = [
                    vector([r for r in self.rows if r["source"] != v]) for v in by_video
                ]
                self.assertEqual(
                    stable, sum(u * x > 0 and v * y > 0 for _, u, v, _ in leave)
                )

    def test_rank_ties(self):
        from transfer_report import ranking_draw

        self.assertEqual(DETECTORS, ("yunet", "haar", "mtcnn", "ssd", "buffalo"))
        self.assertEqual(
            ranking_draw([(5, 1), (2, 2), (0, 0), (6, 8), (9, 7)]), (4, True, True, 2)
        )
        self.assertEqual(
            ranking_draw([(5, 2), (2, 2), (0, 0), (9, 8), (9, 7)]), (3, False, False, 0)
        )

    def test_geometry(self):
        self.assertIsNone(rescale(None, (0.5, 0.5)))
        self.assertEqual(rescale([0, 0, 0.5, 0.5], (0.5, 1)), [0, 0, 0.75, 0.5])
        self.assertEqual(rescale([0.25, 0.25, 0.75, 0.75], (0.5, 0.5)), [0, 0, 1, 1])
        self.assertIsNone(widest_area([[0, 0, 0, 0.5]]))
        self.assertEqual(widest_area([[0.5, 0, 1, 1], [0, 0, 0.5, 1]]), [0, 0, 0.5, 1])


if __name__ == "__main__":
    unittest.main()
