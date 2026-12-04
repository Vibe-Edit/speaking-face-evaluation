# Box Matching Can Reverse Detector Rankings in Speaking-Face Evaluation

**Everett Kohl · Myrograph**

[Read the manuscript](main.pdf) · [Reproduce the results](anc/README.txt) · [Discovery protocol](anc/protocol.txt) · [Follow-up protocol](anc/transfer_protocol.txt)

Which face detector more often points to the annotated speaker? The answer changed when we changed the rule for matching boxes. We tested two pipelines that each choose their largest detected face on 3,499 sampled frames from all 33 AVA-ActiveSpeaker validation videos.

| Fraction of all frames matched to the audible speaker | YuNet | Haar cascade |
|---|---:|---:|
| At least half of the detection lies in the reference | 63.68% | 50.87% |
| Intersection over union reaches 0.50 | 25.21% | 32.95% |
| Intersection over union reaches 0.50 after enlarging the chosen box | 63.42% | 48.36% |

The first two rows score exactly the same detections. The ordering reverses in 23 videos. At IoU 0.30, YuNet leads again. The ranking also depends on how many links the evaluator keeps. When each detector contributes its highest IoU matches, YuNet leads at every equal count from 70 to 2,245. The ranking comparison is exploratory. It measures agreement with the reference tracks under each rule. Neither pipeline uses audio in this experiment.

We predicted the same reversal before testing 3,997 frames from 40 separate AVA videos. It recurred, although Haar’s 1.15-point IoU lead was sensitive to video resampling. A size adjustment fixed from the first sample restored a YuNet lead in all 40 videos. Across five detectors, changing the matcher reversed five of ten pairs. SCRFD led under containment and SSD led under IoU.

A second dataset, [EasyCom](https://arxiv.org/abs/2107.04174), links face and head boxes by participant ID. At 0.50, containment recovers 11,554 same-person links that IoU rejects when the face is the query. In the reverse direction the difference is 176. This checks correspondence separately from speaker selection.

The pooled ranking reversal did **not** recur on 326 eligible EasyCom instants. YuNet stayed ahead with both largest-face and audiovisual selection. When Light-ASD chose among provided face boxes, participant IDs confirmed 268 correct choices. Matching those choices to head boxes by IoU rejected 47 of them.

A separate word-level study illustrates why agreement among matched answers can be misleading. Switching rules leaves 681 previously correct links unmatched, yet agreement remains above 99% on the links that can still be scored.

## Reproduce the analysis

Run these commands from the repository root with Python 3.11 or newer. The supplied measurements are sufficient for these checks.

```sh
cd anc
python3 test_public.py
python3 test_transfer.py
python3 transfer_report.py
python3 analyze.py
python3 frames.py
python3 contrasts.py
python3 correspondence.py
python3 audiovisual.py
```

The [supplement](anc/README.txt) also explains how to rerun the discovery experiment on public videos. The [five-detector instructions](anc/transfer_readme.txt) cover the separate follow-up. The aggregate bounds let you verify the equal-count result offline. Reconstructing individual predictions requires rerunning detection. The retrospective word study can be checked from aggregate counts onward. Individual frame and word records stay private.

## Build the paper

Run `tectonic main.tex` from the repository root. To regenerate the data-dependent figures and tables first, run `python3 anc/exhibits.py > exhibits.tex`.

## Attribution

The study uses [AVA-ActiveSpeaker](https://arxiv.org/abs/1901.01342) annotations from Google, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The supplement contains aggregate measurements. It excludes source footage, transcripts and model weights. Obtain model weights separately under their upstream terms. InsightFace restricts its supplied weights to noncommercial research. The manuscript describes the use of AI assistance. Automated manuscript reviews are separate from scholarly peer review.

EasyCom annotations are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We include session counts and instructions for repeating the analysis.
