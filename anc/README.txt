Box Matching Can Reverse Detector Rankings in Speaking-Face Evaluation
Everett Kohl, Myrograph

The experiments have different units and inputs. Keep them separate.
Run these commands from the directory containing this file.

1. Check the aggregate results and rebuild the exhibits

Python 3.11 or later, standard library only. These commands need no network.

  python3 test_public.py
  python3 test_transfer.py
  python3 transfer_report.py
  python3 analyze.py
  python3 frames.py
  python3 contrasts.py
  python3 correspondence.py
  python3 audiovisual.py
  python3 exhibits.py > rebuilt.tex

Compare rebuilt.tex with exhibits.tex in the manuscript source. The manuscript compiles from
main.tex and exhibits.tex using a standard LaTeX installation or Tectonic.
The tests exercise ties, sampling, geometry and denominator consistency.
analyze.py prints the word tables and diagnostics. frames.py prints frame
counts, transitions and video summaries. contrasts.py recomputes differences
and paired video resampling. exhibits.py draws all figures and builds the
validation tables. All percentages are computed before rounding.

For the separate 40-video study, see transfer_readme.txt. It covers the
fixed predictions, all five detectors, the scale adjustment and the
additional aggregate files. The instructions below cover discovery.

2. Repeat discovery frame detection on public data

The original run used macOS arm64, Python 3.14.6, av 18.0.0, numpy 2.4.6
and opencv-python 4.13.0.92, with OpenCV CPU inference and one OpenCV thread.
Small differences across decoders, hardware or package versions can affect
boxes near thresholds. Expect substantial network transfer and CPU time.
Use an empty output directory for a new run. Reusing one resumes by skipping
completed per-video CSV files. Change directories when changing inputs.

Obtain the AVA-ActiveSpeaker v1.0 validation archive and YuNet weights.
The CVDF mirror and the upstream model repository describe their terms.
https://github.com/cvdfoundation/ava-dataset
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

  python3 -m pip install av==18.0.0 numpy==2.4.6 opencv-python==4.13.0.92
  curl -fLO https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2
  tar -xjf ava_activespeaker_val_v1.0.tar.bz2
  curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o yunet.onnx
  python3 frames.py --rerun ava_activespeaker_test_v1.0 --model yunet.onnx --output reproduction
  diff -u frames.csv reproduction/frames.csv
  python3 sensitivity.py reproduction/pairs.csv
  python3 robustness.py reproduction/pairs.csv
  python3 robustness.py reproduction/pairs.csv --grid > rebuilt-grid.csv
  diff -u grid.csv rebuilt-grid.csv
  python3 robustness.py reproduction/pairs.csv --bounds > rebuilt-bounds.csv
  diff -u bounds.csv rebuilt-bounds.csv

The validation tarball calls its extracted directory ava_activespeaker_test_v1.0.
Pass the directory containing the 33 SOURCE-activespeaker.csv files if your
extractor uses a different layout. videos.txt records filenames from the CVDF
AVA speech list. The command streams the relevant section of each original
video over HTTPS. Alternatively supply --local DIRECTORY with those files.
For one video, run validation.py VIDEO_OR_URL ANNOTATION_CSV yunet.onnx.

SHA-256
Validation annotation archive
ced431ed2006deacd3968954d309c5b780179866b0f63d5d17d4df8a8ec81622
YuNet weights
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
OpenCV haarcascade_frontalface_default.xml
0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0

protocol.txt records the internal design before frame outcomes were computed.
Its SHA-256 was 42ffe634039eb4ccc16de2a019de493c6b535aa85efac3dab47cd6c883098c78.
There was no public preregistration. Detector rankings, leave-one-out checks
and resampling are exploratory. For each contrast, contrasts.py starts a fresh
Python Random(20261204), samples sorted video positions uniformly with replacement
and uses the inclusive linear 2.5th and 97.5th percentiles of 20,000 means.
The same index draws are used across conditions. Videos are the resampling
units. These ranges describe sensitivity to the empirical video mix.

frames.csv contains joint counts within each source, detector and annotated
face-count stratum. The frames column gives multiplicity. C and W denote
matches to the target and another entity, U means unmatched and A means
abstention. A missing decode is recorded separately and excluded. The columns
contain, iou and expanded use threshold 0.50. Expansion preserves the selected
box center before clipping and multiplies both side lengths by 1.4. feasible
tests translation against the target before expansion. A dash means inapplicable.
Pairing is preserved across matchers within a detector. Detector differences
are computed by video on the same sampled instants. The rerun produces a local pairs.csv with within-frame pairing.
The distribution includes only aggregate measurements. grid.csv gives
correct counts at thresholds index/740. diagnostics.txt records the
sensitivity.py and robustness.py summaries from the original paired run.
bounds.csv gives the minimum and maximum YuNet minus Haar correct-count
margin over all orders of boundary ties at each common retained count k.
Columns b and j use containment and IoU. Check the strict lead by finding
the last nonpositive j_min. test_public.py checks this directly. Rebuilding
the summaries from individual predictions requires rerunning detection.

pairs.csv has one row per decoded sample, identified by source and bin.
For each detector, b, j and expanded give the largest overlap across all
references under each rule. The corresponding label is C when the maximizing
entity is the target and W otherwise, before thresholding. A zero maximum
has no meaningful winner. A dash means no detection. The same field records
whether the unexpanded maximizers agree, using the stated tie rule. The bin is floor(annotation seconds / 5). Run samples() in validation.py
on the source annotation file to recover the selected instant in that bin.
offset_ms is decoded time minus annotation time, rounded to six decimals.
Width and height ratios divide the selected box dimension by that of the
first audible target box in annotation order. The central columns score
the candidate whose center is closest to the image center in normalized
Euclidean coordinates, breaking computed ties by ascending box coordinates.
The largest selector uses floating-point clipped normalized areas, with
the same coordinate tie rule. Equal pixel areas can round differently.
Overlap ties favor the lexicographically largest reference ID per frame.
The later word vote favors the lexicographically smallest tied ID.

robustness.py sweeps all distinct positive correct overlap scores. Each
interval excludes its lower endpoint and includes its upper endpoint. The
equal-count sweep takes the highest positive scores separately for each
pipeline and compares worst and best possible counts over boundary ties. The
deletion check uses the extrema of the pooled count margin after removing
each video. It also reports decode offsets, dimension ratios, central
selection outcomes and recovery after expansion. sensitivity.py uses this file
for exploratory threshold, shared-sample and equal-count diagnostics. At the
equal-count boundary it assigns tied scores equal probability and reports the
full range of possible correct counts. These are sensitivity checks selected
after the main analysis. A second pass saved paired overlaps. A third
added sample keys, offsets, dimensions and central selection. All passes
gave identical original counts. The original paired fields agreed exactly.
media_versions.csv gives byte lengths and server ETags observed on the CVDF
mirror. Multipart ETags are version clues, not file digests.

3. Check the word summaries

The retrospective study is reproducible only from the aggregate counts
onward. Individual comparisons, predictions and inputs remain private.
Appendix A gives the scoring conventions. analyze.py reads counts.csv.

counts.csv preserves paired outcomes. Suffixes 2 and 0 indicate the radius
at each lookup. iou30_2 and iou70_2 change the threshold. large_* is the
single-frame prominence control. translation_possible asks whether any target
pair can attain IoU 0.50 by translation. all_small tests whether every compared
detection has less than half its target's area. A dash in the outcome columns
denotes no candidate for eligible words and no evaluation for other words.
The report distinguishes conditional agreement from C divided by all eligible
words. A zero matched denominator gives nan.

4. Repeat the EasyCom correspondence test

Use the Face_Bounding_Boxes and Head_Bounding_Boxes trees under Main from
https://github.com/facebookresearch/EasyComDataset/tree/91b0ff14d7bc495e984879cf8ef271769c195f4e
Obtain actual JSON files (resolve Git LFS pointers if needed). No video,
audio or other directories are needed. Keep the Session_*/clip.json paths.

  python3 correspondence.py /path/to/Main > rebuilt-easycom.csv
  cmp rebuilt-easycom.csv correspondence.csv

correspondence.txt records the follow-up design before computing these
results. Match files by relative path and frames by zero-based index,
subtracting one from the face frame number only. Keep indices divisible
by 20. Drop nonpositive extents and IDs lacking exactly one remaining
box in that view. Use supplied coordinates with width x2-x1 and height
y2-y1. For each common ID, query all valid references, including IDs
without a query. At threshold 0.50 ties favor the larger numeric ID.
The b and j columns encode correct, wrong or unmatched as in the AVA
tables. distractor indicates at least one other reference. false_b and
false_j indicate any other ID reaching threshold after removing the
counterpart. Restrict to distractor=1 for that negative control. n counts
participant-frame pairs. No identity labels or boxes are redistributed.

5. Repeat the audiovisual follow-up

Use the same EasyCom revision as above. Keep all face annotation filenames
so the middle clip can be selected. For each session download the matching
Head_Bounding_Boxes and Speech_Transcriptions JSON files and the corresponding
Video_Compressed MP4. Use the real assets, resolving Git LFS pointers. The
12 chosen clips are the entry at zero-based index floor(n/2) among sorted
face JSON filenames in each session. No individual outputs are distributed.

Use the AVA detector environment above, FFmpeg on PATH (tested with 8.1.1)
and the official Light-ASD repository and AVA checkpoint. The original run
used PyTorch on CPU. Model weights, media and upstream code are separate.

  python3 -m pip install torch==2.12.0 scipy==1.17.1 python_speech_features==0.6
  git clone https://github.com/Junhua-Liao/Light-ASD.git
  git -C Light-ASD checkout ed38c232de5efe0261dbd68627c0ade7cdfe14eb
  python3 audiovisual.py --main /path/to/Main --light Light-ASD --yunet yunet.onnx --changes rebuilt.csv > rebuilt-audio.csv
  diff -u changes.csv rebuilt.csv
  diff -u changes.joint.csv rebuilt.joint.csv
  diff -u audiovisual.csv rebuilt-audio.csv

Use --media DIRECTORY if Video_Compressed is under a separate root.
The script verifies both model hashes. The Light-ASD checkpoint is
weight/pretrain_AVA_CVPR.model with SHA-256
d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317.

See audio_protocol.txt for timing of design decisions. Remove the ID banner
by retaining the rightmost 1920 pixels. Transform and clip reference boxes
to this 1920 by 1080 view. Keep a participant when exactly one positive-area
box remains in each set. Speech intervals are one-based and inclusive.
All transcript event types count. The loader reads only the ASCII numeric
fields from the mixed-encoding transcription files. Never use the banner
to identify participants. Session 8 has a documented banner labeling error.

Run the two detectors on the midpoint frame at 640 by 360. Match at native
scale. For every candidate, round its midpoint-frame rectangle to integer
pixels and use that fixed crop over the second. Convert frames to grayscale,
resize the crop to 112 by 112 and sample source index floor((j+0.5)*20/25)
for j from 0 to 24. FFmpeg downmixes the embedded audio to mono signed
16-bit PCM at 16 kHz. Extract 13 MFCCs at 10 ms steps with 25 ms windows
using python_speech_features defaults. Repeat the final row to reach 100.
Run the model in evaluation mode. Rank by the positive-class logit at
index 12. Ties favor ascending box coordinates for detections or the
larger numeric ID for provided candidates. This is a fixed-crop adaptation
of Light-ASD. It uses neither the original demo tracker nor its ensemble.

audiovisual.csv groups outcomes by session, proposals and selector.
identity compares the chosen provided ID directly with the active ID.
A dash means that detections lack an independent ID. The remaining fields
use all shared IDs as references, with numeric ties favoring the larger ID.
face and head identify the reference set. b and j identify the rule. n counts
eligible seconds. shifted replaces only audio by the second 30 seconds later
modulo clip length. Compare conditions on the same eligible seconds.

Two additional pooled tables answer follow-up questions. changes.csv
pairs aligned and shifted choices. For provided candidates, changed refers
to participant ID, and C or W compares that ID with the transcript-active
participant. For detectors, changed refers to the selected box, and outcomes
use face references and IoU at 0.50. Abstentions remain abstentions because
the candidate set is fixed. changes.joint.csv restricts both detectors to
instants when both answered. Its four outcome columns follow audiovisual.csv.
Both checks were added after inspecting the original aggregate results.

6. Attribution

The measurements derive in part from Google Inc., AVA-ActiveSpeaker v1.0,
described by Joseph Roth et al. in "AVA-ActiveSpeaker: An Audio-Visual Dataset
for Active Speaker Detection" (https://arxiv.org/abs/1901.01342). Google lists
the annotations at https://sites.research.google/gr/ava/download/ under
Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes include sampling, box comparison, converting entity IDs to local ranks
or match outcomes, and aggregation. No endorsement by the dataset creators
is implied. The original videos and third-party models are separate resources.

EasyCom by Jacob Donley et al. (https://arxiv.org/abs/2107.04174) is
distributed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
The session counts summarize the comparisons described above. Consult the
source terms at https://github.com/facebookresearch/EasyComDataset/blob/main/LICENSE
for use of the original annotations. No endorsement is implied.
