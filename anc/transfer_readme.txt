Five-detector comparison on separate AVA recordings

Offline checks, Python 3.11 or later, standard library only

  python3 test_transfer.py
  python3 transfer_report.py

transfer_protocol.txt records the predictions and analysis choices before
scoring. Its local checksum and the manifest checksum are in test_transfer.py.
Neither is an external timestamp or a public preregistration. The split names
refer to the AVA distribution. No detector was trained in this experiment.

transfer.csv contains aggregate counts n. Each source contributes the same
eligible samples to each detector. faces distinguishes one or multiple
annotated IDs. both refers only to YuNet and Haar answering on the same frame.
Columns b and j are the containment and IoU outcomes. scaled is the outcome
under IoU after the frozen size adjustment, applicable to YuNet and Haar only.
C, W, U and A have the meanings in README.txt. A dash means inapplicable.
A missing decode is recorded separately for every detector and omitted
from comparisons. Rows describe joint transitions within a detector.
No timing, image, identity label, or individual score is included.

The two scaling divisors for each original detector are the discovery medians
in diagnostics.txt, computed by robustness.py on the AVA validation rerun.
Only correct containment matches enter those medians. The transform estimates
an annotation convention using labels in the discovery data. It uses no new
video labels. Neither original detector is retrained. We change coordinates
only after selecting a box. For the other detectors there is no scaling arm.

For each resample, transfer_report.py draws 40 positions with replacement
from the lexically sorted source list using random.Random(20261204).choices.
It sums counts and denominators before division and takes inclusive percentile
endpoints over 20,000 paired draws. This differs from the equal-video summary
of the discovery data. The pair count treats a tie in either rule separately.

Full rerun

Use the frame experiment environment from README.txt and its yunet.onnx.
The additional dependencies below reproduce the CPU environment used here.
Use a separate environment. facenet-pytorch 2.6.0 specifies older Torch
and NumPy constraints. We installed the wheel without dependency resolution
and explicitly supplied the versions below. The experiment uses only MTCNN.
The InsightFace weights are restricted to noncommercial research. Obtain
them separately under the upstream terms. No third-party weights are included.
See https://github.com/deepinsight/insightface/tree/master/model_zoo and
https://github.com/timesler/facenet-pytorch for model provenance.

  python3 -m pip install torch==2.12.0 torchvision==0.27.0 onnx==1.22.0 onnxruntime==1.26.0 Pillow requests tqdm
  python3 -m pip install --no-deps facenet-pytorch==2.6.0
  mkdir -p models insight_detector
  cp yunet.onnx models/
  curl -fL https://raw.githubusercontent.com/opencv/opencv/4.13.0/samples/dnn/face_detector/deploy.prototxt -o models/deploy.prototxt
  curl -fL https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel -o models/ssd.caffemodel
  curl -fLO https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
  unzip -jo buffalo_l.zip '*det_10g.onnx' -d models
  base=https://raw.githubusercontent.com/deepinsight/insightface/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/python-package/insightface/model_zoo
  curl -fL "$base/retinaface.py" -o insight_detector/retinaface.py
  curl -fL "$base/onnxruntime_utils.py" -o insight_detector/onnxruntime_utils.py
  curl -fLO https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2
  tar -xjf ava_activespeaker_train_v1.0.tar.bz2
  python3 transfer.py new-run --models models --annotations ava_activespeaker_train_v1.0
  diff -u transfer.csv new-run/transfer.csv

Pass the directory containing the 120 training annotation CSVs if your
extractor uses a different layout. To reconstruct transfer_videos.txt, take
the filenames ending in -activespeaker.csv, remove this suffix, ignore hidden
files and follow transfer_protocol.txt. Resolve extensions from the CVDF
trainval media list. Use --local DIRECTORY for a local media mirror. Each
source writes atomically and is skipped on resume if present. Use an empty
directory when changing inputs. For individual jobs use --one=FILENAME
(including the equals sign, since some IDs begin with a hyphen). Finish with
python3 transfer.py new-run --combine-only after all 40 source jobs finish.

All inputs start with the width-640 BGR frame from validation.py. MTCNN
receives RGB, minimum face size 20, stage thresholds 0.6, 0.7 and 0.7,
pyramid factor 0.709. The SSD uses the model's own suppression. The
InsightFace detector is SCRFD-10GF from buffalo_l, run through the upstream
RetinaFace wrapper with one 640-square input size. No recognition model
is loaded. We clip before choosing largest area. Coordinates are normalized
and computed ties favor ascending coordinates. Operating points differ.
Backend and version differences can affect near-threshold decisions.

The runner checks model hashes for YuNet, SSD and SCRFD. Other SHA-256 values

Training annotation archive
528594517178b2d04ab28914d35c95c3e2bdca5c46e7af359921968bef60c3d5
MTCNN pnet.pt
bbb937de72efc9ef83b186c49f5f558467a1d7e3453a8ece0d71a886633f6a86
MTCNN rnet.pt
a2a71925e0b9996a42f63e47efc1ca19043e69558b5c523b978d611dfae49c8f
MTCNN onet.pt
165bfbe42940416ccfb977545cf0e976d5bf321f67083ae2aaaa5c764280118d


Post hoc resampling checks

transfer_report.py uses the same sorted videos, seed and paired draws
for the change in the YuNet minus Haar margin (containment minus IoU),
the number of draws with both predicted strict signs, the two unique
winners and the distribution of pair reversal counts. Each draw pools
counts before ranking. Ties do not count as strict reversals or unique
wins. These checks were added after inspecting the results.
