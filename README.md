<h1 align="center">Render Appearance for Synthetic-Only 6D Pose Estimation in Industrial Bin Picking</h1>

<p align="center">
  <a href="https://dastannurbek.github.io"><b>Dastan Nurbekuly</b></a>
</p>

<p align="center"><img src="assets/hero_1920x800.png" width="100%"></p>

This repository estimates the 6D pose of the 15 industrial parts of
[XYZ-IBD](https://huggingface.co/datasets/bop-benchmark/xyzibd), the industrial bin-picking dataset of the BOP
benchmark. Its real bins are photographed with an XYZ gray and depth camera. The method works from a single view.
The YOLO26m detector and the SAM 2 mask decoder are trained on 10,440 of our own BlenderProc renders, instead of the
45,000 synthetic (PBR) training images that come with the dataset. SAM 2's image encoder and SAM-6D keep their
authors' pretrained weights. On the BOP test set it reaches 86.9 box AP for 2D detection and 0.896 AP for 6D
detection.

# Table of contents
- [Overview](#overview)
  - [Synthetic training data](#synthetic-training-data)
  - [Pipeline](#pipeline)
  - [Results](#results)
- [Setup](#setup)
  - [Environment](#environment)
  - [Data](#data)
  - [Directory structure](#directory-structure)
- [Using the pipeline](#using-the-pipeline)
  - [1. Render](#1-render)
  - [2. Prepare the training sets](#2-prepare-the-training-sets)
  - [3. Train the detector](#3-train-the-detector)
  - [4. Fine-tune the SAM 2 mask decoder](#4-fine-tune-the-sam-2-mask-decoder)
  - [5. Estimate poses and write the BOP submission](#5-estimate-poses-and-write-the-bop-submission)
  - [Running on Kaggle](#running-on-kaggle)
- [Acknowledgements](#acknowledgements)
- [License](#license)

# Overview

### Synthetic training data
<p align="center"><img src="assets/render_vs_real_1920x800.png" width="100%"></p>

Left: our render. Right: a real XYZ-IBD image.

- **Scene:** one part type, dropped with physics into a CAD model of one of the 4 real bins. Bin sizes and rims were
  measured from the real depth images.
- **Camera:** real XYZ intrinsics, 1440 x 1080, gray + depth, 6 views per scene, 0.58 to 0.76 m above the bin.
- **Randomised per scene:** part gray, roughness and metalness, light power, bin and background colours, plus sensor
  blur and noise.
- **Look:** we rebuilt the 15 real validation scenes in Blender, fitted the look to the photos with Claude
  (Anthropic), then randomised widely around that fit.
- **Size:** 4 seeds x 435 scenes x 6 views = 10,440 images.

**What helped and what didn't** (detector AP on the 750 real val images or on BOP test, same training recipe)

| Change | Effect |
|---|---|
| Gray images instead of colour | +2.7 val mask AP (official renders, 14.5 vs 11.7) |
| Our renders instead of the same number of official ones | +1.8 val (68.5 vs 66.7) |
| Wide random ranges around the fitted look (v5) | +3.2 test (65.8 to 69.0); val-to-test gap 4.7 to 2.2 |
| 4x more renders | +7.5 test (79.4 to 86.9) |
| Fitting the look closely to the val scenes alone (v4 vs v3) | no gain (68.5 vs 68.8 val) |
| Depth as an extra input channel | -7.0 val (official renders, 25.7 vs 32.7) |
| 4x more official renders at the same compute | no gain (65.4 vs 66.7 val) |

### Pipeline
<p align="center"><img src="assets/pipeline.png" width="100%"></p>

A YOLO26m detector finds every part and draws a box around the whole part, also where other parts cover it, as BOP
scores it. SAM 2.1-L turns each box into a mask of the visible part; only its mask decoder is fine-tuned on the
renders, with boxes shifted by the detector's own typical errors. SAM-6D's pose model then matches each masked part
to its 3D model, using the depth image. It is used as released, not retrained.

### Results
On the BOP test set of XYZ-IBD:

| Task | Metric | Score |
|---|---|---|
| 2D detection | box AP | **86.9** |
| 6D detection | AP (MSPD 0.892, MSSD 0.901) | **0.896** |

<p align="center"><img src="assets/progress_1920x800.png" width="80%"></p>

Each step changed one thing. After the detector, the 6D pipeline went from 0.873 with the first SAM decoder to 0.880
with a retrained decoder (new recipe, images stretched to a square as SAM 2 expects), and to 0.896 after keeping
weaker masks (score cut-off 0.3 to 0.1). Per-part and validation scores are in [results/](results/README.md).

On 22 Dec 2026, the 2D detection entry ([YOLO26-SAM2-SAM6D (detector, custom synth)](https://bop.felk.cvut.cz/method_info/2098/)) is #1 on the [XYZ-IBD 2D detection leaderboard](https://bop.felk.cvut.cz/leaderboards/detection-bop22/xyz-ibd/), and the 6D entry ([YOLO26-SAM2-SAM6D (custom synth)](https://bop.felk.cvut.cz/method_info/2099/)) is #6 and the second best single-view entry on the [XYZ-IBD 6D detection leaderboard](https://bop.felk.cvut.cz/leaderboards/pose-detection-bop24/xyz-ibd/).

# Setup

### Environment
Python 3.10 to 3.13 and a CUDA GPU (a 16 GB T4 is enough):

```bash
git clone https://github.com/dastanNurbek/xyzibd-sim2real
cd xyzibd-sim2real
pip install -r requirements.txt
```

The masks use the original SAM 2 code at the commit the decoder was trained with, and its checkpoint:

```bash
git clone https://github.com/facebookresearch/sam2 ext/sam2
git -C ext/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
pip install "hydra-core>=1.3.2" "iopath>=0.1.10"
wget -P ext https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

SAM-6D (its pose model, CUDA ops and weights) is installed by:

```bash
python pose/setup.py --dir ext
```

### Data
The real data comes from the official [XYZ-IBD dataset](https://huggingface.co/datasets/bop-benchmark/xyzibd).
`data/fetch_real.py` downloads only the files of the XYZ camera (val about 2.7 GB, test about 1 GB) and unpacks
them as a BOP folder:

```bash
python data/fetch_real.py --out data/real --splits val test base models
python data/fetch_real.py unpack data/real data/xyzibd
```

Rendering also needs the CC0 textures from [ambientCG](https://ambientcg.com/) listed in `configs/render.yaml`, in
`data/cc_textures/<name>/` (notebook 1 downloads them).

### Directory structure

```bash
xyzibd-sim2real/
├── configs/          # settings for rendering, the detector and the SAM decoder
├── render/           # BlenderProc scenes: render.py, bins.py (the four bins), materials.py
├── data/             # fetch_real.py, prepare.py
│   ├── xyzibd/       # BOP folder: models/, val/, test/, camera and targets files
│   ├── real/         # fetch_real.py downloads
│   └── cc_textures/  # ambientCG textures
├── detect/           # YOLO training (train.py, augment.py)
├── segment/          # SAM 2 decoder fine-tuning (train.py) and masks from boxes (predict.py)
├── pose/             # SAM-6D install (setup.py) and 6D poses from masks (estimate.py)
├── evaluate/         # box and mask AP (score.py), 2D BOP submission (submit.py)
├── notebooks/        # the same steps as Kaggle notebooks
└── results/          # scores and submitted files
```

# Using the pipeline

### 1. Render
One render run per seed, 435 scenes x 6 views (about 11 h on two T4s). `--claim-dir` lets several processes share
the scenes:

```bash
blenderproc run render/render.py --out renders/s0_w0 --seed 0 --claim-dir renders/claims_s0
python data/prepare.py pack renders/s0_w0 --out data/raw_s0
```

Repeat for seeds 1 to 3.

### 2. Prepare the training sets
Gray images with whole-part boxes for the detector, plus the real val ground truth, and visible masks for SAM:

```bash
python data/prepare.py build --raw data/raw_s0 data/raw_s1 data/raw_s2 data/raw_s3 --real-val data/real \
    --amodal --out data/prep
python data/prepare.py build --raw data/raw_s0 data/raw_s1 data/raw_s2 data/raw_s3 --sam-labels --labels-only \
    --out data/sam_labels
```

### 3. Train the detector
30 epochs (about 5.5 h on two T4s), then box AP on the 750 real val images:

```bash
python detect/train.py --data data/prep/gray/data.yaml --name detector --device 0,1
python evaluate/score.py --weights runs/detect/detector/weights/last.pt --images data/prep/gray/images/val_real \
    --coco data/prep/coco_val_real.json --name detector
```

### 4. Fine-tune the SAM 2 mask decoder
First measure the detector's box errors on held-out renders, then train with them (10 epochs, about 7 h on two
T4s), then mask AP on real val:

```bash
python segment/train.py noise --weights runs/detect/detector/weights/last.pt --set data/prep/gray \
    --sam-labels data/sam_labels --out runs/box_noise.json
torchrun --nproc_per_node=2 segment/train.py fit --set data/prep/gray --sam-labels data/sam_labels \
    --box-noise runs/box_noise.json --real-coco data/prep/coco_val_real.json --out runs/sam_decoder
python evaluate/score.py --weights runs/detect/detector/weights/last.pt --images data/prep/gray/images/val_real \
    --coco data/prep/coco_val_real.json --name detector --sam-checkpoint ext/sam2.1_hiera_large.pt \
    --sam-decoder runs/sam_decoder/decoder_best.pt --sam-repo ext/sam2
```

### 5. Estimate poses and write the BOP submission
SAM-6D needs template images of each part, rendered with its own script (`blenderproc run
ext/SAM-6D/SAM-6D/Render/render_custom_templates.py --cad_path data/xyzibd/models/obj_000001.ply --output_dir
ext/templates/obj_000001 --colorize True`, once per part). Then masks, poses and the two submission files:

```bash
python segment/predict.py --weights runs/detect/detector/weights/last.pt --sam-checkpoint ext/sam2.1_hiera_large.pt \
    --sam-decoder runs/sam_decoder/decoder_best.pt --sam-repo ext/sam2 --data data/xyzibd --split test \
    --out results/runs/masks_test.json
python pose/estimate.py --masks results/runs/masks_test.json --data data/xyzibd --split test --sam6d ext/SAM-6D \
    --templates ext/templates --out results/runs/mymethod_xyzibd-test.csv
python evaluate/submit.py --weights runs/detect/detector/weights/last.pt --method mymethod --out results/runs
```

Upload the CSV (6D detection) and the json (2D detection) at [bop.felk.cvut.cz](https://bop.felk.cvut.cz/).

### Running on Kaggle
The same steps run as five notebooks on Kaggle's free T4 GPUs, in [notebooks/](notebooks/): run them in order and
attach each output to the next. Kaggle stops a session after 12 hours; notebooks 1 and 3 can continue from an
unfinished output.

| Notebook | Gives | Time |
|---|---|---|
| [1_render](notebooks/1_render.ipynb) | one render set per seed (run seeds 0 to 3) | ~11 h per seed, 2 x T4 |
| [2_prepare](notebooks/2_prepare.ipynb) | detector set, SAM labels, real val | CPU |
| [3_detector](notebooks/3_detector.ipynb) | detector weights, box AP | ~5.5 h, 2 x T4 |
| [4_sam](notebooks/4_sam.ipynb) | tuned mask decoder, mask AP | ~7 h, 2 x T4 |
| [5_pipeline](notebooks/5_pipeline.ipynb) | BOP test submissions | ~6 s per image |

# Acknowledgements
This work builds on [XYZ-IBD](https://huggingface.co/datasets/bop-benchmark/xyzibd) (CC BY-NC-SA 4.0), the
[BOP benchmark](https://bop.felk.cvut.cz/), [BlenderProc](https://github.com/DLR-RM/BlenderProc),
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [SAM 2](https://github.com/facebookresearch/sam2)
(Apache-2.0), [SAM-6D](https://github.com/JiehongLin/SAM-6D) and [ambientCG](https://ambientcg.com/) textures (CC0).
The look of the renders was fitted with help from Claude (Anthropic).

# License
This project is licensed under [AGPL-3.0](LICENSE).
