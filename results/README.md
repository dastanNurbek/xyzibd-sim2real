# Results

The detector and the SAM 2 mask decoder were trained on our renders (render/render.py, 4 seeds, 10,440 frames).
SAM 2's image encoder and SAM-6D keep their authors' pretrained weights.

| Benchmark | Metric | Score |
|---|---|---|
| BOP test, 2D detection (`bop_2d_test_yolo26mOwnV5x4AmodalDet.json`) | box AP | 86.9 |
| BOP test, 6D detection (`bop_6d_test_yolo26mSam2v2s01Sam6d.csv`) | AP (MSPD / MSSD) | 0.896 (0.892 / 0.901) |
| Real val (750 frames), detector | box AP | 85.0 |
| Real val, detector + SAM 2 (tuned decoder), score x predicted IoU | mask AP | 68.1 |
| Real val, full pipeline | pose AP | 88.65 |

BOP test scores are from the BOP evaluation server; real val scores from evaluate/score.py (box and mask AP,
COCO AP@[.5:.95]).

## Per part, real val

| Part | Box AP | Mask AP | Box AP on held-out renders |
|---|---|---|---|
| 1 | 85.8 | 69.2 | 79.3 |
| 2 | 91.3 | 82.7 | 98.3 |
| 4 | 93.5 | 63.9 | 95.0 |
| 5 | 92.6 | 84.9 | 93.9 |
| 6 | 96.0 | 72.8 | 90.9 |
| 8 | 86.3 | 47.0 | 88.1 |
| 9 | 71.1 | 55.1 | 71.5 |
| 10 | 77.4 | 71.9 | 88.2 |
| 11 | 70.4 | 53.6 | 73.4 |
| 12 | 76.6 | 63.7 | 87.6 |
| 13 | 92.2 | 74.9 | 82.8 |
| 14 | 82.0 | 72.0 | 83.7 |
| 15 | 75.1 | 70.7 | 80.3 |
| 16 | 94.8 | 76.7 | 93.8 |
| 17 | 90.5 | 62.3 | 95.8 |

Mask AP is the score x predicted IoU ranking (`sam2stretchft_q_AP`).

## Files

- `bop_2d_test_*.json`, `bop_6d_test_*.csv`: the BOP test submissions as uploaded.
- `detector_results.csv`, `sam_results.csv`: evaluate/score.py rows (real val and held-out renders).
- `detector_real_val_per_part.csv`, `detector_render_val_per_part.csv`, `sam_real_val_per_part.csv`: per-part AP.
