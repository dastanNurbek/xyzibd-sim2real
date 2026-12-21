"""BOP 2D detection submission (COCO-style results json) for the XYZ-IBD test targets, from the detector alone.

    python evaluate/submit.py --weights detector.pt --data data/xyzibd --method yolo26mOwnV5x4AmodalDet
    -> results/<method>_xyzibd-test.json  (bop.felk.cvut.cz, task "2D detection of seen objects")

Same inference as evaluate/score.py: gray image as 3 channels, imgsz 960, conf 0.001, at most 100 boxes. The 6D
submission is the CSV that pose/estimate.py writes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import CLASSES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/xyzibd"), help="BOP dataset folder with test/ and targets")
    ap.add_argument("--method", required=True, help="BOP method name (letters and digits only)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    if not args.method.isalnum():
        sys.exit("BOP method names are letters and digits only")

    from ultralytics import YOLO
    yolo = YOLO(args.weights)
    data = Path(args.data)
    targets = json.loads((data / "test_targets_bop24.json").read_text())
    preds = []
    for n, t in enumerate(targets):
        g = cv2.imread(str(data / "test" / f"{t['scene_id']:06d}" / "gray_xyz" / f"{t['im_id']:06d}.png"),
                       cv2.IMREAD_GRAYSCALE)
        if n == 0:  # the first call builds the model on the device; keep it out of the timing
            yolo.predict(cv2.merge([g, g, g]), imgsz=args.imgsz, device=args.device, verbose=False)
        t0 = time.perf_counter()
        r = yolo.predict(cv2.merge([g, g, g]), imgsz=args.imgsz, conf=args.conf, max_det=args.max_det,
                         device=args.device, verbose=False)[0]
        dt = time.perf_counter() - t0
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            preds.append({"scene_id": t["scene_id"], "image_id": t["im_id"], "category_id": CLASSES[int(c)],
                          "score": float(s), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "time": dt})
        print(f"{n + 1}/{len(targets)} scene {t['scene_id']} im {t['im_id']}: {len(r.boxes)} boxes, {dt:.2f} s")
    out = Path(args.out) / f"{args.method}_xyzibd-test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds))
    print(f"wrote {out}: {len(preds)} detections, {len(targets)} images")


if __name__ == "__main__":
    main()
