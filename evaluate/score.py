"""Score the detector, and the SAM 2 masks drawn from its boxes, against a COCO ground-truth file (real val).

    <name>                  YOLO boxes, YOLO score: box AP (the BOP 2D detection metric, on whole boxes)
    <name>_sam2stretchft    one SAM 2 mask per YOLO box (tuned decoder), YOLO score: mask AP, class-agnostic mask
                            AP, box AP of the mask's box
    <name>_sam2stretchft_q  the same masks ranked by YOLO score x SAM's predicted mask IoU (as segment/predict.py)

    python evaluate/score.py --weights detector.pt --images data/prep/gray/images/val_real \
        --coco data/prep/coco_val_real.json --name detector \
        [--sam-checkpoint sam2.1_hiera_large.pt --sam-decoder sam_decoder.pt --sam-repo sam2]

Rows are appended to <results-dir>/results.csv, per-part AP to <name>_<split>_per_part.csv.
"""
import argparse
import contextlib
import copy
import csv
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "segment")]
from common import CLASSES  # noqa: E402
from predict import SAM2Image, load_gray, rle  # noqa: E402

FIELDS = ["time", "name", "split", "weights", "images", "imgsz", "box_AP", "box_AP50", "box_AP75",
          "mask_AP", "mask_AP50", "mask_AP75", "agnostic_AP", "agnostic_AP50"]
TAG = "sam2stretchft"


def load_coco(d):
    gt = COCO()
    gt.dataset = copy.deepcopy(d)
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def coco_ap(gt_dict, preds, img_ids, iou_type, agnostic=False):
    """COCO AP@[.5:.95], AP50, AP75 (in %) and per-part AP of preds; class-agnostic: every part is one class."""
    if agnostic:
        gt_dict = dict(gt_dict, categories=[{"id": 1, "name": "part"}],
                       annotations=[dict(a, category_id=1) for a in gt_dict["annotations"]])
        preds = [dict(p, category_id=1) for p in preds]
    if not preds:
        return [0.0, 0.0, 0.0], {}
    gt = load_coco(gt_dict)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(copy.deepcopy(preds)), iou_type)
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    prec = ev.eval["precision"]  # [IoU, recall, part, area, max dets]
    per_part = {cat: round(100 * float(p[p > -1].mean()), 2) for k, cat in enumerate(ev.params.catIds)
                if ((p := prec[:, :, k, 0, -1]) > -1).any()}
    return [round(100 * float(v), 2) for v in ev.stats[:3]], per_part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="YOLO detector weights")
    ap.add_argument("--images", required=True, help="image folder")
    ap.add_argument("--coco", required=True, help="ground-truth COCO file for those images")
    ap.add_argument("--name", required=True, help="run name in results.csv")
    ap.add_argument("--split", default="real_val")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
    ap.add_argument("--sam-checkpoint", help="sam2.1_hiera_large.pt: also score SAM 2 masks")
    ap.add_argument("--sam-decoder", help="tuned mask decoder (segment/train.py)")
    ap.add_argument("--sam-repo", help="facebookresearch/sam2 checkout, if sam2 is not installed")
    ap.add_argument("--results-dir", default=str(ROOT / "results/runs"))
    args = ap.parse_args()
    if bool(args.sam_checkpoint) != bool(args.sam_decoder):
        ap.error("--sam-checkpoint and --sam-decoder go together")

    from ultralytics import YOLO

    gt_dict = json.loads(Path(args.coco).read_text())
    gt = load_coco(gt_dict)
    img_ids = sorted(gt.getImgIds())[:args.limit or None]
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(args.weights)
    sam = SAM2Image(args.sam_checkpoint, args.sam_decoder, args.sam_repo, args.device) if args.sam_checkpoint else None
    box_preds, mask_preds, mask_preds_q, t0 = [], [], [], time.time()
    for n, iid in enumerate(img_ids):
        img = load_gray(Path(args.images) / gt.imgs[iid]["file_name"])
        r = yolo.predict(img, imgsz=args.imgsz, conf=args.conf, max_det=args.max_det, device=args.device,
                         verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        base = [{"image_id": iid, "category_id": CLASSES[c], "score": float(s)} for c, s in zip(cls, conf)]
        box_preds += [dict(p, bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])])
                      for p, b in zip(base, boxes)]
        if sam and len(boxes):
            masks, quality = sam(img, boxes)
            mask_preds += [dict(p, segmentation=rle(m)) for p, m in zip(base, masks)]
            mask_preds_q += [dict(p, score=p["score"] * float(np.clip(q, 0, 1)))
                             for p, q in zip(mask_preds[-len(masks):], quality)]
        if (n + 1) % 50 == 0 or n + 1 == len(img_ids):
            print(f"  {n + 1}/{len(img_ids)} images, {(time.time() - t0) / (n + 1):.2f} s/image", flush=True)

    row = {"time": datetime.now().isoformat(timespec="seconds"), "split": args.split, "images": len(img_ids),
           "imgsz": args.imgsz}
    box, box_parts = coco_ap(gt_dict, box_preds, img_ids, "bbox")
    rows = [dict(row, name=args.name, weights=args.weights, **dict(zip(FIELDS[6:9], box)))]
    parts = {"box_AP": box_parts}
    if sam:
        name, desc = f"{args.name}_{TAG}", f"{args.weights} + SAM 2 stretch + {args.sam_decoder}"
        mask, parts[f"{TAG}_AP"] = coco_ap(gt_dict, mask_preds, img_ids, "segm")
        agn, _ = coco_ap(gt_dict, mask_preds, img_ids, "segm", agnostic=True)
        mbox, _ = coco_ap(gt_dict, [dict(p, bbox=mask_utils.toBbox(p["segmentation"]).tolist()) for p in mask_preds],
                          img_ids, "bbox")
        rows.append(dict(row, name=name, weights=desc, **dict(zip(FIELDS[6:], mbox + mask + agn[:2]))))
        qmask, parts[f"{TAG}_q_AP"] = coco_ap(gt_dict, mask_preds_q, img_ids, "segm")
        rows.append(dict(row, name=f"{name}_q", weights=f"{desc}, score x predicted IoU",
                         **dict(zip(FIELDS[9:12], qmask))))
    csv_path = out / "results.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    with open(out / f"{args.name}_{args.split}_per_part.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["obj_id", *parts])
        for obj in sorted(parts["box_AP"]):
            w.writerow([obj, *(p.get(obj, "") for p in parts.values())])
    for r in rows:
        print(f"{r['name']}: box AP {r.get('box_AP', '-')}  AP50 {r.get('box_AP50', '-')}  AP75 {r.get('box_AP75', '-')}"
              + (f"  | mask AP {r['mask_AP']}  AP50 {r['mask_AP50']}  AP75 {r['mask_AP75']}  "
                 f"| agnostic {r.get('agnostic_AP', '-')}" if "mask_AP" in r else ""))
    print(f"appended to {csv_path}")


if __name__ == "__main__":
    main()
