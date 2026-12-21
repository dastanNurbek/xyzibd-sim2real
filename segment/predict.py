"""Instance masks for BOP frames: detector boxes -> SAM 2 masks with the tuned decoder, the input of pose/estimate.py.

Gray image as 3 channels, YOLO at --imgsz with conf 0.001 and at most 100 boxes, one SAM 2 mask per box,
score = YOLO score x SAM's predicted mask IoU. SAM 2 runs through the original code (facebookresearch/sam2,
SAM2ImagePredictor, which stretches the image to 1024 x 1024 as the decoder was trained), its weights rounded to
fp16 as in Ultralytics' sam2.1_l.pt (the model the decoder was trained in).

    python segment/predict.py --weights detector.pt --sam-checkpoint sam2.1_hiera_large.pt --sam-repo sam2 \
        --sam-decoder sam_decoder.pt --data data/xyzibd --split test --out masks_test.json

Each detection: scene_id, im_id, category_id, score, bbox, segmentation (RLE), time = seconds this frame took
(detector + SAM; pose/estimate.py adds the pose time, BOP wants the whole method's time per image). Model loading
and a warm-up pass on the first frame stay out of the timing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import CLASSES, split_frames  # noqa: E402

SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # inside the sam2 package


def rle(m):
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def load_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.merge([g, g, g])


class SAM2Image:
    """SAM 2 image predictor of the original code, one box prompt per box, single mask. Weights rounded to fp16 and
    back (Ultralytics' sam2.1_l.pt holds exactly these), then the tuned decoder loaded strictly, without the
    stability fallback. Compute stays fp32. The image embedding is computed once per image."""

    def __init__(self, checkpoint, decoder, repo=None, device=None, chunk=32):
        if repo:
            sys.path.insert(0, str(Path(repo).resolve()))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if device is None or str(device) == "":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).isdigit():
            device = f"cuda:{device}"
        self.torch, self.device = torch, str(device)
        model = build_sam2(SAM2_CONFIG, checkpoint, device=self.device)
        model.load_state_dict({k: v.half().float() if v.is_floating_point() else v
                               for k, v in model.state_dict().items()})
        dec = model.sam_mask_decoder
        dec.load_state_dict(torch.load(decoder, map_location=self.device), strict=True)
        dec.dynamic_multimask_via_stability = False
        self.predictor = SAM2ImagePredictor(model)
        self.chunk, self._img = chunk, None
        print(f"loaded SAM 2 {checkpoint} + decoder {decoder} on {self.device}")

    def __call__(self, img, boxes):
        """Masks (n x H x W bool) and predicted IoU (n,) for xyxy boxes."""
        torch, n = self.torch, len(boxes)
        with torch.inference_mode():
            if self._img is not img:
                self.predictor.set_image(img)
                self._img = img
            ms, qs = [], []
            for i in range(0, n, self.chunk):  # bounded memory: full-size logits are upsampled per chunk
                b = np.asarray(boxes[i:i + self.chunk], np.float32).reshape(-1, 4)
                m, q, _ = self.predictor.predict(box=b, multimask_output=False)
                ms.append(np.asarray(m).reshape(len(b), *img.shape[:2]) > 0)
                qs.append(np.asarray(q, np.float64).reshape(len(b)))
        return np.concatenate(ms), np.concatenate(qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="YOLO detector weights")
    ap.add_argument("--sam-checkpoint", required=True, help="sam2.1_hiera_large.pt")
    ap.add_argument("--sam-decoder", required=True, help="tuned mask decoder (segment/train.py)")
    ap.add_argument("--sam-repo", help="facebookresearch/sam2 checkout, if sam2 is not installed")
    ap.add_argument("--data", required=True, help="BOP dataset folder holding test/ (or val/)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--frames", help="scene:im,... or a file with one scene:im per line")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--min-score", type=float, default=0.1, help="detections kept in the output")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    split_dir, frames = split_frames(Path(args.data).expanduser().resolve(), args.split, args.frames)
    frames = frames[:args.limit or None]
    yolo = YOLO(args.weights)
    sam = SAM2Image(args.sam_checkpoint, args.sam_decoder, args.sam_repo, args.device)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    out, times, t_start = [], [], time.time()
    for n, (scene, im) in enumerate(frames):
        img = load_gray(split_dir / f"{scene:06d}" / "gray_xyz" / f"{im:06d}.png")
        if n == 0:  # first calls build the models on the device: keep them out of the timing
            r = yolo.predict(img, imgsz=args.imgsz, device=args.device, verbose=False)[0]
            if len(r.boxes):
                sam(img, r.boxes.xyxy.cpu().numpy()[:1])
        sync()
        t0 = time.perf_counter()
        r = yolo.predict(img, imgsz=args.imgsz, conf=args.conf, max_det=args.max_det, device=args.device,
                         verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        sync()
        t_det = time.perf_counter() - t0
        frame = []
        if len(boxes):
            masks, quality = sam(img, boxes)
            for b, c, s, m, q in zip(boxes, cls, conf, masks, quality):
                score = float(s) * float(np.clip(q, 0, 1))
                if score >= args.min_score and m.any():
                    frame.append({"scene_id": scene, "im_id": im, "category_id": CLASSES[c], "score": score,
                                  "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                                  "segmentation": rle(m)})
        sync()
        dt = time.perf_counter() - t0
        times.append((t_det, dt - t_det))
        out += [dict(d, time=round(dt, 3)) for d in frame]
        if n < 3 or (n + 1) % 10 == 0 or n + 1 == len(frames):
            det, sm = np.mean(times, axis=0)
            print(f"  {n + 1}/{len(frames)} frames, {len(out)} masks with score >= {args.min_score}, "
                  f"{det + sm:.2f} s/frame (detect {det:.2f} + SAM {sm:.2f}; "
                  f"elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out))
    print(f"wrote {dst}: {len(out)} masks on {len({(d['scene_id'], d['im_id']) for d in out})}/{len(frames)} frames")


if __name__ == "__main__":
    main()
