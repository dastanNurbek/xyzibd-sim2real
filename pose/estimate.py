"""6D poses from the instance masks with SAM-6D's pose estimation model (PEM), inference only.

SAM-6D's own mask stage is skipped: the masks come from segment/predict.py. For every frame: gray image (as 3
channels) + depth (scene_camera_xyz.json: cam_K, depth_scale -> mm), detections with score >= --min-score, one PEM
pass per part type with that part's templates. Score of a pose = mask score x PEM pose score. Output: a BOP result
CSV (scene_id,im_id,obj_id,score,R,t,time; t in mm, time = this frame's seconds plus the masks' own), written frame
by frame so --resume continues an interrupted run.

    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python pose/estimate.py --masks masks_test.json --data data/xyzibd \
        --split test --sam6d SAM-6D --templates sam6d_templates --out yolo26mSam2v2s01Sam6d_xyzibd-test.csv

Templates: <templates>/obj_<id:06d>/templates/{rgb,mask,xyz}_<0..41> from SAM-6D's
Render/render_custom_templates.py --colorize True. Needs SAM-6D's environment (pose/setup.py): its compiled
pointnet2 ops and the PEM checkpoint. SAM-6D's code imports from its own folders and loads files relative to the PEM
folder, so the PEM adds those folders to sys.path and changes the working directory.
"""
import argparse
import csv
import faulthandler
import importlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import split_frames  # noqa: E402


def find_pem(path):
    path = Path(path).expanduser().resolve()
    for p in (path, path / "Pose_Estimation_Model", path / "SAM-6D" / "Pose_Estimation_Model"):
        if (p / "run_inference_custom.py").exists():
            return p
    sys.exit(f"no Pose_Estimation_Model under {path}")


class PEM:
    """SAM-6D's PEM on given masks. dets: dicts with category_id, score and segmentation (COCO RLE). Each pose:
    (obj_id, score, R 3 x 3, t (3,) metres). PEM's "no pose" outputs (t_z <= 0) are dropped and counted."""

    def __init__(self, sam6d, templates, models, chunk=8, seed=1, log=print):
        self.pem = find_pem(sam6d)
        self.templates = Path(templates).expanduser().resolve()
        self.models = Path(models).expanduser().resolve()
        ckpt = self.pem / "checkpoints/sam-6d-pem-base.pth"
        self.chunk, self.log, self.n_dropped = chunk, log, 0
        for sub in ("", "provider", "utils", "model", "model/pointnet2"):
            sys.path.insert(0, str(self.pem / sub))
        os.chdir(self.pem)
        import cv2
        import gorilla
        import numpy as np
        import pycocotools.mask as mask_utils
        import torch
        import trimesh
        import run_inference_custom as ric
        from data_utils import get_bbox, get_point_cloud_from_depth, get_resize_rgb_choose
        self.cv2, self.np, self.torch, self.trimesh, self.ric = cv2, np, torch, trimesh, ric
        self.mask_utils = mask_utils
        self.get_bbox, self.cloud_from_depth, self.resize_choose = (get_bbox, get_point_cloud_from_depth,
                                                                    get_resize_rgb_choose)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        cfg = gorilla.Config.fromfile(str(self.pem / "config/base.yaml"))
        self.tcfg = cfg.test_dataset
        t0 = time.perf_counter()
        self.model = importlib.import_module("pose_estimation_model").Net(cfg.model).cuda().eval()
        gorilla.solver.load_checkpoint(model=self.model, filename=str(ckpt))
        log(f"PEM loaded in {time.perf_counter() - t0:.1f} s on {torch.cuda.get_device_name(0)}")
        self.objects = {}  # obj_id -> (template points, template features, model points, radius)

    def object_data(self, obj_id):
        if obj_id not in self.objects:
            torch, np = self.torch, self.np
            t1 = time.perf_counter()
            tem = self.ric.get_templates(str(self.templates / f"obj_{obj_id:06d}" / "templates"), self.tcfg)
            with torch.no_grad():
                tem_pts, tem_feat = self.model.feature_extraction.get_obj_feats(*tem)
            torch.cuda.synchronize()
            self.log(f"  part {obj_id}: template features in {time.perf_counter() - t1:.1f} s")
            mesh = self.trimesh.load_mesh(str(self.models / f"obj_{obj_id:06d}.ply"))
            pts = mesh.sample(self.tcfg.n_sample_model_point).astype(np.float32) / 1000.0
            self.objects[obj_id] = (tem_pts, tem_feat, pts, float(np.max(np.linalg.norm(pts, axis=1))))
        return self.objects[obj_id]

    def instances(self, dets, image, depth, cloud, radius):
        """SAM-6D's get_test_data on arrays: masked crop, observed points within 1.2 radius of their centre."""
        np, torch, tcfg = self.np, self.torch, self.tcfg
        rgbs, clouds, chooses, kept = [], [], [], []
        for d in dets:
            mask = np.logical_and(self.mask_utils.decode(d["segmentation"]) > 0, depth > 0)
            if mask.sum() <= 32:
                continue
            y1, y2, x1, x2 = self.get_bbox(mask)
            mask = mask[y1:y2, x1:x2]
            choose = mask.astype(np.float32).flatten().nonzero()[0]
            pts = cloud[y1:y2, x1:x2, :].reshape(-1, 3)[choose, :]
            flag = np.linalg.norm(pts - pts.mean(0)[None], axis=1) < radius * 1.2
            if flag.sum() < 4:
                continue
            choose, pts = choose[flag], pts[flag]
            n = tcfg.n_sample_observed_point
            idx = np.random.choice(len(choose), n, replace=len(choose) <= n)
            choose, pts = choose[idx], pts[idx]
            rgb = image[y1:y2, x1:x2, :][:, :, ::-1]
            if tcfg.rgb_mask_flag:
                rgb = rgb * (mask[:, :, None] > 0).astype(np.uint8)
            rgb = self.cv2.resize(rgb, (tcfg.img_size, tcfg.img_size), interpolation=self.cv2.INTER_LINEAR)
            rgbs.append(self.ric.rgb_transform(np.array(rgb)))
            clouds.append(torch.FloatTensor(pts))
            chooses.append(torch.IntTensor(self.resize_choose(choose, [y1, y2, x1, x2], tcfg.img_size)).long())
            kept.append(d)
        return rgbs, clouds, chooses, kept

    def estimate(self, image, depth, K, dets):
        """Poses of one frame; .t_pem = seconds spent in PEM forward passes."""
        torch = self.torch
        cloud = self.cloud_from_depth(depth, K)
        by_obj = defaultdict(list)
        for d in dets:
            by_obj[d["category_id"]].append(d)
        poses, self.t_pem = [], 0.0
        for obj_id, group in sorted(by_obj.items()):
            tem_pts, tem_feat, model_pts, radius = self.object_data(obj_id)
            rgbs, clouds, chooses, kept = self.instances(group, image, depth, cloud, radius)
            for s in range(0, len(kept), self.chunk):
                m = len(kept[s:s + self.chunk])
                batch = {"pts": torch.stack(clouds[s:s + m]).cuda(), "rgb": torch.stack(rgbs[s:s + m]).cuda(),
                         "rgb_choose": torch.stack(chooses[s:s + m]).cuda(),
                         "score": torch.FloatTensor([d["score"] for d in kept[s:s + m]]).cuda(),
                         "model": torch.FloatTensor(model_pts).unsqueeze(0).repeat(m, 1, 1).cuda(),
                         "K": torch.FloatTensor(K).unsqueeze(0).repeat(m, 1, 1).cuda(),
                         "dense_po": tem_pts.repeat(m, 1, 1), "dense_fo": tem_feat.repeat(m, 1, 1)}
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.no_grad():
                    o = self.model(batch)
                pose_score = o["pred_pose_score"].cpu().numpy()
                self.t_pem += time.perf_counter() - t1
                R = o["pred_R"].cpu().numpy()
                t = o["pred_t"].cpu().numpy()
                for j, d in enumerate(kept[s:s + m]):
                    if t[j][2] <= 0:  # PEM's "no pose" (R = I, t = 0, score 0)
                        self.n_dropped += 1
                        continue
                    poses.append((obj_id, float(d["score"]) * float(pose_score[j]), R[j], t[j]))
        return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="segment/predict.py output")
    ap.add_argument("--data", required=True, help="BOP dataset folder holding test/ (or val/) and models/")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--frames", help="scene:im,scene:im or a text file with one scene:im per line")
    ap.add_argument("--limit", type=int, help="first N frames only")
    ap.add_argument("--out", required=True, help="BOP csv, named <method>_xyzibd-<split>.csv")
    ap.add_argument("--sam6d", required=True, help="SAM-6D repo (pose/setup.py)")
    ap.add_argument("--templates", required=True, help="folder with obj_<id>/templates/")
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=8, help="instances per PEM forward pass (1 on a 4 GB GPU)")
    ap.add_argument("--gpu", default="0", help="CUDA device index")
    ap.add_argument("--resume", action="store_true", help="skip frames already in --out")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    faulthandler.dump_traceback_later(600, repeat=True)  # a stuck run prints where it is every 10 min
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    data = Path(args.data).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()

    split_dir, frames = split_frames(data, args.split, args.frames)
    frames = frames[:args.limit or None]
    dets, mask_time = defaultdict(list), {}
    for d in json.loads(Path(args.masks).expanduser().read_text()):
        mask_time[(d["scene_id"], d["im_id"])] = float(d.get("time", 0.0))  # detector + SAM seconds
        if d["score"] >= args.min_score:
            dets[(d["scene_id"], d["im_id"])].append(d)
    done = set()
    if args.resume and out.exists():
        with open(out) as f:
            done = {(int(r["scene_id"]), int(r["im_id"])) for r in csv.DictReader(f)}
    todo = [f for f in frames if f not in done]
    print(f"{len(frames)} frames in {args.split}, {len(done)} already in {out.name}, "
          f"{sum(len(dets[f]) for f in todo)} detections with score >= {args.min_score} to run", flush=True)

    pem = PEM(args.sam6d, args.templates, data / "models", chunk=args.chunk, seed=args.seed,
              log=lambda m: print(m, flush=True))
    import cv2
    import numpy as np
    import torch

    for obj_id in sorted({d["category_id"] for fr in todo for d in dets[fr]}):
        pem.object_data(obj_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not (args.resume and out.exists())
    f = open(out, "w" if new_file else "a", newline="")
    if new_file:
        f.write("scene_id,im_id,obj_id,score,R,t,time\n")
    cams, times, n_poses, t_start = {}, [], 0, time.perf_counter()
    for n, (scene, im) in enumerate(todo):
        if scene not in cams:
            cams[scene] = json.loads((split_dir / f"{scene:06d}" / "scene_camera_xyz.json").read_text())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cam = cams[scene][str(im)]
        K = np.array(cam["cam_K"], dtype=np.float32).reshape(3, 3)
        gray = cv2.imread(str(split_dir / f"{scene:06d}" / "gray_xyz" / f"{im:06d}.png"), cv2.IMREAD_UNCHANGED)
        image = np.repeat(gray[:, :, None], 3, axis=2) if gray.ndim == 2 else gray[:, :, ::-1]
        image = image.astype(np.uint8)
        depth = cv2.imread(str(split_dir / f"{scene:06d}" / "depth_xyz" / f"{im:06d}.png"), cv2.IMREAD_UNCHANGED)
        depth = depth.astype(np.float32) * cam["depth_scale"] / 1000.0
        rows = pem.estimate(image, depth, K, dets[(scene, im)])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        times.append(dt)
        for obj_id, score, R, t in rows:
            f.write(f"{scene},{im},{obj_id},{score:.6f},{' '.join(f'{v:.8f}' for v in R.flatten())},"
                    f"{' '.join(f'{v:.4f}' for v in t * 1000.0)},{dt + mask_time.get((scene, im), 0.0):.3f}\n")
        f.flush()
        n_poses += len(rows)
        if n < 3 or (n + 1) % 10 == 0 or n + 1 == len(todo):
            print(f"  {n + 1}/{len(todo)} frames, {n_poses} poses, {np.mean(times):.2f} s/frame "
                  f"(PEM {pem.t_pem:.2f} s last frame; elapsed {(time.perf_counter() - t_start) / 60:.1f} min)",
                  flush=True)
    f.close()
    if times:
        print(f"done: {len(todo)} frames, {n_poses} poses ({pem.n_dropped} empty PEM outputs dropped), "
              f"mean {np.mean(times):.2f} s/frame, peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB -> {out}")


if __name__ == "__main__":
    main()
