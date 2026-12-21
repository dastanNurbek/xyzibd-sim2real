"""Renders and real val -> training sets for the detector and SAM. CPU only, run once.

    python data/prepare.py pack renders/w0 renders/w1 --out data/raw_s0      # render folders -> one raw set
    python data/prepare.py build --raw data/raw_s0 data/raw_s1 --real-val data/real --amodal --out data/prep
    python data/prepare.py build --raw data/raw_s0 data/raw_s1 --sam-labels --labels-only --out data/sam_labels

pack: the render/render.py outputs of one seed (one per process) -> manifest.json + chunks/<chunk>.chunk (stored zips
    in BOP layout, gray PNG). One chunk per part and batch (<part:03d><batch:03d>); --merge continues an earlier set
    (a later render session), whose chunks are kept. scene_gt_info gets bbox_obj (the whole-part box) from the part
    model drawn with its pose.
build: raw sets (several = one render plan with several seeds) and real val -> a prepared set:
    gray/images/<split>/<name>.png, gray/labels/<split>/<name>.txt (one YOLO polygon per instance), gray/data.yaml,
    coco_val_render.json, coco_val_real.json (box and mask ground truth for evaluate/score.py), prep.yaml.
    splits: train, val_render (seed 0's last scene of each part), val_real (real XYZ camera val).
    --amodal: the polygon is the outline of the whole part (hidden pieces too) and the COCO boxes are whole boxes,
    as BOP 2D detection scores them; the COCO masks stay visible masks.
    --sam-labels: sam/<split>/<name>.json per render frame: visible mask (RLE), whole box, visibility, for
    segment/train.py. --labels-only writes only these.
Render instances less visible than --min-visib get no label and iscrowd=1 (real val keeps 0.1: its labels cover only
the top layer of each pile).
"""
import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import CLASSES, NAMES, OBJ_TO_CLS, mask_to_polygon  # noqa: E402

FORMAT = "xyzibd-pbr-raw-v1"
PREP = {"min_visib": 0.1, "min_area": 20.0}
MODELS = {}  # part models per worker process


def read_ply(path):
    """Vertices (mm) and triangles of an ASCII PLY (the BOP models)."""
    lines = Path(path).read_text().splitlines()
    assert lines[1].startswith("format ascii"), f"{path}: only ASCII PLY is supported"
    nv = nf = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        elif line.startswith("element face"):
            nf = int(line.split()[-1])
        elif line == "end_header":
            body = i + 1
            break
    v = np.array([line.split()[:3] for line in lines[body:body + nv]], np.float64)
    f = np.array([line.split()[1:4] for line in lines[body + nv:body + nv + nf]], np.int64)
    return v, f


def project(v, K, R, t):
    x = v @ np.asarray(R, float).reshape(3, 3).T + np.asarray(t, float).reshape(3)
    return x[:, :2] / np.maximum(x[:, 2:], 1e-6) * [K[0], K[4]] + [K[2], K[5]]


def silhouette(model, K, R, t, shape):
    """Whole silhouette, all triangles in one fillPoly call (even-odd: overlaps may leave holes, the box is right)."""
    v, f = model
    tri = np.round(project(v, K, R, t)[f] * 16).astype(np.int32)  # 4 fractional bits (shift=4)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, list(tri), 1, cv2.LINE_8, shift=4)
    return m


def whole_mask(models_dir, oid, K, g, shape):
    """Whole silhouette without holes: every triangle filled on its own."""
    if oid not in MODELS:
        MODELS[oid] = read_ply(Path(models_dir) / f"obj_{oid:06d}.ply")
    v, f = MODELS[oid]
    m = np.zeros(shape, np.uint8)
    for tri in np.round(project(v, K, g["cam_R_m2c"], g["cam_t_m2c"])[f] * 16).astype(np.int32):
        cv2.fillConvexPoly(m, tri, 1, cv2.LINE_8, shift=4)
    return m


# ---------------------------------------------------------------- pack

def scene_dirs(paths):
    """render.py outputs: folders with scenes.jsonl, given directly or one level down."""
    out = []
    for p in map(Path, paths):
        if (p / "scenes.jsonl").exists():
            out.append(p)
        else:
            out += sorted(q.parent for q in p.glob("*/scenes.jsonl"))
    assert out, f"no scenes.jsonl in {paths}"
    return out


def chunk_job(job):
    """Write one output chunk (one part) from its scenes; return the frame records."""
    chunk, scenes, models_dir, out = job
    gt_out, info_out, cam_out, frames, files, models = {}, {}, {}, [], {}, {}
    tmp = out / "chunks" / f"{chunk}.chunk.tmp"
    im = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        def put(rel, data):
            z.writestr(f"train_pbr/{chunk}/{rel}", data)
            files[rel] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

        for pile, rec in enumerate(scenes):
            src = Path(rec["dir"]) / "xyzibd" / "train_pbr" / rec["chunk"]
            gt = json.loads((src / "scene_gt.json").read_text())
            info = json.loads((src / "scene_gt_info.json").read_text())
            cams = json.loads((src / "scene_camera.json").read_text())
            for view, k in enumerate(sorted(gt, key=int)):
                files.clear()
                kk = int(k)
                img = cv2.imread(str(src / "rgb" / f"{kk:06d}.png"), cv2.IMREAD_GRAYSCALE)
                put(f"gray/{im:06d}.png", cv2.imencode(".png", img)[1].tobytes())
                put(f"depth/{im:06d}.png", (src / "depth" / f"{kk:06d}.png").read_bytes())
                K = cams[k]["cam_K"]
                new_info = []
                for j, (g, gi) in enumerate(zip(gt[k], info[k])):
                    put(f"mask_visib/{im:06d}_{j:06d}.png", (src / "mask_visib" / f"{kk:06d}_{j:06d}.png").read_bytes())
                    oid = g["obj_id"]
                    if oid not in models:
                        models[oid] = read_ply(Path(models_dir) / f"obj_{oid:06d}.ply")
                    sil = silhouette(models[oid], K, g["cam_R_m2c"], g["cam_t_m2c"], img.shape)
                    n_all = int(sil.sum())
                    new_info.append({**gi, "bbox_obj": [int(v) for v in cv2.boundingRect(sil)] if n_all
                                     else [-1, -1, 0, 0], "px_count_all": n_all,
                                     "visib_fract": min(1.0, gi["px_count_visib"] / n_all) if n_all else 0.0})
                gt_out[str(im)], info_out[str(im)], cam_out[str(im)] = gt[k], new_info, cams[k]
                frames.append({"chunk": chunk, "im": im, "pile": pile, "split": rec["split"], "scene": rec["scene"],
                               "seed": rec["seed"], "view": view, "files": dict(files)})
                im += 1
        for name, d in (("scene_gt", gt_out), ("scene_gt_info", info_out), ("scene_camera", cam_out)):
            z.writestr(f"train_pbr/{chunk}/{name}.json", json.dumps(d))
    tmp.replace(out / "chunks" / f"{chunk}.chunk")
    return chunk, frames


def pack(args):
    out = Path(args.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    prev = json.loads((Path(args.merge) / "manifest.json").read_text()) if args.merge else None
    batch = 1 + max(int(f["chunk"][3:]) for f in prev["frames"]) if prev else 0

    def key(r):
        return r.get("seed", 0), r["scene"]

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    recs, seen, config = [], {}, None
    done_before = {key(s) for s in prev.get("scenes", [])} if prev else set()
    for d in scene_dirs(args.renders):
        if (d / "render_config.yaml").exists():
            c = (d / "render_config.yaml").read_text()
            assert config is None or c == config, f"{d} was rendered with another render config than the folders before"
            config = c
        for line in (d / "scenes.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r.get("chunk"):
                continue  # every part left the bin, or rendered in an earlier session
            r["seed"] = r.get("seed", 0)
            if key(r) in seen or key(r) in done_before:
                print(f"scene {r['scene']} of seed {r['seed']} is in {seen.get(key(r), args.merge)} and {d}: "
                      "keeping the first")
                continue
            seen[key(r)] = d
            recs.append({**r, "split": r.get("split", "train"), "dir": str(d)})
    by_part = defaultdict(list)
    for r in sorted(recs, key=key):
        by_part[r["part"]].append(r)
    jobs = [(f"{pid:03d}{batch:03d}", scenes, args.models, out) for pid, scenes in sorted(by_part.items())]
    print(f"{len(recs)} scenes of {len(by_part)} parts from {len(set(seen.values()))} render folders -> batch {batch}")

    frames, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for chunk, fr in ex.map(chunk_job, jobs):
            frames += fr
            n_val = sum(f["split"] == "val" for f in fr)
            print(f"  chunk {chunk}: {len(fr) - n_val} train + {n_val} val frames, "
                  f"{(out / 'chunks' / f'{chunk}.chunk').stat().st_size / 1e6:.0f} MB  [{time.time() - t0:.0f} s]",
                  flush=True)
    scenes = [{k: v for k, v in r.items() if k != "dir"} | {"out_chunk": f"{r['part']:03d}{batch:03d}"} for r in recs]
    if prev:
        for p in sorted((Path(args.merge) / "chunks").glob("*.chunk")):
            dst = out / "chunks" / p.name
            assert not dst.exists() or p.resolve() == dst.resolve(), f"{dst} exists in both sets"
            if not dst.exists():
                dst.write_bytes(p.read_bytes())
        frames = prev["frames"] + frames
        scenes = prev.get("scenes", []) + scenes
        prev_config = (Path(args.merge) / "render_config.yaml").read_text()
        assert config is None or config == prev_config, f"the new renders used another render config than {args.merge}"
        config = prev_config
    if config:
        (out / "render_config.yaml").write_text(config)
    manifest = {"format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": {"kind": "own renders (render/render.py)", "render_config_sha256": sha(config or ""),
                           "batches": sorted({int(f["chunk"][3:]) for f in frames}),
                           "seeds": sorted({s.get("seed", 0) for s in scenes})},
                "scenes": scenes, "frames": frames}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n = defaultdict(int)
    for f in frames:
        n[f["split"]] += 1
    size = sum(p.stat().st_size for p in (out / "chunks").glob("*.chunk"))
    print(f"done: {n['train']} train + {n['val']} val frames, {len(list((out / 'chunks').glob('*.chunk')))} chunks, "
          f"{size / 1e9:.2f} GB in {out}")


# ---------------------------------------------------------------- build

class Source:
    """One BOP scene folder, inside a .chunk zip or a plain folder (real val), with camera suffix."""

    def __init__(self, path, scene, cam="", prefix="train_pbr"):
        self.path, self.scene, self.sfx = Path(path), scene, f"_{cam}" if cam else ""
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self.prefix = f"{prefix}/{scene}" if prefix else scene

    def read(self, rel):
        if self.zip:
            return self.zip.read(f"{self.prefix}/{rel}")
        return (self.path / rel).read_bytes()

    def exists(self, rel):
        if self.zip:
            return f"{self.prefix}/{rel}" in self.zip.NameToInfo
        return (self.path / rel).exists()

    def json(self, name):
        return json.loads(self.read(f"{name}{self.sfx}.json"))

    def image(self, im):
        for d in (f"gray{self.sfx}", f"rgb{self.sfx}"):
            for ext in (".png", ".jpg", ".tif"):
                rel = f"{d}/{im:06d}{ext}"
                if self.exists(rel):
                    return cv2.imdecode(np.frombuffer(self.read(rel), np.uint8), cv2.IMREAD_GRAYSCALE)
        raise FileNotFoundError(f"{self.path} {self.scene}: no image {im}")


def frame_job(job):
    """Convert one frame: write the gray image and the label file; return COCO annotations."""
    src_path, scene, cam, prefix, im, name, split, out, meta = job
    s = Source(src_path, scene, cam, prefix)
    gray = s.image(im)
    h, w = gray.shape
    render, amodal, min_visib = meta.get("render"), meta["amodal"], meta["min_visib"]
    sam_labels, labels_only = meta["sam_labels"] and render, meta["labels_only"]
    lines, anns, sam = [], [], []
    for k, (g, gi) in enumerate(zip(meta["gt"], meta["info"])):
        rel = f"mask_visib{s.sfx}/{im:06d}_{k:06d}.png"
        if not s.exists(rel):
            continue
        m = (cv2.imdecode(np.frombuffer(s.read(rel), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        px = int(m.sum())
        if px == 0 or g["obj_id"] not in OBJ_TO_CLS:
            continue
        vf = gi.get("visib_fract")
        vf = 1.0 if vf is None else float(vf)
        rle = mask_utils.encode(np.asfortranarray(m))
        rle["counts"] = rle["counts"].decode()
        box = list(cv2.boundingRect(m))
        whole = None
        if render or amodal:
            whole = whole_mask(meta["models"], g["obj_id"], meta["K"], g, m.shape)
        if render:  # visible px / whole px (real val keeps the dataset's own numbers)
            vf = min(1.0, px / max(int(whole.sum()), 1))
        if sam_labels:
            sam.append({"obj_id": g["obj_id"], "visib": round(vf, 4), "whole_box": list(cv2.boundingRect(whole)),
                        "whole_px": int(whole.sum()), "segmentation": rle})
        if amodal:
            box = [int(v) for v in gi.get("bbox_obj") or cv2.boundingRect(whole)]
        anns.append({"obj_id": g["obj_id"], "bbox": box, "area": px, "segmentation": rle,
                     "iscrowd": int(vf < min_visib)})
        if vf < min_visib:
            continue
        poly = mask_to_polygon(whole if amodal else m, PREP["min_area"])
        if poly is not None:
            poly = poly / np.array([w, h], np.float32)
            lines.append(f"{OBJ_TO_CLS[g['obj_id']]} " + " ".join(f"{v:.5f}" for v in poly.reshape(-1)))
    if sam_labels:
        (out / "sam" / split / f"{name}.json").write_text(json.dumps(sam))
    if not labels_only:
        (out / "gray" / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(str(out / "gray" / "images" / split / f"{name}.png"), gray)
    return name, split, h, w, anns


def jobs_for_raw(raw, out, limit):
    """Frame jobs of one raw set; frames of seed N > 0 are named s<N>_... and all go to train."""
    manifest = json.loads((Path(raw) / "manifest.json").read_text())
    by_chunk = {}
    for f in manifest["frames"]:
        by_chunk.setdefault(f["chunk"], []).append(f)
    counts = {"train": 0, "val_render": 0}
    jobs = []
    for chunk, recs in sorted(by_chunk.items()):
        path = Path(raw) / "chunks" / f"{chunk}.chunk"
        s = Source(path, chunk)
        gt, info, cam = s.json("scene_gt"), s.json("scene_gt_info"), s.json("scene_camera")
        for f in recs:
            seed = f.get("seed", 0)
            split = "train" if f["split"] == "train" or seed else "val_render"
            if limit and counts[split] >= limit:
                continue
            counts[split] += 1
            k = str(f["im"])
            name = (f"s{seed}_" if seed else "") + f"{chunk}_{f['im']:06d}"
            jobs.append((str(path), chunk, "", "train_pbr", f["im"], name, split, out,
                         {"gt": gt[k], "info": info[k], "K": cam[k]["cam_K"], "render": True}))
    rec = {"path": str(raw), "seeds": sorted({f.get("seed", 0) for f in manifest["frames"]}),
           "manifest_sha256": hashlib.sha256((Path(raw) / "manifest.json").read_bytes()).hexdigest(),
           "render_config_sha256": manifest.get("source", {}).get("render_config_sha256"), "frames": counts}
    return jobs, rec


SCENE_GT = re.compile(r"^(.*?)(\d{6})/scene_gt_xyz\.json$")


def real_scenes(val_dir):
    """(path, scene, prefix) of the real val scenes: a BOP val folder of scene folders, or a data/fetch_real.py
    output (real/val_*.chunk; scenes are found by their scene_gt_xyz.json wherever they sit in the zip)."""
    real = Path(val_dir) / "real"
    if not real.exists():
        return [(sd, sd.name, "") for sd in sorted(p for p in Path(val_dir).iterdir() if p.is_dir())]
    found = {}
    for p in sorted(real.glob("val_*.chunk")):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                m = SCENE_GT.match(n)
                if m:
                    found.setdefault(m.group(2), (p, m.group(2), m.group(1).rstrip("/")))
    return [found[k] for k in sorted(found)]


def jobs_for_real(val_dir, out, limit):
    jobs = []
    for path, scene, prefix in real_scenes(val_dir):
        s = Source(path, scene, "xyz", prefix)
        gt, info, cam = s.json("scene_gt"), s.json("scene_gt_info"), s.json("scene_camera")
        for k in sorted(gt, key=int):
            if limit and len(jobs) >= limit:
                break
            jobs.append((str(path), scene, "xyz", prefix, int(k), f"real{scene}_{int(k):06d}", "val_real", out,
                         {"gt": gt[k], "info": info[k], "K": cam[k]["cam_K"], "min_visib": PREP["min_visib"]}))
    return jobs


def build(args):
    assert args.sam_labels or not args.labels_only, "--labels-only needs --sam-labels"
    out = Path(args.out)
    splits = ["train", "val_render"] + (["val_real"] if args.real_val and not args.labels_only else [])
    for split in splits:
        if not args.labels_only:
            (out / "gray" / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "gray" / "labels" / split).mkdir(parents=True, exist_ok=True)
        if args.sam_labels and split != "val_real":
            (out / "sam" / split).mkdir(parents=True, exist_ok=True)
    jobs, raw_sets = [], []
    for raw in args.raw:
        j, rec = jobs_for_raw(raw, out, args.limit)
        for job in j:
            job[-1]["min_visib"] = args.min_visib
        jobs += j
        raw_sets.append(rec)
        print(f"{raw}: seeds {rec['seeds']}, frames {rec['frames']}")
    names = [j[5] for j in jobs]
    assert len(set(names)) == len(names), "two raw sets hold frames of the same seed and chunk (the same set twice?)"
    if len({r["render_config_sha256"] for r in raw_sets}) > 1:
        print("WARNING: the raw sets were rendered with different render configs")
    if args.real_val and not args.labels_only:
        jobs += jobs_for_real(args.real_val, out, args.limit)
    assert any(Path(args.models).glob("obj_*.ply")), f"no part models in {args.models}"
    for job in jobs:
        job[-1].update(models=args.models, amodal=args.amodal, sam_labels=args.sam_labels,
                       labels_only=args.labels_only)
    print(f"{len(jobs)} frames")
    coco = {s: {"images": [], "annotations": [], "categories": [{"id": o, "name": f"obj_{o:06d}"} for o in CLASSES]}
            for s in ("val_render", "val_real")}
    n = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (name, split, h, w, anns) in enumerate(ex.map(frame_job, jobs, chunksize=4)):
            n[split] = n.get(split, 0) + 1
            if split in coco:
                c = coco[split]
                iid = len(c["images"]) + 1
                c["images"].append({"id": iid, "file_name": f"{name}.png", "height": h, "width": w})
                for a in anns:
                    c["annotations"].append({"id": len(c["annotations"]) + 1, "image_id": iid,
                                             "category_id": a.pop("obj_id"), **a})
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)}")
    if not args.labels_only:
        for s, c in coco.items():
            if c["images"]:
                (out / f"coco_{s}.json").write_text(json.dumps(c))
        (out / "gray" / "data.yaml").write_text(yaml.safe_dump(
            {"path": ".", "train": "images/train", "val": "images/val_render", "names": NAMES}, sort_keys=False))
    (out / "prep.yaml").write_text(yaml.safe_dump(
        {"format": "xyzibd-prep-v1", "raw_sets": raw_sets,
         "settings": {**PREP, "min_visib": args.min_visib, "min_visib_real": PREP["min_visib"],
                      "labels": "amodal" if args.amodal else "visible", "sam_labels": args.sam_labels,
                      "labels_only": args.labels_only},
         "frames": n, "limit": args.limit}, sort_keys=False))
    print(f"done: {n} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="render/render.py outputs -> one raw set")
    p.add_argument("renders", nargs="+", help="render.py --out folders (or a folder holding them)")
    p.add_argument("--out", required=True)
    p.add_argument("--merge", help="an earlier raw set of the same seed: kept, the new scenes become the next batch")
    p.add_argument("--models", default=str(ROOT / "data/xyzibd/models"))
    p.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("build", help="raw sets + real val -> prepared set")
    b.add_argument("--raw", required=True, nargs="+", help="raw sets, one per render seed, seed 0 first")
    b.add_argument("--real-val", help="data/fetch_real.py output, or a BOP val folder of the XYZ camera")
    b.add_argument("--out", required=True)
    b.add_argument("--min-visib", type=float, default=0.4, help="render instances less visible get no label")
    b.add_argument("--amodal", action="store_true", help="whole-part labels and boxes (the detector set)")
    b.add_argument("--sam-labels", action="store_true", help="also write sam/<split>/<name>.json")
    b.add_argument("--labels-only", action="store_true", help="with --sam-labels: write only the SAM labels")
    b.add_argument("--models", default=str(ROOT / "data/xyzibd/models"))
    b.add_argument("--limit", type=int, default=0, help="at most this many frames per split (a quick look)")
    b.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    pack(args) if args.cmd == "pack" else build(args)


if __name__ == "__main__":
    main()
