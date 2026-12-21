"""Train the YOLO whole-box detector on a prepared render set (configs/detector.yaml).

    python detect/train.py --data data/prep/gray/data.yaml --name detector
    python detect/train.py --data ... --name detector --resume runs/detect/detector/weights/resume.pt

With stop_hours the run stops after the first epoch past that many hours and keeps weights/resume.pt, so a long run
can span several sessions. The augmentation and LR schedule are in detect/augment.py.
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

# Before torch loads; the DDP workers inherit it. Less fragmentation near the T4 memory limit.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detect"))  # multi-GPU workers copy this sys.path, so they can import augment too


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="gray/data.yaml of a prepared set")
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/detector.yaml"))
    ap.add_argument("--project", default=str(ROOT / "runs/detect"), help="runs are written to <project>/<name>")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", default=None, help="resume.pt of a stopped run: continue it from its next epoch")
    for key in ("device", "batch", "epochs", "stop_hours"):
        ap.add_argument(f"--{key.replace('_', '-')}", default=None, help="override the config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, typ in (("device", str), ("batch", int), ("epochs", int), ("stop_hours", float)):
        if getattr(args, key) is not None:
            cfg[key] = typ(getattr(args, key))

    data = yaml.safe_load(Path(args.data).read_text())
    if not Path(data.get("path", ".")).is_absolute():  # Ultralytics would resolve it against the working folder
        data["path"] = str((Path(args.data).parent / data.get("path", ".")).resolve())
        args.data = str(Path(args.project) / f"{args.name}_data.yaml")
        Path(args.project).mkdir(parents=True, exist_ok=True)
        Path(args.data).write_text(yaml.safe_dump(data, sort_keys=False))

    from augment import XyzDetTrainer, set_aug
    from ultralytics import YOLO

    set_aug({"lr_anneal_end": cfg["lr_anneal_end"], "lr_floor": cfg["lr_floor"], "stop_hours": cfg.get("stop_hours")})
    if args.resume:  # Ultralytics restores args, optimizer, EMA and epoch from the checkpoint
        model = YOLO(args.resume)
        model.train(resume=args.resume, data=args.data, batch=cfg["batch"], device=cfg["device"],
                    workers=args.workers, save_period=cfg["save_period"], trainer=XyzDetTrainer)
    else:
        local = ROOT / "weights" / cfg["model"]
        model = YOLO(str(local) if local.exists() else cfg["model"])
        model.train(trainer=XyzDetTrainer, data=args.data, epochs=cfg["epochs"], imgsz=cfg["imgsz"],
                    batch=cfg["batch"], workers=args.workers, seed=0, deterministic=True, device=cfg["device"],
                    project=args.project, name=args.name, save_period=cfg["save_period"], exist_ok=True,
                    val=cfg["val"], mosaic=cfg["mosaic"], close_mosaic=cfg["close_mosaic"], scale=cfg["scale"],
                    translate=cfg["translate"], degrees=cfg["degrees"], shear=cfg["shear"], mixup=cfg["mixup"],
                    multi_scale=cfg["multi_scale"], perspective=0.0, flipud=0.0, fliplr=0.5, cutmix=0.0,
                    copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,  # XyzAugment does the gray-level augmentation
                    optimizer=cfg["optimizer"], lr0=cfg["lr0"], warmup_epochs=cfg["warmup_epochs"])
    wdir = model.trainer.save_dir / "weights"
    print(f"weights: {wdir}/last.pt")
    if (wdir / "resume.pt").exists():
        print(f"stopped early: continue with --resume {wdir}/resume.pt")


if __name__ == "__main__":
    main()
