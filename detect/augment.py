"""Training-time augmentation of the gray renders: GDRNPP's YOLOX recipe, plus its two-phase learning rate.

Ultralytics' own appearance steps (HSV, its hidden Albumentations step) are replaced by XyzAugment, which runs just
before the Format step, after Ultralytics' mosaic, mixup, affine and flip (so the labels already match the image):
strong gray-level augmentation while mosaic is on (phase 1), only a brightness gain after close_mosaic (phase 2),
when the affine step is switched off too, as in YOLOX's no-aug epochs. The LR stays flat after warmup, falls on a
cosine to lr_floor by epoch lr_anneal_end, then stays there.

XyzDetTrainer can also stop a run early and leave it resumable: with stop_hours set, the run stops after the first
epoch that ends past that many hours of training (this process's). weights/resume.pt, a copy of last.pt kept after
every epoch, still holds the optimizer and epoch (Ultralytics strips last.pt when a run ends); it is deleted once the
run has trained all its epochs.

The LR settings and stop_hours travel in the environment variable XYZ_AUG (JSON), because Ultralytics' multi-GPU workers
rebuild the trainer from its own arguments only and inherit the environment. Every process that builds a training set
prints one "[xyz-aug]" line, so the log shows the step is active on each GPU. This module stays separate from
detect/train.py because the multi-GPU workers import the trainer class by its module name.
"""
import json
import math
import os
import shutil
import time

import cv2
import numpy as np
from ultralytics.data.augment import Albumentations, Compose, RandomHSV
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, RANK

ENV = "XYZ_AUG"


def set_aug(cfg):
    os.environ[ENV] = json.dumps(cfg)


def get_aug():
    return json.loads(os.environ[ENV])


# GDRNPP's YOLOX colour augmentation: with probability 0.8 these run in random order, each with its own
# probability. imgaug / PIL-style ops written out for one gray channel (saturation is left out).
def _dropout(x, rng):  # CoarseDropout(p=0.2, size_percent=0.05)
    h, w = x.shape
    cells = rng.random((max(1, round(h * 0.05)), max(1, round(w * 0.05)))) < 0.2
    return np.where(cv2.resize(cells.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0, 0.0, x)


def _sharpness(x, rng):  # pillike.EnhanceSharpness(factor=(0, 50)): blend with PIL's SMOOTH filter
    k = np.array([[1, 1, 1], [1, 5, 1], [1, 1, 1]], np.float32) / 13
    smooth = cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REPLICATE)
    return smooth + rng.uniform(0, 50) * (x - smooth)


def _contrast(x, rng):  # pillike.EnhanceContrast(factor=(0.2, 50)) around the image mean
    m = float(int(x.mean() + 0.5))
    return m + rng.uniform(0.2, 50) * (x - m)


GDR_OPS = [  # (probability, op on float32 gray 0..255)
    (0.5, _dropout),
    (0.4, lambda x, rng: cv2.GaussianBlur(x, (0, 0), s) if (s := rng.uniform(0, 3)) >= 0.1 else x),
    (0.3, _sharpness),
    (0.3, _contrast),
    (0.5, lambda x, rng: x * rng.uniform(0.1, 6)),                     # EnhanceBrightness(0.1, 6)
    (0.5, lambda x, rng: x + rng.uniform(-25, 25)),                     # Add((-25, 25))
    (0.3, lambda x, rng: 255 - x if rng.random() < 0.2 else x),         # Invert(0.2)
    (0.5, lambda x, rng: x * rng.uniform(0.6, 1.4)),                    # Multiply((0.6, 1.4)), twice
    (0.5, lambda x, rng: x * rng.uniform(0.6, 1.4)),
    (0.1, lambda x, rng: x + rng.normal(0, 10, x.shape).astype(np.float32)),  # AdditiveGaussianNoise(scale=10)
    (0.5, lambda x, rng: 127.5 + rng.uniform(0.5, 2.2) * (x - 127.5)),  # LinearContrast((0.5, 2.2))
]


def gdr_appearance(g, phase, rng):
    """g: HxW uint8 gray -> augmented uint8. Phase 1 (mosaic on): TrainTransform's HSV value gain (+-50%), the
    config's HSV gain (+-40%), then the colour list above with probability 0.8. Phase 2 (after close_mosaic): only
    TrainTransform's +-50% gain, as in YOLOX's no-aug epochs. Values are clipped to 0..255 after every op, like
    uint8 images in imgaug and PIL."""
    x = np.clip(g.astype(np.float32) * rng.uniform(0.5, 1.5), 0, 255)
    if phase == 1:
        x = np.clip(x * rng.uniform(0.6, 1.4), 0, 255)
        if rng.random() < 0.8:
            for i in rng.permutation(len(GDR_OPS)):
                p, op = GDR_OPS[i]
                if rng.random() < p:
                    x = np.clip(op(x, rng), 0, 255).astype(np.float32)
    return np.round(x).astype(np.uint8)


def two_phase_lr(warmup, anneal_end, floor):
    """Per-epoch LR factor: 1 through warmup (Ultralytics ramps up to it), cosine down to floor by anneal_end, then
    floor. Mirrors GDRNPP's flat_and_anneal_lr_scheduler with the no-aug epochs left out of the schedule."""
    def lf(e):
        if e < warmup:
            return 1.0
        if e < anneal_end:
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1e-9, anneal_end - warmup)))
        return floor
    return lf


class XyzAugment:
    """The augmentation step, inserted just before Ultralytics' Format step of the training pipeline."""

    def __init__(self, phase=1):
        self.phase = phase  # 2 after close_mosaic
        self.rng = None

    def __call__(self, labels):
        if self.rng is None:  # one generator per dataloader worker, seeded from torch's per-worker seed
            import torch
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
            print(f"[xyz-aug] active in pid {os.getpid()} (rank {RANK}), phase {self.phase}", flush=True)
        g = gdr_appearance(labels["img"][:, :, 0], self.phase, self.rng)
        labels["img"] = np.ascontiguousarray(np.repeat(g[:, :, None], 3, axis=2))
        return labels


class XyzDataset(YOLODataset):
    """YOLODataset whose training pipeline swaps HSV / Albumentations for XyzAugment (also after a rebuild)."""

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if not self.augment:
            return t
        steps = [s for s in t.transforms if not isinstance(s, (Albumentations, RandomHSV))]
        steps.insert(len(steps) - 1, XyzAugment(getattr(self, "xyz_phase", 1)))  # last step is Format
        return Compose(steps)

    def close_mosaic(self, hyp):
        """YOLOX's no-aug epochs also drop the affine step (zoom, rotation, shear, shift), keeping flips."""
        self.xyz_phase = 2
        hyp.degrees = hyp.shear = hyp.scale = hyp.translate = hyp.perspective = 0.0
        super().close_mosaic(hyp)
        print(f"[xyz-aug] mosaic closed in pid {os.getpid()} (rank {RANK}): "
              f"{[type(s).__name__ for s in self.transforms.transforms]}", flush=True)


def training_set(ds, hyp):
    """Turn Ultralytics' training YOLODataset into an XyzDataset."""
    ds.__class__ = XyzDataset
    ds.transforms = ds.build_transforms(hyp=hyp)
    print(f"[xyz-aug] training set built in pid {os.getpid()} (rank {RANK}): "
          f"{[type(s).__name__ for s in ds.transforms.transforms]}", flush=True)
    return ds


class XyzDetTrainer(DetectionTrainer):
    def _setup_scheduler(self):
        from torch import optim
        cfg = get_aug()
        self.lf = two_phase_lr(self.args.warmup_epochs, cfg["lr_anneal_end"], cfg["lr_floor"])
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def save_model(self):
        """After each epoch's checkpoint (GPU 0 only): copy it to weights/resume.pt, then stop the run if stop_hours
        have passed and epochs remain (the stop is broadcast to the other GPUs before the next epoch)."""
        saved = super().save_model()
        if saved:
            shutil.copyfile(self.last, self.wdir / "resume.pt")
        hours = get_aug().get("stop_hours")
        if hours and self.epoch + 1 < self.epochs and time.time() - self.train_time_start > hours * 3600:
            self.stop = True
            LOGGER.info(f"[xyz-aug] stop_hours={hours} passed: stopping after epoch {self.epoch + 1} of "
                        f"{self.epochs}, resume from {self.wdir / 'resume.pt'}")
        return saved

    def final_eval(self):
        if RANK in {-1, 0} and self.epoch + 1 >= self.epochs:  # all epochs trained: nothing left to resume
            (self.wdir / "resume.pt").unlink(missing_ok=True)
        super().final_eval()

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        return training_set(ds, self.args) if mode == "train" else ds
