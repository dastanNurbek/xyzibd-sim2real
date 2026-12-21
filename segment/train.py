"""Fine-tune SAM 2's mask decoder on the renders, prompted by whole-part boxes (configs/sam.yaml).

In the pipeline the whole-box detector finds each part and SAM 2 draws its visible mask from that box. Here the image
and prompt encoders stay frozen; the mask decoder and its quality head train (conv_s0/conv_s1 also stay frozen: SAM 2
applies them inside the encoder pass).

    python segment/train.py noise --weights detector.pt --set data/prep/gray --sam-labels data/sam_labels \
        --out box_noise.json
    torchrun --nproc_per_node=2 segment/train.py fit --set data/prep/gray --sam-labels data/sam_labels \
        --box-noise box_noise.json --real-coco data/prep/coco_val_real.json --out runs/sam

noise: runs the detector on the held-out renders, matches each part (at least min_visib visible) to the best
    same-class detection (box IoU >= 0.5, higher confidence first) and records each side's offset as a fraction of
    the true box's width or height: the prompt noise for fit.
fit:
- data: the detector's renders with labels from data/prepare.py build --sam-labels (visible mask, whole box,
  visibility); parts at least min_visib visible.
- prompt: the true whole box plus one measured row of detector offsets, drawn from parts of similar visibility.
- input: the original SAM 2 transform, 1440 x 1080 stretched to 1024 x 1024, x and y scaled separately.
- loss: 20 x focal + dice on the visible mask, + L1 between the quality head's predicted IoU and the true IoU.
- optimizer: AdamW, gradients clipped; images per update = GPUs x imgs_per_gpu x accum (2 x 1 x 8 = 16).
- schedule (optimizer updates): linear warm-up, cosine to lr_floor x lr at anneal_end epochs, then held.
- augmentation: the detector's gray-level augmentation (detect/augment.py), strong in the first half of the epochs and
  brightness only in the second, plus a horizontal flip of image, masks and boxes.
- selection: decoder_best.pt is the best epoch by mean mask IoU on val_limit held-out renders (fixed prompt noise).
  Real val (--real-coco) is only logged.
Writes decoder_best.pt, decoder_last.pt, decoder_ep<N>.pt, log.csv and recipe.json.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "detect")]
from augment import gdr_appearance  # noqa: E402
from common import CLASSES  # noqa: E402

SIZE = 1024                                   # SAM 2 input side
FEAT_SIZES = [(256, 256), (128, 128), (64, 64)]
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)  # RGB
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
VISIB_BINS = [0.0, 0.7, 0.95, 1.01]           # box noise is drawn from the part's visibility bin


def stretch(img):
    """Resize to 1024 x 1024 ignoring the aspect ratio, as SAM 2's own transform (bilinear, antialiased). Float BGR."""
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).numpy()


def to_tensor(img):
    """1024 x 1024 BGR input -> 1x3x1024x1024 float RGB (normalized on the model's device later)."""
    return torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)))[None].float()


@torch.no_grad()
def image_features(model, x):
    """SAM 2 image embedding (B, 256, 64, 64) and the two high-res feature maps of normalized B x 3 x 1024 x 1024."""
    backbone_out = model.forward_image(x)
    _, feats, _, _ = model._prepare_backbone_features(backbone_out)
    if model.directly_add_no_mem_embed:
        feats[-1] = feats[-1] + model.no_mem_embed
    feats = [f.permute(1, 2, 0).reshape(x.shape[0], -1, *s) for f, s in zip(feats, FEAT_SIZES)]
    return feats[-1], feats[:-1]


def decode(model, embed, high_res, boxes, decoder=None, img_idx=None):
    """Low-res mask logits (N, 1, 256, 256) and predicted IoU (N, 1) for xyxy boxes (N, 4) at input scale, single-mask
    output. decoder: the one to run (its DDP wrapper in training). Several images: img_idx (N,) maps box -> image."""
    pts = boxes.view(-1, 2, 2)
    lbl = torch.tensor([[2, 3]], dtype=torch.int32, device=boxes.device).expand(len(boxes), -1)
    sparse, dense = model.sam_prompt_encoder(points=(pts, lbl), boxes=None, masks=None)
    if img_idx is not None and embed.shape[0] > 1:  # one embedding per box
        embed, high_res, repeat = embed[img_idx], [h[img_idx] for h in high_res], False
    else:
        repeat = len(boxes) > 1
    masks, iou_pred, _, _ = (decoder or model.sam_mask_decoder)(
        image_embeddings=embed, image_pe=model.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense, multimask_output=False, repeat_image=repeat, high_res_features=high_res)
    return masks, iou_pred


def lr_factor(u, warm, anneal_end, floor):
    """LR factor of optimizer update u: linear warm-up to 1, cosine to floor by update anneal_end, then floor."""
    if u < warm:
        return (u + 1) / warm
    if u < anneal_end:
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (u - warm) / max(anneal_end - warm, 1)))
    return floor


class BoxNoise:
    """Adds one measured row of detector side offsets (fractions of the box's width / height), drawn from parts in the
    same visibility bin."""

    def __init__(self, path):
        o = np.array(json.loads(Path(path).read_text())["offsets"], np.float64)
        idx = np.clip(np.digitize(o[:, 4], VISIB_BINS) - 1, 0, len(VISIB_BINS) - 2)
        self.bins = [o[idx == b, :4] for b in range(len(VISIB_BINS) - 1)]
        self.all = o[:, :4]

    def describe(self):
        return f"measured detector offsets, {len(self.all)} rows, per visibility bin {[len(b) for b in self.bins]}"

    def __call__(self, box, visib, rng):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        b = self.bins[int(np.clip(np.digitize(visib, VISIB_BINS) - 1, 0, len(self.bins) - 1))]
        b = b if len(b) else self.all
        d = b[rng.integers(len(b))] * np.array([bw, bh, bw, bh])
        x1, y1, x2, y2 = x1 + d[0], y1 + d[1], x2 + d[2], y2 + d[3]
        x1, x2 = np.clip(sorted((x1, x2)), 0, SIZE)
        y1, y2 = np.clip(sorted((y1, y2)), 0, SIZE)
        return [float(x1), float(y1), float(max(x2, x1 + 2)), float(max(y2, y1 + 2))]


def instances(label_path, h, w, min_visib, min_area):
    """(visible mask at input scale, whole box xyxy at input scale, visibility) per usable part of a frame."""
    sx, sy = SIZE / w, SIZE / h
    out = []
    for a in json.loads(Path(label_path).read_text()):
        if a["visib"] < min_visib:
            continue
        m = cv2.resize(mask_utils.decode(a["segmentation"]), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        if np.count_nonzero(m) < min_area:
            continue
        x, y, bw, bh = a["whole_box"]
        out.append((m, [x * sx, y * sy, (x + bw) * sx, (y + bh) * sy], a["visib"]))
    return out


def read_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert g is not None, f"cannot read {path}"
    return g


class Frames(torch.utils.data.Dataset):
    """One training frame: augmented input image, up to k visible masks and their noisy whole boxes."""

    def __init__(self, images, labels, k, noise, min_visib, min_area, seed, flip):
        self.images, self.labels, self.k, self.noise = images, labels, k, noise
        self.min_visib, self.min_area, self.seed, self.flip = min_visib, min_area, seed, flip
        self.epoch, self.phase = 0, 1

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        g = gdr_appearance(read_gray(self.images[i]), self.phase, rng)
        h, w = g.shape
        x = stretch(cv2.merge([g, g, g]))
        inst = instances(self.labels[i], h, w, self.min_visib, self.min_area)
        if len(inst) > self.k:
            inst = [inst[j] for j in rng.choice(len(inst), self.k, replace=False)]
        ms, bs, vs = [m for m, _, _ in inst], [b for _, b, _ in inst], [v for _, _, v in inst]
        if self.flip and rng.random() < self.flip:  # before the noise, which is drawn per side of the flipped box
            x = x[:, ::-1].copy()
            ms = [np.ascontiguousarray(m[:, ::-1]) for m in ms]
            bs = [[SIZE - b[2], b[1], SIZE - b[0], b[3]] for b in bs]
        gt = np.stack(ms) if ms else np.zeros((0, SIZE, SIZE), np.uint8)
        boxes = [self.noise(b, v, rng) for b, v in zip(bs, vs)]
        return to_tensor(x)[0], torch.tensor(boxes, dtype=torch.float32).view(-1, 4), torch.from_numpy(gt)


def real_val_items(coco_path, image_dir, limit):
    """Real val frames to log: (image path, [(visible mask, whole box xyxy, visibility)]) at input scale, for limit
    frames spread evenly over the frames sorted by id. Real COCO files carry no visibility, so the noise bin uses the
    box IoU of the visible-mask box and the whole box."""
    c = json.loads(Path(coco_path).read_text())
    anns = {}
    for a in c["annotations"]:
        if not a.get("iscrowd", 0):
            anns.setdefault(a["image_id"], []).append(a)
    imgs = sorted((im for im in c["images"] if im["id"] in anns), key=lambda im: im["id"])
    if limit and limit < len(imgs):
        imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, limit).round().astype(int)]
    out = []
    for im in imgs:
        h, w = im["height"], im["width"]
        sx, sy = SIZE / w, SIZE / h
        inst = []
        for a in anns[im["id"]]:
            full = mask_utils.decode(a["segmentation"])
            vx, vy, vw, vh = cv2.boundingRect(full)
            x, y, bw, bh = a["bbox"]
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            ix = max(0, min(x2, vx + vw) - max(x1, vx))
            iy = max(0, min(y2, vy + vh) - max(y1, vy))
            cover = ix * iy / max((x2 - x1) * (y2 - y1) + vw * vh - ix * iy, 1e-9)
            m = cv2.resize(full, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            if m.sum() >= 20:
                inst.append((m, [x1 * sx, y1 * sy, x2 * sx, y2 * sy], min(1.0, cover)))
        out.append((Path(image_dir) / im["file_name"], inst))
    return out


def focal_loss(logits, t, alpha=0.25, gamma=2.0):
    """Sigmoid focal loss per mask, mean over pixels."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    pt = p * t + (1 - p) * (1 - t)
    loss = ce * (1 - pt) ** gamma
    loss = (alpha * t + (1 - alpha) * (1 - t)) * loss
    return loss.flatten(1).mean(1)


def dice_loss(logits, t):
    p = logits.sigmoid().flatten(1)
    t = t.flatten(1)
    return 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)


def loss_fn(logits, iou_pred, gt):
    """20 x focal + dice + L1(predicted IoU, true IoU of the thresholded mask), mean over the masks."""
    up = F.interpolate(logits.float(), (SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
    t = gt.float()
    with torch.no_grad():
        pm, tm = up > 0, t > 0
        iou_true = (pm & tm).flatten(1).sum(1).float() / (pm | tm).flatten(1).sum(1).float().clamp(min=1)
    focal, dice = focal_loss(up, t).mean(), dice_loss(up, t).mean()
    iou_term = F.l1_loss(iou_pred.float()[:, 0], iou_true)
    return 20 * focal + dice + iou_term, {"focal": focal.item(), "dice": dice.item(), "iou_loss": iou_term.item()}


@torch.no_grad()
def evaluate(model, frames, device, amp):
    """Held-out frames with fixed prompts: mean mask IoU, share with IoU >= 0.75, and the Pearson r of the quality
    head's predicted IoU with the true IoU."""
    model.sam_mask_decoder.train()  # single-mask token, as trained
    ious, preds = [], []
    for path, gts, boxes in frames:
        g = read_gray(path)
        x = ((to_tensor(stretch(cv2.merge([g, g, g]))).to(device) - MEAN.to(device)) / STD.to(device))
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            embed, hr = image_features(model, x)
            logits, iou_pred = decode(model, embed, hr, torch.tensor(boxes, dtype=torch.float32, device=device))
        up = F.interpolate(logits.float(), (SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0] > 0
        gt = torch.from_numpy(np.stack(gts)).to(device).bool()
        inter = (up & gt).flatten(1).sum(1).float()
        union = (up | gt).flatten(1).sum(1).float().clamp(min=1)
        ious += (inter / union).tolist()
        preds += iou_pred.float()[:, 0].tolist()
    if not ious:
        return {"val_iou": 0.0, "val_iou75": 0.0, "val_iou_r": 0.0}
    ious, preds = np.array(ious), np.array(preds)
    r = float(np.corrcoef(ious, preds)[0, 1]) if ious.std() > 0 and preds.std() > 0 else 0.0
    return {"val_iou": round(float(ious.mean()), 4), "val_iou75": round(float((ious >= 0.75).mean()), 4),
            "val_iou_r": round(r, 4)}


def fixed_val(items, noise, seed):
    """Held-out frames with their prompt boxes drawn once: (path, masks, boxes)."""
    rng, out = np.random.default_rng(seed), []
    for path, inst in items:
        if inst:
            out.append((path, [m for m, _, _ in inst], [noise(b, v, rng) for _, b, v in inst]))
    return out


# ---------------------------------------------------------------- noise

def iou_xyxy(a, b):
    """IoU of each box in a (N, 4) with each in b (M, 4), xyxy."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(gt_boxes, gt_cls, pred_boxes, pred_cls, pred_conf, thr=0.5):
    """Index of the matched detection per true box (-1 = missed); detections by falling confidence, each used once."""
    out = np.full(len(gt_boxes), -1)
    if not len(gt_boxes) or not len(pred_boxes):
        return out
    ious = iou_xyxy(pred_boxes, gt_boxes)
    ious[pred_cls[:, None] != gt_cls[None, :]] = 0
    for p in np.argsort(-pred_conf):
        free = np.where(out == -1)[0]
        if not len(free):
            break
        g = free[np.argmax(ious[p, free])]
        if ious[p, g] >= thr:
            out[g] = p
    return out


def measure_noise(args, cfg):
    from ultralytics import YOLO

    yolo = YOLO(args.weights)
    images, labels = Path(args.set) / "images" / "val_render", Path(args.sam_labels) / "sam" / "val_render"
    rows, n_gt, n_missed = [], 0, 0
    files = sorted(labels.glob("*.json"))
    assert files, f"no SAM labels in {labels}"
    for lp in files:
        inst = [a for a in json.loads(lp.read_text()) if a["visib"] >= cfg["min_visib"]]
        if not inst:
            continue
        g = read_gray(images / f"{lp.stem}.png")
        r = yolo.predict(cv2.merge([g, g, g]), imgsz=cfg["imgsz"], conf=cfg["conf"], device=args.device,
                         verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy()
        pc = np.array([CLASSES[c] for c in r.boxes.cls.cpu().numpy().astype(int)])
        gb = np.array([[x, y, x + w, y + h] for x, y, w, h in (a["whole_box"] for a in inst)], float)
        gc = np.array([a["obj_id"] for a in inst])
        m = match(gb, gc, pb, pc, r.boxes.conf.cpu().numpy())
        n_gt += len(inst)
        n_missed += int((m < 0).sum())
        hit = m >= 0
        gw, gh = gb[hit, 2] - gb[hit, 0], gb[hit, 3] - gb[hit, 1]
        off = (pb[m[hit]] - gb[hit]) / np.stack([gw, gh, gw, gh], 1)
        for o, a in zip(off, np.array(inst, dtype=object)[hit]):
            rows.append([*np.round(o, 5).tolist(), a["visib"]])
    o = np.array(rows)
    summary = {"frames": len(files), "parts": n_gt, "missed": n_missed, "matched": len(rows),
               "visib_bins": VISIB_BINS, "per_bin_count": np.histogram(o[:, 4], VISIB_BINS)[0].tolist(),
               "side_mean": np.round(o[:, :4].mean(0), 4).tolist(), "side_std": np.round(o[:, :4].std(0), 4).tolist(),
               "abs_side_p50_p90": np.round(np.percentile(np.abs(o[:, :4]), [50, 90]), 4).tolist()}
    Path(args.out).write_text(json.dumps({"summary": summary, "columns": ["left", "top", "right", "bottom", "visib"],
                                          "offsets": rows}))
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- fit

def fit(args, cfg):
    from ultralytics.models.sam.build import build_sam

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:  # torchrun: one process per GPU
        dist.init_process_group("gloo" if args.device == "cpu" else "nccl")
        device = torch.device("cpu" if args.device == "cpu" else f"cuda:{int(os.environ['LOCAL_RANK'])}")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    main_proc = rank == 0
    log_print = print if main_proc else (lambda *a, **k: None)

    def sync():
        if world > 1:
            dist.barrier()

    seed, epochs = cfg["seed"], cfg["epochs"]
    random.seed(seed)
    torch.manual_seed(seed)
    amp = device.type == "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not main_proc:
        sync()  # GPU 0 downloads the SAM weights first
    model = build_sam(cfg["sam"]).to(device).float()
    if main_proc:
        sync()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dec = model.sam_mask_decoder
    frozen = {id(p) for p in list(dec.conv_s0.parameters()) + list(dec.conv_s1.parameters())}
    params = [p for p in dec.parameters() if id(p) not in frozen]
    for p in params:
        p.requires_grad_(True)
    train_dec = dec
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        train_dec = DistributedDataParallel(dec, device_ids=[device.index] if device.type == "cuda" else None,
                                            find_unused_parameters=True)  # object-score head: no loss on it
    log_print(f"training {sum(p.numel() for p in params) / 1e6:.2f}M decoder parameters of "
              f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M on {world} process(es)")

    root, lab_dir = Path(args.set), Path(args.sam_labels) / "sam"
    noise = BoxNoise(args.box_noise)
    images = sorted((root / "images" / "train").glob("*.png"))[:args.limit or None]
    labels = [lab_dir / "train" / f"{p.stem}.json" for p in images]
    keep = [i for i, lp in enumerate(labels) if lp.exists()]
    log_print(f"{len(keep)} of {len(images)} training frames have labels")
    assert keep, "no training labels found"
    images, labels = [images[i] for i in keep], [labels[i] for i in keep]
    data = Frames(images, labels, cfg["boxes_per_image"], noise, cfg["min_visib"], cfg["min_area"], seed, cfg["hflip"])
    sampler = (torch.utils.data.DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True, seed=seed)
               if world > 1 else None)
    loader = torch.utils.data.DataLoader(data, batch_size=cfg["imgs_per_gpu"], shuffle=sampler is None,
                                         sampler=sampler, num_workers=cfg["workers"], persistent_workers=False,
                                         collate_fn=list)
    accum = cfg["accum"]
    updates_per_epoch = math.ceil(len(loader) / accum)  # the same on every GPU (DistributedSampler pads)
    warm = max(1, math.ceil(cfg["warmup_frac"] * epochs * updates_per_epoch))
    anneal_end = round(cfg["anneal_end"] * updates_per_epoch)
    phase1_epochs = max(1, epochs // 2)
    val, real = [], []
    if main_proc:  # only GPU 0 scores the held-out frames
        items = []
        for p in sorted((root / "images" / "val_render").glob("*.png"))[:cfg["val_limit"] or None]:
            lp = lab_dir / "val_render" / f"{p.stem}.json"
            if lp.exists():
                h, w = read_gray(p).shape
                items.append((p, instances(lp, h, w, cfg["min_visib"], 20)))
        val = fixed_val(items, noise, seed)
        if args.real_coco:
            real = fixed_val(real_val_items(args.real_coco, root / "images" / "val_real", cfg["real_val_limit"]),
                             noise, seed)
        derived = {"noise": noise.describe(), "train_frames": len(images), "processes": world,
                   "images_per_update": world * cfg["imgs_per_gpu"] * accum, "updates_per_epoch": updates_per_epoch,
                   "total_updates": epochs * updates_per_epoch, "warmup_updates": warm,
                   "anneal_end_update": anneal_end, "aug_phase1_epochs": phase1_epochs,
                   "real_val_frames": len(real), "real_val_parts": sum(len(b) for _, _, b in real)}
        log_print(f"{len(images)} training frames, {len(val)} held-out render frames, {len(real)} real val frames; "
                  f"{derived}")
        (out / "recipe.json").write_text(json.dumps({**cfg, **vars(args), **derived}, indent=1))

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: lr_factor(u, warm, anneal_end, cfg["lr_floor"]))
    scaler = torch.amp.GradScaler(enabled=amp)
    mean, std = MEAN.to(device), STD.to(device)

    def score():
        v = evaluate(model, val, device, amp)
        if real:
            v.update({k.replace("val_", "real_"): x for k, x in evaluate(model, real, device, amp).items()})
        return v

    log, best = [], 0.0
    if main_proc:
        log = [{"epoch": 0, "phase": "", "lr": "", "train_loss": "", "focal": "", "dice": "", "iou_loss": "",
                **score(), "minutes": 0.0}]
        print(f"epoch 0 (untuned): {log[0]}", flush=True)
        best = log[0]["val_iou"]
        torch.save(dec.state_dict(), out / "decoder_untuned.pt")
    sync()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        data.epoch = epoch
        data.phase = 1 if epoch <= phase1_epochs else 2
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_dec.train()
        total, n, parts = 0.0, 0, {}
        opt.zero_grad(set_to_none=True)
        n_valid = 0  # images with parts in the current update (this process)
        for step, batch in enumerate(loader):
            last = (step + 1) % accum == 0 or step + 1 == len(loader)
            xs, bxs, idx, gts, sizes, valid = [], [], [], [], [], []
            for j, (x, boxes, gt) in enumerate(batch):
                if len(boxes) == 0:  # no usable part: a dummy box with zero weight keeps the GPUs in step
                    boxes, gt = torch.tensor([[0.0, 0.0, 16.0, 16.0]]), torch.zeros(1, SIZE, SIZE, dtype=torch.uint8)
                xs.append(x)
                bxs.append(boxes)
                gts.append(gt)
                idx += [j] * len(boxes)
                sizes.append(len(boxes))
                valid.append(len(batch[j][1]) > 0)
            x = (torch.stack(xs).to(device) - mean) / std
            boxes, gt = torch.cat(bxs).to(device), torch.cat(gts).to(device)
            idx = torch.tensor(idx, device=device)
            ctx = train_dec.no_sync() if (world > 1 and not last) else contextlib.nullcontext()
            with ctx:
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    embed, hr = image_features(model, x)
                    logits, iou_pred = decode(model, embed, hr, boxes, train_dec, idx)
                loss, k0 = 0.0, 0  # sum over images of each image's mean loss; divided by the image count below
                for k, ok in zip(sizes, valid):
                    li, terms = loss_fn(logits[k0:k0 + k], iou_pred[k0:k0 + k], gt[k0:k0 + k])
                    k0 += k
                    if ok:
                        loss = loss + li
                        total, n = total + li.item(), n + 1
                        for t, v in terms.items():
                            parts[t] = parts.get(t, 0.0) + v
                    else:
                        loss = loss + 0.0 * li  # keeps every decoder output in the graph (DDP)
                n_valid += sum(valid)
                scaler.scale(loss).backward()
            if last:
                cnt = torch.tensor(float(n_valid), device=device)
                if world > 1:
                    dist.all_reduce(cnt)  # DDP averaged the gradient sums over GPUs: x world / images = mean
                factor = world / max(float(cnt), 1.0)
                for p_ in params:
                    if p_.grad is not None:
                        p_.grad.mul_(factor)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg["clip_grad"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_valid = 0
            if (step + 1) % 100 == 0 and n:
                log_print(f"  epoch {epoch} step {step + 1}/{len(loader)} loss {total / n:.4f} "
                          + " ".join(f"{k} {v / n:.4f}" for k, v in parts.items())
                          + f" lr {opt.param_groups[0]['lr']:.2e} {(time.time() - t0) / 60:.1f} min", flush=True)
        if main_proc:
            v = score()
            log.append({"epoch": epoch, "phase": data.phase, "lr": f"{opt.param_groups[0]['lr']:.3e}",
                        "train_loss": round(total / max(n, 1), 4),
                        **{k: round(parts[k] / max(n, 1), 4) if k in parts else "" for k in ("focal", "dice", "iou_loss")},
                        **v, "minutes": round((time.time() - t0) / 60, 1)})
            print(f"epoch {epoch}: {log[-1]}", flush=True)
            torch.save(dec.state_dict(), out / "decoder_last.pt")
            torch.save(dec.state_dict(), out / f"decoder_ep{epoch}.pt")
            if v["val_iou"] > best:
                best = v["val_iou"]
                torch.save(dec.state_dict(), out / "decoder_best.pt")
            with open(out / "log.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(log[0]))
                w.writeheader()
                w.writerows(log)
        sync()
    if main_proc:
        if not (out / "decoder_best.pt").exists():
            print("no epoch beat the untuned decoder on held-out renders; decoder_best.pt = untuned")
            torch.save(torch.load(out / "decoder_untuned.pt"), out / "decoder_best.pt")
        print(f"best held-out render mask IoU {best:.4f}; weights in {out}")
    if world > 1:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("noise", "fit"):
        p = sub.add_parser(name)
        p.add_argument("--set", required=True, help="prepared gray folder with images/{train,val_render,val_real}")
        p.add_argument("--sam-labels", required=True, help="data/prepare.py build --sam-labels output")
        p.add_argument("--out", required=True)
        p.add_argument("--config", default=str(ROOT / "configs/sam.yaml"))
        p.add_argument("--device", default="0")
    sub.choices["noise"].add_argument("--weights", required=True, help="detector weights")
    f = sub.choices["fit"]
    f.add_argument("--box-noise", required=True, help="the noise command's output")
    f.add_argument("--real-coco", help="coco_val_real.json of the --amodal prepared set: log real val mask IoU")
    f.add_argument("--epochs", type=int, help="override the config")
    f.add_argument("--limit", type=int, default=0, help="first N training frames only (smoke test)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.cmd == "noise":
        measure_noise(args, cfg["box_noise"])
    else:
        cfg = cfg["fit"]
        if args.epochs:
            cfg["epochs"] = args.epochs
        fit(args, cfg)


if __name__ == "__main__":
    main()
