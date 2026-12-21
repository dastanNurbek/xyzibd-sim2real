"""Part classes and the YOLO label polygon, shared by data/prepare.py and evaluation.

YOLO class i is part CLASSES[i]. The detector trains on boxes, but the labels are polygons: Ultralytics rebuilds each
box from its warped polygon after mosaic / rotation / shear, which gives tight boxes.
"""
import cv2
import numpy as np

CLASSES = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]  # the 15 XYZ-IBD parts; keep this order
OBJ_TO_CLS = {o: i for i, o in enumerate(CLASSES)}
NAMES = {i: f"obj_{o:06d}" for i, o in enumerate(CLASSES)}


def mask_to_polygon(m, min_area):
    """One polygon per instance mask. Holes stay holes: each is joined to its outer contour by a zero-width cut, so
    cv2.fillPoly (Ultralytics' rasteriser) leaves it empty. Split visible masks are joined as Ultralytics does it."""
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    hier = hier[0]
    pieces = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or cv2.contourArea(c) < min_area or len(c) < 3:
            continue  # holes are handled with their outer contour
        outer = c.reshape(-1, 2)
        j = hier[i][2]  # first hole, then its siblings
        while j != -1:
            hole = cnts[j].reshape(-1, 2)
            if cv2.contourArea(cnts[j]) >= min_area and len(hole) >= 3:
                d = ((outer[:, None, :].astype(np.float32) - hole[None].astype(np.float32)) ** 2).sum(-1)
                a, b = np.unravel_index(np.argmin(d), d.shape)
                outer = np.concatenate([outer[:a + 1], hole[b:], hole[:b + 1], outer[a:]])
            j = hier[j][0]
        pieces.append(outer)
    if not pieces:
        return None
    if len(pieces) == 1:
        return pieces[0].astype(np.float32)
    from ultralytics.data.converter import merge_multi_segment
    return np.concatenate(merge_multi_segment([p.reshape(-1).tolist() for p in pieces]), 0).astype(np.float32)


def split_frames(data, split, frames_arg=None):
    """(split folder, [(scene, im)]) of a BOP dataset folder: test = the frames of test_targets_bop24.json, val = every
    real val frame. frames_arg ("scene:im,..." or a file with one per line) picks frames inside the split."""
    import json
    import re
    import sys
    from pathlib import Path

    data = Path(data)
    split_dir = data / split
    if split == "test":
        targets = json.loads((data / "test_targets_bop24.json").read_text())
        frames = sorted({(t["scene_id"], t["im_id"]) for t in targets})
    else:
        frames = []
        for scene in sorted(p for p in split_dir.iterdir() if p.is_dir() and p.name.isdigit()):
            frames += [(int(scene.name), int(k)) for k in
                       sorted(json.loads((scene / "scene_camera_xyz.json").read_text()), key=int)]
    if frames_arg:
        is_list = re.fullmatch(r"[\d:,\s]+", frames_arg)
        text = frames_arg.replace(",", "\n") if is_list else Path(frames_arg).read_text()
        want = [tuple(int(v) for v in line.split(":")) for line in text.split() if line.strip()]
        missing = set(want) - set(frames)
        if missing:
            sys.exit(f"frames not in split {split}: {sorted(missing)[:5]}")
        frames = want
    return split_dir, frames
