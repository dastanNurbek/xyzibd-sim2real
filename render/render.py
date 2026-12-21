import blenderproc as bproc  # noqa: I001  (must be the first import)

"""Synthetic bin-picking frames of XYZ-IBD in BOP format (BlenderProc), driven by configs/render.yaml.

Each scene: one of the four real bins (render/bins.py) on a crate grid, N instances of ONE part dropped with physics,
then several views with the XYZ camera intrinsics (1440 x 1080). Images are converted to gray like the real sensor,
then vignetted, blurred and given sensor noise; depth is written with depth_scale 0.1 like the real data; visible
masks come from Blender's instance pass.

    blenderproc run render/render.py --out renders/test --end-scene 2 --views 2

The config's schedule fixes the scene plan (which part in which scene; the last scene of each part is render val).
A scene's random seed depends only on its index and --seed, so a scene comes out the same whoever renders it, and
another --seed renders the same plan as other scenes (more data). Re-running with the same --out skips the scenes
already in <out>/scenes.jsonl. Several processes share the plan through --claim-dir (each takes the next unclaimed
scene, the most expensive first); each writes its own --out, and data/prepare.py pack merges them.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bins  # noqa: E402
from materials import PartMaterial, centre, draw as rand  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARTS = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
BSDF_INPUTS = {"gray": "Base Color", "roughness": "Roughness", "specular": "Specular IOR Level",
               "metallic": "Metallic"}


def axis_rot(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def scene_align(align, rng):
    """physics.drop_align for this scene: with a p key only in that share of scenes, else always. An axis list picks
    one axis per aligned scene."""
    if not align:
        return align
    if "p" in align and rng.uniform() >= align["p"]:
        return None
    if isinstance(align.get("axis"), list):
        align = {**align, "axis": str(rng.choice(align["axis"]))}
    return align


def rot_between(a, b):
    """A rotation taking unit vector a to unit vector b."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        return axis_rot(p / np.linalg.norm(p), np.pi)
    return axis_rot(v / np.linalg.norm(v), np.arctan2(np.linalg.norm(v), c))


def bundle_poses(objs, sample_pose, bundle, axis, along_m, across_m, rng):
    """physics.drop_bundle: the parts side by side across the bin axis and in layers, gap_m apart, centred in the bin,
    the bottom layer height_m above the floor, each shifted along the bin axis by up to offset_m."""
    import mathutils
    boxes = []
    for o in objs:
        sample_pose(o)  # orientation (the location is replaced below)
        rot = np.array(mathutils.Euler(o.get_rotation_euler()).to_matrix())
        c = (np.array([v.co for v in o.blender_obj.data.vertices]) * np.array(o.get_scale())) @ rot.T
        boxes.append((c.min(0), c.max(0)))
    a = {"x": 0, "y": 1}[axis]
    b = 1 - a
    gap = bundle.get("gap_m", 0.003)
    w = max(hi[b] - lo[b] for lo, hi in boxes) + gap
    h = max(hi[2] - lo[2] for lo, hi in boxes) + gap
    n = len(objs)
    per_row = int(min(max(1, np.floor(0.9 * across_m / w)), max(1, np.ceil(np.sqrt(n * h / w)))))
    z0 = rng.uniform(*bundle.get("height_m", [0.01, 0.03]))
    room = max(0.0, (along_m - max(hi[a] - lo[a] for lo, hi in boxes)) / 2 - 0.01)
    offset = min(rng.uniform(*bundle.get("offset_m", [0.0, 0.0])), room)
    for i, (o, (lo, hi)) in enumerate(zip(objs, boxes)):
        row, col = divmod(i, per_row)
        in_row = min(per_row, n - row * per_row)
        loc = np.zeros(3)
        loc[b] = (col - (in_row - 1) / 2) * w - (lo[b] + hi[b]) / 2
        loc[a] = -(lo[a] + hi[a]) / 2 + rng.uniform(-offset, offset)
        loc[2] = z0 + row * h - lo[2]
        o.set_location(loc.tolist())


def part_settings(cfg, pid):
    s = dict(cfg.get("part_defaults", {}))
    s.update((cfg.get("per_part") or {}).get(pid, {}))
    s["cam_distance_m"] = cfg["camera"]["distance_m"]
    return s


def scene_plan(cfg, parts):
    """[(part, split)] per global scene index from the schedule block. Scenes per part = frames / views; the order
    interleaves the parts (smooth weighted round robin); the last val_scenes_per_part scenes of each part are val."""
    sc = cfg["schedule"]
    views = cfg["camera"]["views_per_scene"]
    fixed = {int(k): v for k, v in (sc.get("frames_per_part") or {}).items()}
    rest = [p for p in parts if p not in fixed]
    left = (sc["total_frames"] - sum(fixed[p] for p in parts if p in fixed)) / views
    n = {p: max(1, round(fixed[p] / views)) for p in parts if p in fixed}
    for i, p in enumerate(rest):
        n[p] = int(left // len(rest)) + (i < round(left) - len(rest) * int(left // len(rest)))
    n = {p: v for p, v in n.items() if v > 0}
    parts = [p for p in parts if p in n]
    total, credit, order = sum(n.values()), {p: 0.0 for p in parts}, []
    for _ in range(total):
        for p in parts:
            credit[p] += n[p]
        p = max(parts, key=lambda q: credit[q])
        credit[p] -= total
        order.append(p)
    n_val = sc.get("val_scenes_per_part", 1)
    val = {i for p in parts for i in [j for j, q in enumerate(order) if q == p][-n_val:]} if n_val else set()
    return [(p, "val" if i in val else "train") for i, p in enumerate(order)]


def camera_light_keys(light, rng, cl, cam2world, frame):
    """Keyframe the camera light for one view: offset in the camera frame (x right, y up, z backwards)."""
    off = np.array([rand(rng, v) for v in cl.get("offset_m", [0, 0, 0])])
    light.set_location(cam2world[:3, :3] @ off + cam2world[:3, 3], frame=frame)
    light.set_energy(rand(rng, cl["energy_w"]), frame=frame)


def set_bsdf(mat, mcfg, rng):
    bsdf = mat.get_the_one_node_with_type("BsdfPrincipled")
    for key, socket in BSDF_INPUTS.items():
        if key in mcfg:
            v = rand(rng, mcfg[key])
            bsdf.inputs[socket].default_value = [v, v, v, 1.0] if key == "gray" else v


def set_material(obj, mat):
    if obj.get_materials():
        obj.replace_materials(mat)
    else:
        obj.add_material(mat)


def passive(obj, friction):
    obj.enable_rigidbody(active=False, collision_shape="BOX", friction=friction)


def build_bin(mcfg, material, rng, phys, glossy_bounces, allowed=None):
    """A bin of a type drawn by weight (or from the part's allowed types), its size varied per scene, held up by five
    invisible collider boxes. Returns the objects, the size inside the rim, the type, the floor offset and whether
    it was drawn glossy (then rendered with more glossy bounces)."""
    import bpy

    names = [n for n in mcfg["types"] if not allowed or n in allowed]
    w = np.array([mcfg["types"][n].get("weight", 1.0) for n in names], float)
    name = names[int(rng.choice(len(names), p=w / w.sum()))]
    tcfg = mcfg["types"][name]
    over, geo = bins.sample_bin(name, tcfg, rng)
    me = bins.build_bin_mesh(name, over)
    obj = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj = bproc.types.MeshObject(obj)
    obj.set_shading_mode("auto", 35)
    gcfg = {**(mcfg.get("glossy") or {}), **(tcfg.get("glossy") or {})}
    glossy, mat_cfg = bins.glossy_material(tcfg.get("material", {}), gcfg, rng)
    material.set(mat_cfg, rng, mcfg.get("wild"))
    bpy.context.scene.cycles.glossy_bounces = glossy_bounces[int(glossy)]
    set_material(obj, bproc.types.Material(material.material()))
    objs = [obj]
    for cname, c, size, rot in bins.collider_boxes(geo["L"], geo["W"], geo["H"], geo["draft"]):
        o = bproc.object.create_primitive("CUBE", scale=[v / 2 for v in size], location=c, rotation=rot)
        o.set_name(f"bin_collider_{cname}")
        o.blender_obj.hide_render = True
        passive(o, phys["floor_friction"] if cname == "floor" else phys["wall_friction"])
        objs.append(o)
    return objs, (geo["L"], geo["W"], geo["H"]), name, -geo["bottom"], glossy


def build_crate_background(cg, W, L, z_top, rng, mat_names):
    """The crate grid under the bin with grays drawn for this scene (deeper layers darker). Materials are looked up
    by name: references kept across scenes go stale."""
    import bpy
    layers, patterns = bins.crate_layers(cg, W, L, z_top, rng)
    gray, rough = rand(rng, cg.get("gray", [0.3, 0.6])), cg.get("roughness", [0.4, 0.8])
    depth_f = rand(rng, cg.get("layer_darken", [0.6, 0.9]))
    back_f = (cg.get("pallet") or {}).get("back_factor", [0.02, 0.1]) if patterns == ["pallet"] \
        else cg.get("back_factor", [0.1, 0.3])
    mats = {}
    for key in layers:
        m = bproc.types.Material(bpy.data.materials[mat_names[key]])
        if key.startswith("layer"):
            g = gray * depth_f ** int(key[5:])
        else:
            g = gray * rand(rng, back_f if key == "back" else cg.get("plate_factor", [1.3, 1.8]))
        set_bsdf(m, {"gray": min(1.0, g), "roughness": rough}, rng)
        mats[key] = m.blender_obj
    return [bproc.types.MeshObject(o) for o in bins.build_crate_grid(layers, mats)], patterns


def build_drop_guides(W, L, H, top):
    """Walls from the rim up to the drop height so falling parts end up in the bin; deleted after the physics step."""
    h = top - H
    objs = []
    for sc, loc in [([W / 2, 0.005, h / 2], [0, -L / 2 - 0.005, H + h / 2]),
                    ([W / 2, 0.005, h / 2], [0, L / 2 + 0.005, H + h / 2]),
                    ([0.005, L / 2, h / 2], [-W / 2 - 0.005, 0, H + h / 2]),
                    ([0.005, L / 2, h / 2], [W / 2 + 0.005, 0, H + h / 2])]:
        o = bproc.object.create_primitive("CUBE", scale=sc, location=loc)
        passive(o, 0.0)
        objs.append(o)
    return objs


def load_part_templates(models_dir, parts, shading):
    templates = {}
    for pid in parts:
        obj = bproc.loader.load_obj(str(models_dir / f"obj_{pid:06d}.ply"))[0]
        obj.set_scale([0.001, 0.001, 0.001])  # BOP models are in mm
        obj.persist_transformation_into_mesh()
        if shading:
            obj.set_shading_mode(shading)
        obj.set_cp("category_id", pid)
        obj.set_cp("bop_dataset_name", "xyzibd")
        obj.set_name(f"template_{pid}")
        obj.hide(True)
        obj.set_location([0, 0, -10])
        templates[pid] = obj
    return templates


def make_collision_proxy(template, pid, max_verts):
    """A light mesh for the physics step only: the part's convex hull cut down to max_verts points (farthest point
    sampling), with the collision margin grown by the largest gap to the full hull, so the shape is never smaller
    than the part. Returns (mesh name, extra margin, vertex count); the mesh is looked up by name later."""
    import bmesh
    import bpy

    def hull(points):
        bm = bmesh.new()
        for p in points:
            bm.verts.new(p)
        res = bmesh.ops.convex_hull(bm, input=bm.verts, use_existing_faces=False)
        bmesh.ops.delete(bm, geom=list(set(res["geom_interior"]) | set(res["geom_unused"])), context="VERTS")
        return bm

    bm = hull([v.co.copy() for v in template.get_mesh().vertices])
    pts = np.array([v.co for v in bm.verts])
    extra = 0.0
    if len(pts) > max_verts:
        bm.free()
        chosen, dist = [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))], None
        for _ in range(max_verts - 1):
            d = np.linalg.norm(pts - pts[chosen[-1]], axis=1)
            dist = d if dist is None else np.minimum(dist, d)
            chosen.append(int(np.argmax(dist)))
        bm = hull(pts[chosen])
        center = np.array([v.co for v in bm.verts]).mean(0)
        planes = []
        for f in bm.faces:
            n, c = np.array(f.normal), np.array(f.calc_center_median())
            planes.append((n if n @ (c - center) >= 0 else -n, c))
        extra = max(0.0, float(max(np.max([(pts - c) @ n for n, c in planes], axis=0))))
    me = bpy.data.meshes.new(f"collision_{pid}")
    bm.to_mesh(me)
    n_verts = len(bm.verts)
    bm.free()
    me.use_fake_user = True
    return me.name, extra, n_verts


def make_compound_pieces(pid):
    """physics.compound_parts: one convex hull mesh per CoACD piece (render/collision/obj_<id>.npz, metres), so
    concave parts can nest. Returns (mesh names, total vertex count)."""
    import bmesh
    import bpy
    pieces = np.load(ROOT / f"render/collision/obj_{pid:06d}.npz")
    names, n_verts = [], 0
    for i, key in enumerate(sorted(pieces.files)):
        bm = bmesh.new()
        for p in pieces[key]:
            bm.verts.new([float(c) for c in p])
        res = bmesh.ops.convex_hull(bm, input=bm.verts, use_existing_faces=False)
        bmesh.ops.delete(bm, geom=list(set(res["geom_interior"]) | set(res["geom_unused"])), context="VERTS")
        me = bpy.data.meshes.new(f"collision_{pid}_{i}")
        bm.to_mesh(me)
        n_verts += len(bm.verts)
        bm.free()
        me.use_fake_user = True
        names.append(me.name)
    return names, n_verts


def densify_mesh(obj, min_verts):
    """Split every edge until the mesh has min_verts vertices (at most 4 rounds), so the pointiness-based material
    terms mark edges, not whole faces of low-poly models."""
    import bmesh
    me = obj.get_mesh()
    for _ in range(4):
        if len(me.vertices) >= min_verts:
            break
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bm.to_mesh(me)
        bm.free()


def purge_orphans():
    """Remove meshes and lights with no users (BlenderProc leaves them behind when deleting objects)."""
    import bpy
    for coll in (bpy.data.meshes, bpy.data.lights):
        for d in [d for d in coll if d.users == 0]:
            coll.remove(d)


def write_masks_from_segmaps(out_dir, objs, segmaps):
    """Visible masks and scene_gt_info from Blender's instance pass (object k has pass_index k + 2)."""
    import cv2

    chunk = sorted(p for p in (out_dir / "xyzibd" / "train_pbr").iterdir() if p.is_dir())[-1]
    gt = json.loads((chunk / "scene_gt.json").read_text())
    info_path = chunk / "scene_gt_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    (chunk / "mask_visib").mkdir(exist_ok=True)
    im_ids = sorted(gt, key=int)[-len(segmaps):]
    for im_key, seg in zip(im_ids, segmaps):
        seg = np.asarray(seg).astype(np.int64)
        if seg.ndim == 3:
            seg = seg[..., 0]
        frame_info = []
        assert len(gt[im_key]) == len(objs), "scene_gt order no longer matches the target objects"
        for k in range(len(objs)):
            m = (seg == k + 2).astype(np.uint8)
            cv2.imwrite(str(chunk / "mask_visib" / f"{int(im_key):06d}_{k:06d}.png"), m * 255)
            n = int(m.sum())
            bbox = [int(v) for v in cv2.boundingRect(m)] if n else [-1, -1, 0, 0]
            frame_info.append({"bbox_visib": bbox, "px_count_visib": n})
        info[im_key] = frame_info
    info_path.write_text(json.dumps(info))


def aligned_rotation(forward, inplane):
    """Camera rotation looking along forward with image right = world +X (the bin's long side, as in every real val
    image), turned by inplane (rad) about the view axis."""
    f = np.asarray(forward, float) / np.linalg.norm(forward)
    right = np.array([1.0, 0, 0]) - f[0] * f
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0, 1.0, 0]) - f[1] * f
    right /= np.linalg.norm(right)
    up = np.cross(right, f)  # Blender camera: x right, y up, looking along -z
    c, s = np.cos(inplane), np.sin(inplane)
    right, up = c * right + s * up, -s * right + c * up
    return np.stack([right, up, -f], axis=1)


def sample_camera(rng, cam_cfg, dist, center):
    r = rand(rng, dist)
    el = np.deg2rad(rand(rng, cam_cfg["elevation_deg"]))
    az = np.deg2rad(rand(rng, cam_cfg["azimuth_deg"]))
    loc = center + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    poi = center + rng.normal(0, cam_cfg.get("poi_jitter_m", 0.0), 3)
    inplane = np.deg2rad(rand(rng, cam_cfg["inplane_deg"]))
    return bproc.math.build_transformation_mat(loc, aligned_rotation(poi - loc, inplane))


def make_lights(rng, lc, existing):
    for light in existing:
        light.delete()
    lights = []
    for _ in range(int(rng.integers(lc["count"][0], lc["count"][1] + 1))):
        light = bproc.types.Light()
        light.set_type("POINT")
        light.set_energy(rand(rng, lc["energy_w"]))
        r = rand(rng, lc["distance_m"])
        el = np.deg2rad(rand(rng, lc["elevation_deg"]))
        az = rng.uniform(0, 2 * np.pi)
        light.set_location(r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
        light.set_color(rng.uniform(lc.get("color_min", [1, 1, 1]), lc.get("color_max", [1, 1, 1])))
        lights.append(light)
    al = lc.get("area_lights")  # overhead strip lights
    if al and rng.uniform() < al.get("p", 1.0):
        for _ in range(int(rng.integers(al["count"][0], al["count"][1] + 1))):
            light = bproc.types.Light()
            light.set_type("AREA")
            data = light.blender_obj.data
            data.shape = "RECTANGLE"
            data.size, data.size_y = rand(rng, al["length_m"]), rand(rng, al["width_m"])
            light.set_energy(rand(rng, al["energy_w"]))
            light.set_location([rand(rng, al["offset_m"]), rand(rng, al["offset_m"]), rand(rng, al["height_m"])])
            tilt = np.deg2rad(al.get("tilt_deg", 0))
            light.set_rotation_euler([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, np.pi)])
            light.set_color(rng.uniform(lc.get("color_min", [1, 1, 1]), lc.get("color_max", [1, 1, 1])))
            lights.append(light)
    return lights


def postprocess(colors, rc, rng):
    """Gray conversion, vignette, blur and sensor noise of the rendered views, in this order."""
    if rc.get("gray", True):
        colors = [np.repeat((c[..., :3] @ np.array([0.299, 0.587, 0.114]))[..., None], 3, 2).round()
                  .clip(0, 255).astype(np.uint8) for c in colors]
    if rc.get("vignette"):
        vg, (h, w) = rc["vignette"], colors[0].shape[:2]
        vigs = []
        for c in colors:
            k, cx, cy = rand(rng, vg["strength"]), *rng.uniform(-1, 1, 2) * vg.get("center_jitter", 0.0)
            xn = (np.arange(w) - (w - 1) / 2) / ((w - 1) / 2) - cx
            yn = (np.arange(h) - (h - 1) / 2) / ((h - 1) / 2) - cy
            f = np.clip(1 - k * (xn[None, :] ** 2 + vg.get("aspect_y", 1.0) * yn[:, None] ** 2), 0, 1)[..., None]
            v = c * f + (1 - f) * 255 * (c / 255.0) ** 6  # clipped highlights stay clipped
            vigs.append(v.round().clip(0, 255).astype(np.uint8))
        colors = vigs
    if rc.get("blur_sigma"):
        import cv2
        colors = [cv2.GaussianBlur(c, (0, 0), sg) if (sg := rand(rng, rc["blur_sigma"])) > 0 else c
                  for c in colors]
    if rc.get("sensor_noise"):
        sn = rc["sensor_noise"]
        fpn = np.random.default_rng(12345).normal(0, 1, colors[0].shape[:2])  # fixed pattern: the same sensor
        noisy = []
        for c in colors:
            shot, read, fp = rand(rng, sn.get("shot", 0.0)), rand(rng, sn.get("read", 0.0)), rand(rng, sn.get("fpn", 0.0))
            g = c[..., 0].astype(np.float32)
            g = g + rng.normal(0, 1, g.shape) * np.sqrt(shot * g + read ** 2) + fp * fpn
            noisy.append(np.repeat(g.round().clip(0, 255).astype(np.uint8)[..., None], c.shape[2], 2))
        colors = noisy
    return colors


def resume_log(pbr, log_path):
    """Records of the scenes finished in this --out; chunk folders of an interrupted scene are removed."""
    import shutil

    if not log_path.exists():
        return []
    recs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    known = {r["chunk"] for r in recs}
    for c in (sorted(p.name for p in pbr.iterdir() if p.is_dir()) if pbr.exists() else []):
        if c not in known:
            print(f"removing {pbr / c}: interrupted while being written")
            shutil.rmtree(pbr / c)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/render.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="another seed renders the same plan as other scenes")
    ap.add_argument("--scenes", type=int, default=None, help="render at most this many scenes")
    ap.add_argument("--end-scene", type=int, default=None, help="plan index to stop before (previews)")
    ap.add_argument("--views", type=int, default=None, help="override camera.views_per_scene (quick tests)")
    ap.add_argument("--device", choices=["gpu", "cpu"], default=None, help="default: render.device")
    ap.add_argument("--threads", type=int, default=0, help="CPU render threads (0 = all)")
    ap.add_argument("--shard", type=int, default=0, help="this process renders the scenes s with s %% n == shard")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--claim-dir", default=None, help="work queue shared by several processes")
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="stop before a scene that would end after this many minutes (0 = no limit)")
    args = ap.parse_args()
    t_start = time.time()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.views:
        cfg["camera"]["views_per_scene"] = args.views
    data_dir = (ROOT / cfg["data_dir"]).resolve()
    cam_json = json.loads((data_dir / "camera_xyz.json").read_text())
    parts = cfg.get("parts") or PARTS
    rc, phys, cam_cfg = cfg["render"], cfg["physics"], cfg["camera"]

    bproc.init()
    import bpy

    K = np.array([[cam_json["fx"], 0, cam_json["cx"]], [0, cam_json["fy"], cam_json["cy"]], [0, 0, 1]])
    bproc.camera.set_intrinsics_from_K_matrix(K, cam_json["width"], cam_json["height"])
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.set_max_amount_of_samples(rc["samples"])
    bproc.renderer.set_noise_threshold(rc.get("noise_threshold", 0.01))
    if str(rc.get("denoiser", "INTEL")).upper() == "OIDN_GPU":  # OIDN run by Cycles on the GPU
        bproc.renderer.set_denoiser(None)
        sc = bpy.context.scene
        sc.cycles.use_denoising = bpy.context.view_layer.cycles.use_denoising = True
        sc.cycles.denoiser, sc.cycles.denoising_use_gpu = "OPENIMAGEDENOISE", True
    else:
        bproc.renderer.set_denoiser(rc.get("denoiser", "INTEL"))
    bproc.renderer.set_output_format(view_transform=rc.get("view_transform", "Filmic"))
    world_gray = cfg["lighting"]["world_gray"]
    bproc.renderer.set_world_background([centre(world_gray)] * 3)
    b = rc["bounces"]
    bproc.renderer.set_light_bounces(diffuse_bounces=b.get("diffuse"), glossy_bounces=b.get("glossy"),
                                     transmission_bounces=b.get("transmission"), max_bounces=b.get("max"))
    bproc.renderer.enable_segmentation_output(map_by=["instance"])
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if (args.device or rc.get("device", "gpu")) == "cpu":
        bproc.renderer.set_render_devices(use_only_cpu=True)
        bproc.renderer.set_cpu_threads(args.threads)
    elif rc.get("gpu_only", True) and any(d.use and d.type != "CPU" for d in prefs.devices):
        for d in prefs.devices:  # BlenderProc enables the CPU next to the GPU, which slows OPTIX down
            d.use = d.type != "CPU"
    print(f"Cycles device: {bpy.context.scene.cycles.device} ({prefs.compute_device_type}); "
          f"enabled: {[d.name for d in prefs.devices if d.use]}")

    templates = load_part_templates(data_dir / "models", parts, cfg.get("shading"))
    pmc = cfg["part_material"]
    names = set(pmc["textures"]) | {t for v in (pmc.get("per_part") or {}).values() for t in v.get("textures", [])}
    metal = PartMaterial((ROOT / pmc["texture_dir"]).resolve(), sorted(names), pmc["overlays"])
    part_mat = bproc.types.Material(metal.material())
    for t in templates.values():
        densify_mesh(t, pmc.get("min_vertices", 0))
    # brushing axis per part: its continuous symmetry axis (turned parts), else its longest side
    info = json.loads((data_dir / "models/models_info.json").read_text())
    brush_axis = {}
    for pid in templates:
        sym = info[str(pid)].get("symmetries_continuous")
        ax = np.abs(sym[0]["axis"]) if sym else [info[str(pid)][f"size_{a}"] for a in "xyz"]
        brush_axis[pid] = "XYZ"[int(np.argmax(ax))]
    for t in templates.values():
        set_material(t, part_mat)
    proxies = {pid: make_collision_proxy(t, pid, phys["collision_hull_max_verts"]) for pid, t in templates.items()}
    compound = {pid: make_compound_pieces(pid) for pid in phys.get("compound_parts") or [] if pid in templates}

    crate = cfg["bin"]["crate_grid"]
    crate_mats = {k: bproc.material.create(f"crate_{k}").get_name()
                  for k in [f"layer{i}" for i in range(crate.get("layers", [1, 3])[1])] + ["back", "plate"]}
    base_glossy = bpy.context.scene.cycles.glossy_bounces
    mc = cfg["bin"]["model"]
    bin_mat = bins.BinMaterial((ROOT / mc["texture_dir"]).resolve(), mc["plastics"], mc["overlays"])
    cl = cfg["lighting"]["camera_light"]  # the sensor's projector: a point light next to the lens
    cam_light = bproc.types.Light()
    cam_light.set_type("POINT")
    cam_light.set_radius(centre(cl.get("radius_m", 0.0)))
    cam_light.set_color(cl.get("color", [1, 1, 1]))

    out_dir = Path(args.out).resolve()
    pbr = out_dir / "xyzibd" / "train_pbr"
    log_path = out_dir / "scenes.jsonl"
    recs = resume_log(pbr, log_path)
    seeds = {r.get("seed", 0) for r in recs if r.get("chunk") and not r.get("elsewhere")}
    assert seeds <= {args.seed}, f"{out_dir} holds scenes of seed {sorted(seeds)}, not {args.seed}: use another --out"
    done = {r["scene"] for r in recs}
    plan = scene_plan(cfg, parts)
    end = len(plan) if args.end_scene is None else min(len(plan), args.end_scene)
    todo = [s for s in range(end) if s % args.num_shards == args.shard and s not in done]
    claim_dir = Path(args.claim_dir) if args.claim_dir else None
    if claim_dir:  # most expensive first (physics grows with instances x collision vertices)
        claim_dir.mkdir(parents=True, exist_ok=True)

        def cost(s):
            pid = plan[s][0]
            verts = compound[pid][1] if pid in compound else proxies[pid][2]
            return -sum(part_settings(cfg, pid)["instances"]) * verts

        todo.sort(key=lambda s: (cost(s), s))
    elif args.scenes is not None:
        todo = todo[:args.scenes]
    print(f"{len(done)} scenes already in {out_dir}; {len(todo)} to render of a {len(plan)}-scene plan "
          f"(shard {args.shard}/{args.num_shards})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "render_config.yaml").write_text(Path(args.config).read_text())

    n_views = cam_cfg["views_per_scene"]
    lights, scene_objs, slowest, n_done = [], [], 0.0, 0
    for s in todo:
        if args.time_budget_min and (time.time() - t_start + 1.5 * slowest) / 60 > args.time_budget_min:
            print(f"time budget of {args.time_budget_min:.0f} min reached, stopping before scene {s}")
            break
        if claim_dir:
            if args.scenes is not None and n_done >= args.scenes:
                break
            try:  # atomic: exactly one process gets each scene
                fd = os.open(claim_dir / f"scene_{s:05d}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"{out_dir} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
            os.close(fd)
        n_done += 1
        seed = args.seed * 100003 + s
        rng = np.random.default_rng(seed)
        np.random.seed(seed % 2**32)  # BlenderProc's samplers use the global generators
        random.seed(seed)
        bpy.context.scene.cycles.seed = seed % 2**31
        t0 = time.time()
        pid, split = plan[s]
        ps = part_settings(cfg, pid)
        pphys = {**phys, **ps.get("physics", {})}

        # Bin and crate grid (rebuilt per scene)
        for o in scene_objs:
            o.delete()
        purge_orphans()
        scene_objs, (W, L, H), bin_type, z0, bin_glossy = build_bin(
            mc, bin_mat, rng, phys, (base_glossy, rc.get("glossy_bounces", 2)), ps.get("bin_types"))
        ps["cam_distance_m"] = mc["types"][bin_type].get("camera_distance_m", ps["cam_distance_m"])
        wild = bool(bin_mat.wild)
        ccfg = crate
        tgray = mc["types"][bin_type].get("crate_gray")
        if tgray is not None:
            ccfg = {**crate, "gray": tgray}
        if wild:
            ccfg = {**ccfg, "gray": mc["wild"].get("crate_gray", ccfg["gray"])}
        grid, background = build_crate_background(ccfg, W, L, z0 - 0.001, rng, crate_mats)
        scene_objs += grid
        bpy.context.scene.view_settings.exposure = rand(rng, rc.get("exposure", 0.0))
        bproc.renderer.set_world_background([rand(rng, world_gray)] * 3)
        drop = pphys["drop_height_m"]
        guides = build_drop_guides(W, L, H, drop[1] + 0.3)

        # Parts
        n_inst = int(rng.integers(ps["instances"][0], ps["instances"][1] + 1))
        friction = float(rng.choice(pphys["part_friction_choices"]))
        proxy, extra_margin, _ = proxies[pid]
        pieces, piece_objs = compound.get(pid, ([], 0))[0], []
        if pieces:  # collides as its convex pieces, not the proxy hull
            proxy, extra_margin = None, 0.0

        def new_instance():
            if pieces:  # own mesh: the physics step sets the origin of every rigid body
                o = templates[pid].duplicate()
            else:  # simulated with its own copy of the light hull
                o = templates[pid].duplicate(linked=True)
                o.blender_obj.data = bpy.data.meshes[proxy].copy()
            o.hide(False)
            o.blender_obj["inst_rand"] = [float(v) for v in rng.uniform(0, 1, 3)]
            o.enable_rigidbody(active=True, collision_shape="COMPOUND" if pieces else "CONVEX_HULL",
                               mass=phys["mass_kg"], friction=friction, linear_damping=pphys["linear_damping"],
                               angular_damping=pphys["angular_damping"],
                               collision_margin=phys["collision_margin"] + extra_margin)
            for name in pieces:  # hidden CONVEX_HULL children in the part's own frame
                me = bpy.data.meshes[name].copy()
                me.use_fake_user = False
                po = bpy.data.objects.new(f"{name}_{len(piece_objs)}", me)
                bpy.context.scene.collection.objects.link(po)
                po.parent = o.blender_obj
                po.matrix_parent_inverse.identity()
                po.matrix_basis.identity()
                piece = bproc.types.MeshObject(po)
                piece.enable_rigidbody(active=True, collision_shape="CONVEX_HULL", mass=phys["mass_kg"],
                                       friction=friction, collision_margin=phys["collision_margin"])
                piece.hide()
                piece_objs.append(po.name)
            return o

        # Drop area: centres at least half the part size from the walls (at most 45% of the opening), over a
        # central ellipse (drop_center_frac) moved off the centre (drop_center_offset), in waves (drop_waves)
        bb = np.array(templates[pid].get_bound_box())
        half_size = float(np.linalg.norm(bb.max(0) - bb.min(0))) / 2
        wall = pphys.get("drop_wall_margin_m", half_size)
        mx = min(max(phys.get("drop_margin_m", 0.02), wall), 0.45 * W)
        my = min(max(phys.get("drop_margin_m", 0.02), wall), 0.45 * L)
        frac = rand(rng, pphys.get("drop_center_frac", 1.0))
        waves = pphys.get("drop_waves")
        align = scene_align(pphys.get("drop_align"), rng)
        if align:  # lay the part's long axis along the bin axis
            local = np.array(templates[pid].blender_obj.bound_box)
            ext = (local.max(0) - local.min(0)) * np.array(templates[pid].get_scale())
            long_ax = np.eye(3)[int(np.argmax(ext))]
            to_bin = rot_between(long_ax, np.eye(3)[{"x": 0, "y": 1}[align.get("axis", "y")]])
            across = max(phys.get("drop_margin_m", 0.02), float(np.sort(ext)[1]) / 2)
            if align.get("axis", "y") == "y":
                mx = min(across, 0.45 * W)
            else:
                my = min(across, 0.45 * L)
        n_waves = int(rng.integers(waves[0], waves[1] + 1)) if waves else 1
        cx = cy = 0.0
        if frac < 1.0 and not align and pphys.get("drop_center_offset") is not None:
            off, phi = rand(rng, pphys["drop_center_offset"]), rng.uniform(0, 2 * np.pi)
            cx, cy = off * (W / 2 - mx) * np.cos(phi), off * (L / 2 - my) * np.sin(phi)

        def sample_pose(o):
            if frac < 1.0:
                rad, ang = np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                xy = [cx + frac * (W / 2 - mx - abs(cx)) * rad * np.cos(ang),
                      cy + frac * (L / 2 - my - abs(cy)) * rad * np.sin(ang)]
            else:
                xy = [rng.uniform(-W / 2 + mx, W / 2 - mx), rng.uniform(-L / 2 + my, L / 2 - my)]
            o.set_location([*xy, rng.uniform(*drop)])

            def roll():  # about the long axis: drop_align.roll_deg (either side down), else random
                if "roll_deg" not in align:
                    return rng.uniform(0, 2 * np.pi)
                return np.deg2rad(rng.uniform(*align["roll_deg"])) + np.pi * rng.integers(2)

            if align:  # roll, either end first, then yaw and tilt jitter
                yaw = np.deg2rad(rng.uniform(-1, 1) * align.get("yaw_deg", 10)) + np.pi * rng.integers(2)
                tilt = np.deg2rad(rng.uniform(-1, 1, 2) * align.get("tilt_deg", 10))
                o.set_rotation_mat(axis_rot([0, 0, 1], yaw) @ axis_rot([1, 0, 0], tilt[0]) @
                                   axis_rot([0, 1, 0], tilt[1]) @ to_bin @ axis_rot(long_ax, roll()))
            else:
                o.set_rotation_euler(bproc.sampler.uniformSO3())

        bundle = pphys.get("drop_bundle") if align else None
        objs = []
        for wave in np.array_split(np.arange(n_inst), 1 if bundle else n_waves):
            new = [new_instance() for _ in wave]
            if bundle:  # one tight bundle in the middle
                axis = align.get("axis", "y")
                bundle_poses(new, sample_pose, bundle, axis, W if axis == "x" else L, L if axis == "x" else W, rng)
            else:
                bproc.object.sample_poses(new, sample_pose_func=sample_pose, objects_to_check_collisions=new,
                                          max_tries=1000)
            objs += new
            bproc.object.simulate_physics_and_fix_final_poses(min_simulation_time=pphys["min_sim_s"],
                                                              max_simulation_time=pphys["max_sim_s"],
                                                              check_object_interval=1,
                                                              substeps_per_frame=phys["substeps_per_frame"],
                                                              solver_iters=phys["solver_iters"])
        for name in piece_objs:
            me = bpy.data.objects[name].data
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
            bpy.data.meshes.remove(me)
        t_phys = time.time()
        for o in guides:
            o.delete()
        if proxy:  # render the full part (same object frame as the hull)
            for o in objs:
                o.blender_obj.data = templates[pid].get_mesh()

        # Keep only parts that came to rest inside the bin and not above the rim
        rim_max = phys.get("max_above_rim_m")

        def top_z(o):
            me = o.blender_obj.data
            co = np.empty(3 * len(me.vertices))
            me.vertices.foreach_get("co", co)
            mw = np.array(o.get_local2world_mat())
            return float((co.reshape(-1, 3) @ mw[2, :3] + mw[2, 3]).max())

        keep = []
        for o in objs:
            x, y, z = o.get_location()
            top_ok = rim_max is None or top_z(o) < H + rim_max
            if abs(x) < W / 2 and abs(y) < L / 2 and -0.01 < z < H + 0.1 and top_ok:
                keep.append(o)
            else:
                o.delete()
        objs = keep
        if not objs:
            print(f"scene {s}: every part left the bin, skipping")
            with open(log_path, "a") as f:
                f.write(json.dumps({"scene": s, "part": pid, "chunk": None, "split": split, "seed": args.seed}) + "\n")
            continue

        lights = make_lights(rng, cfg["lighting"], lights)
        cam_light.set_radius(rand(rng, cl.get("radius_m", 0.0)))

        # Views, each with its own part gray and roughness (keyframed, so one render call does all views)
        bproc.utility.reset_keyframes()
        center = np.array([0.0, 0.0, H / 2])
        pm = dict(pmc)
        pm.update((pm.pop("per_part", None) or {}).get(pid, {}))
        texture = metal.set(pm, rng, pm.get("textures"), pm.get("brush_axis", brush_axis[pid]))
        for f in range(n_views):
            cam2world = sample_camera(rng, cam_cfg, ps["cam_distance_m"], center)
            bproc.camera.add_camera_pose(cam2world, frame=f)
            if pm.get("per_frame", False):
                metal.key_frame(pm, rng, f)
            camera_light_keys(cam_light, rng, cl, cam2world, f)
        for o in bproc.object.get_all_mesh_objects():
            o.blender_obj.pass_index = 1
        for k, o in enumerate(objs):
            o.blender_obj.pass_index = k + 2

        t_r0 = time.time()
        data = bproc.renderer.render()
        t_render = time.time() - t_r0
        colors = postprocess(data["colors"], rc, rng)
        bproc.writer.write_bop(str(out_dir), target_objects=objs, depths=data["depth"], colors=colors,
                               color_file_format="PNG", dataset="xyzibd", depth_scale=0.1,
                               frames_per_chunk=n_views, append_to_existing_output=True, calc_mask_info_coco=False)
        write_masks_from_segmaps(out_dir, objs, data["instance_segmaps"])
        mean_gray = float(np.mean([c.mean() for c in colors]))
        df = rc.get("dark_frame", {})  # render glitches: a large share of near-black pixels
        dark = [f for f, c in enumerate(colors) if df and (c[..., 0] < df.get("below", 10)).mean() > df.get("share", 0.3)]
        chunk = sorted(p.name for p in pbr.iterdir() if p.is_dir())[-1]
        with open(log_path, "a") as f:
            f.write(json.dumps({"scene": s, "part": pid, "chunk": chunk, "split": split, "views": n_views,
                                "bin": bin_type, "bin_glossy": bin_glossy, "background": background,
                                "instances": len(objs), "dropped": n_inst, "seed": args.seed,
                                "mean_gray": round(mean_gray, 1), "seconds": round(time.time() - t0, 1),
                                "physics_s": round(t_phys - t0, 1), "render_s": round(t_render, 1),
                                "texture": texture, "waves": n_waves, "random_material": metal.random,
                                **({"wild_background": True} if wild else {}),
                                **({"aligned": bool(align)} if "p" in (pphys.get("drop_align") or {}) else {}),
                                **({"dark_views": dark} if dark else {})}) + "\n")
        slowest = max(slowest, time.time() - t0)
        print(f"scene {s}: part {pid} ({split}), {bin_type}, {len(objs)}/{n_inst} instances in bin, {n_views} views | "
              f"physics {t_phys - t0:.0f} s, render {t_render:.0f} s | mean gray {mean_gray:.0f}"
              + (f" | DARK views {dark}" if dark else ""), flush=True)
        for o in objs:
            o.delete()

    print(f"done; BOP split at {out_dir}/xyzibd/train_pbr")


if __name__ == "__main__":
    main()
