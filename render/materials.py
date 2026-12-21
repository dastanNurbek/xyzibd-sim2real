"""Render helpers: config value draws and the textured metal material of the parts.

Config values: a scalar is used as is, [lo, hi] is drawn uniformly, {log: [lo, hi]} log-uniformly.

PartMaterial: one Cycles material shared by every part instance of a scene. Per scene it picks one ambientCG metal
texture set (box-projected; the models have no UVs) and one imperfection overlay, and draws the value nodes (gray,
roughness, metallic, ...) from the config ranges; gray and roughness are redrawn per view. Each instance shifts
texture offset, gray and roughness through its "inst_rand" property. Edge wear, cavity dirt and brushing come from
the geometry (Cycles pointiness and tangents); pores and grain add fine procedural surface detail for some parts.
In a share of scenes (part_material.random) random ranges replace the part's own, so the detector cannot learn a
part by its tone alone.
"""
from pathlib import Path

import numpy as np


def is_range(v):
    return isinstance(v, (list, tuple)) or (isinstance(v, dict) and "log" in v)


def draw(rng, v):
    if isinstance(v, dict) and "log" in v:
        lo, hi = v["log"]
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if isinstance(v, (list, tuple)):
        return float(rng.uniform(v[0], v[1]))
    return v


def centre(v):
    """The middle of a range (geometric for log ranges): the value used when one fixed value is needed."""
    if isinstance(v, dict) and "log" in v:
        return float(np.sqrt(v["log"][0] * v["log"][1]))
    if isinstance(v, (list, tuple)):
        return float(np.mean(v))
    return v



VALUES = {"gray": 0.4, "contrast": 0.2, "inst_gray": 0.1, "roughness": 0.3, "rough_var": 0.4, "inst_rough": 0.05,
          "smudge": 0.5, "smudge_rough": 0.6, "metallic": 0.9, "specular": 0.5, "edge_wear": 0.0, "cavity": 0.0,
          "anisotropic": 0.0, "anisotropic_rotation": 0.0, "cavity_gain": 6.0,
          "pores": 0.0, "pore_scale": 1500.0,
          "grain_scale_mm": 0.4, "grain_rough_base": 0.0, "grain_rough_amp": 0.0, "grain_bump": 0.0,
          "grain_color_amp": 0.0}
FRAME_KEYS = ("gray", "roughness")  # redrawn per view when part_material.per_frame


def _first(d, *suffixes):
    for s in suffixes:
        hits = sorted(Path(d).glob(f"*_{s}.jpg"))
        if hits:
            return hits[0]
    return None


class PartMaterial:
    def __init__(self, texture_dir, textures, overlays, name="part_metal"):
        import bpy

        folder = Path(texture_dir)
        self.sets = {}
        for a in sorted(set(textures)):
            d = folder / a
            self.sets[a] = {"color": _first(d, "Color"), "rough": _first(d, "Roughness", "Color"),
                            "normal": _first(d, "NormalGL")}
        import cv2
        # the color map only modulates around gray: centred on its own mean, so a light texture is not brighter
        self.tex_mean = {a: float(cv2.imread(str(p["color"]), cv2.IMREAD_GRAYSCALE).mean()) / 255
                         for a, p in self.sets.items() if p["color"]}
        self.overlays = [_first(folder / a, "Opacity", "Color") for a in overlays]
        assert self.sets and self.overlays and all(self.overlays) and all(
            all(p.values()) for p in self.sets.values()), f"part textures missing in {folder}"

        mat = bpy.data.materials.new(name)
        self.name = mat.name
        mat.use_nodes = True
        N, L = mat.node_tree.nodes, mat.node_tree.links
        bsdf = N["Principled BSDF"]

        def math(op, a, b):
            nd = N.new("ShaderNodeMath")
            nd.operation = op
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    nd.inputs[i].default_value = v
                else:
                    L.new(v, nd.inputs[i])
            return nd.outputs[0]

        v = {}
        for k, d in {**VALUES, "tex_mean": 0.5}.items():
            nd = N.new("ShaderNodeValue")
            nd.name = f"value_{k}"
            nd.outputs[0].default_value = d
            v[k] = nd.outputs[0]
        attr = N.new("ShaderNodeAttribute")
        attr.attribute_type, attr.attribute_name = "OBJECT", "inst_rand"
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(attr.outputs["Vector"], sep.inputs["Vector"])
        r0, r1, r2 = sep.outputs

        coord = N.new("ShaderNodeTexCoord")
        maps = {}
        for key in ("metal", "overlay"):
            mp = maps[key] = N.new("ShaderNodeMapping")
            mp.name = f"map_{key}"
            # per-instance texture offset: object coordinates + 10 * r2 (each instance shows another patch)
            off = N.new("ShaderNodeVectorMath")
            off.operation = "ADD"
            L.new(coord.outputs["Object"], off.inputs[0])
            scale = N.new("ShaderNodeVectorMath")
            scale.operation = "SCALE"
            L.new(attr.outputs["Vector"], scale.inputs[0])
            scale.inputs["Scale"].default_value = 10.0
            L.new(scale.outputs["Vector"], off.inputs[1])
            L.new(off.outputs["Vector"], mp.inputs["Vector"])
        tex = {}
        for key, mp in (("color", maps["metal"]), ("rough", maps["metal"]), ("normal", maps["metal"]),
                        ("overlay", maps["overlay"])):
            t = tex[key] = N.new("ShaderNodeTexImage")
            t.name = f"tex_{key}"
            t.projection, t.projection_blend = "BOX", 0.3
            L.new(mp.outputs["Vector"], t.inputs["Vector"])

        bw = N.new("ShaderNodeRGBToBW")
        L.new(tex["color"].outputs["Color"], bw.inputs["Color"])
        tex_mod = math("ADD", math("MULTIPLY", math("MULTIPLY", math("SUBTRACT", bw.outputs[0], v["tex_mean"]), 2.0),
                                   v["contrast"]), 1.0)
        inst_mod = math("ADD", math("MULTIPLY", math("SUBTRACT", math("MULTIPLY", r0, 2.0), 1.0), v["inst_gray"]), 1.0)
        # shape from Cycles' pointiness (per-vertex convexity, computed once per mesh: free at render time; Bevel
        # and AO nodes made a scene 14x slower): convex edges above 0.5, creases and holes below
        geo = N.new("ShaderNodeNewGeometry")
        pt = math("SUBTRACT", geo.outputs["Pointiness"], 0.5)
        edge = math("MINIMUM", math("MAXIMUM", math("MULTIPLY", pt, 6.0), 0.0), 1.0)
        dirt = math("MINIMUM", math("MAXIMUM", math("MULTIPLY", pt, math("MULTIPLY", v["cavity_gain"], -1.0)), 0.0), 1.0)
        shape = math("MULTIPLY", math("ADD", 1.0, math("MULTIPLY", edge, v["edge_wear"])),
                     math("SUBTRACT", 1.0, math("MULTIPLY", dirt, v["cavity"])))
        # pores: fine noise (pore_scale per m, ~0.5-1 mm features at 1000-2000) for sintered parts: pits and glossy
        # specks; strength pores (0 = off)
        pmap = N.new("ShaderNodeVectorMath")
        pmap.operation = "ADD"
        L.new(coord.outputs["Object"], pmap.inputs[0])
        L.new(attr.outputs["Vector"], pmap.inputs[1])
        noise = N.new("ShaderNodeTexNoise")
        noise.inputs["Detail"].default_value = 1.0
        L.new(pmap.outputs["Vector"], noise.inputs["Vector"])
        L.new(v["pore_scale"], noise.inputs["Scale"])
        pore = math("MULTIPLY", math("SUBTRACT", noise.outputs["Fac"], 0.5), v["pores"])  # about -0.25..0.25 x pores
        shape = math("MULTIPLY", shape, math("ADD", 1.0, math("MULTIPLY", pore, 1.2)))
        # grain: noise at 1 / grain_scale_mm features (object coordinates in m), its own offset per instance;
        # g in about -0.5..0.5 (noise Fac 0.25..0.75 at detail 2, x2)
        gvec = N.new("ShaderNodeVectorMath")
        gvec.operation = "MULTIPLY_ADD"
        L.new(coord.outputs["Object"], gvec.inputs[0])
        gs = math("DIVIDE", 1000.0, math("MAXIMUM", v["grain_scale_mm"], 0.01))
        gsv = N.new("ShaderNodeCombineXYZ")
        for i in range(3):
            L.new(gs, gsv.inputs[i])
        L.new(gsv.outputs["Vector"], gvec.inputs[1])
        goff = N.new("ShaderNodeVectorMath")
        goff.operation = "SCALE"
        L.new(attr.outputs["Vector"], goff.inputs[0])
        goff.inputs["Scale"].default_value = 37.0
        L.new(goff.outputs["Vector"], gvec.inputs[2])
        gnoise = N.new("ShaderNodeTexNoise")
        gnoise.name = "grain_noise"
        gnoise.inputs["Scale"].default_value = 1.0
        gnoise.inputs["Detail"].default_value = 2.0
        gnoise.inputs["Roughness"].default_value = 0.6
        L.new(gvec.outputs["Vector"], gnoise.inputs["Vector"])
        grain = math("MULTIPLY", math("SUBTRACT", gnoise.outputs["Fac"], 0.5), 2.0)
        grain_on = math("GREATER_THAN", v["grain_rough_base"], 0.0)
        shape = math("MULTIPLY", shape, math("ADD", 1.0, math("MULTIPLY", grain, v["grain_color_amp"])))
        col = math("MINIMUM", math("MULTIPLY", math("MULTIPLY", math("MULTIPLY", v["gray"], inst_mod), tex_mod),
                                   shape), 1.0)
        L.new(col, bsdf.inputs["Base Color"])
        tan = N.new("ShaderNodeTangent")
        tan.name, tan.direction_type, tan.axis = "tangent", "RADIAL", "Z"
        L.new(tan.outputs["Tangent"], bsdf.inputs["Tangent"])
        L.new(v["anisotropic"], bsdf.inputs["Anisotropic"])
        L.new(v["anisotropic_rotation"], bsdf.inputs["Anisotropic Rotation"])

        ov = N.new("ShaderNodeRGBToBW")
        L.new(tex["overlay"].outputs["Color"], ov.inputs["Color"])
        m = math("MINIMUM", math("MULTIPLY", ov.outputs[0], v["smudge"]), 1.0)
        rbw = N.new("ShaderNodeRGBToBW")
        L.new(tex["rough"].outputs["Color"], rbw.inputs["Color"])
        base = math("ADD", v["roughness"], math("MULTIPLY", grain_on, math("SUBTRACT", v["grain_rough_base"],
                                                                          v["roughness"])))
        rough = math("ADD", base, math("MULTIPLY", math("SUBTRACT", rbw.outputs[0], 0.5), v["rough_var"]))
        rough = math("ADD", rough, math("MULTIPLY", grain, v["grain_rough_amp"]))
        rough = math("ADD", rough, math("MULTIPLY", math("SUBTRACT", math("MULTIPLY", r1, 2.0), 1.0), v["inst_rough"]))
        rough = math("ADD", math("MULTIPLY", rough, math("SUBTRACT", 1.0, m)), math("MULTIPLY", v["smudge_rough"], m))
        rough = math("ADD", math("MULTIPLY", rough, math("SUBTRACT", 1.0, math("MULTIPLY", edge, math(
            "MULTIPLY", v["edge_wear"], 0.5)))), math("MULTIPLY", dirt, math("MULTIPLY", v["cavity"], 0.4)))
        rough = math("SUBTRACT", rough, math("MULTIPLY", pore, 1.6))  # specks glossier, pits duller
        rough = math("MAXIMUM", math("MINIMUM", rough, 1.0), 0.02)
        L.new(rough, bsdf.inputs["Roughness"])
        L.new(v["metallic"], bsdf.inputs["Metallic"])
        L.new(v["specular"], bsdf.inputs["Specular IOR Level"])
        nm = N.new("ShaderNodeNormalMap")
        nm.name = "normal_map"
        L.new(tex["normal"].outputs["Color"], nm.inputs["Color"])
        pbump = N.new("ShaderNodeBump")
        pbump.inputs["Distance"].default_value = 0.0004
        L.new(pore, pbump.inputs["Height"])
        L.new(nm.outputs["Normal"], pbump.inputs["Normal"])
        gbump = N.new("ShaderNodeBump")
        gbump.name = "grain_bump"
        L.new(math("MULTIPLY", v["grain_scale_mm"], 0.0005), gbump.inputs["Distance"])  # half a feature, in m
        L.new(v["grain_bump"], gbump.inputs["Strength"])
        L.new(grain, gbump.inputs["Height"])
        L.new(pbump.outputs["Normal"], gbump.inputs["Normal"])
        L.new(gbump.outputs["Normal"], bsdf.inputs["Normal"])

    def material(self):
        import bpy
        return bpy.data.materials[self.name]

    def set(self, mcfg, rng, textures=None, long_axis="Z"):
        """Texture set, overlay, projection and values for one scene. textures: the names this part may use;
        long_axis: the part's long axis in object coordinates (the brushing runs around it). A random scene
        (mcfg.random.p) takes the random ranges and any texture; self.random says which it was."""
        import bpy

        rnd = mcfg.get("random") or {}
        self.random = bool(rnd) and rng.uniform() < rnd.get("p", 0.0)
        self.override = {k: v for k, v in rnd.items() if k != "p"} if self.random else {}
        mcfg = {**mcfg, **self.override}
        if self.random:
            textures = None

        def r(key, default):
            return float(draw(rng, mcfg.get(key, default)))

        def image(path, color=False):
            im = bpy.data.images.load(str(path), check_existing=True)
            im.colorspace_settings.name = "sRGB" if color else "Non-Color"
            return im

        N = self.material().node_tree.nodes
        names = [t for t in (textures or sorted(self.sets)) if t in self.sets]
        chosen = names[int(rng.integers(len(names)))]
        s = self.sets[chosen]
        N["tex_color"].image = image(s["color"])
        N["value_tex_mean"].outputs[0].default_value = self.tex_mean[chosen]
        N["tex_rough"].image = image(s["rough"])
        N["tex_normal"].image = image(s["normal"])
        N["tex_overlay"].image = image(self.overlays[int(rng.integers(len(self.overlays)))])
        for key, tile in (("metal", r("tile_m", 0.05)), ("overlay", r("overlay_tile_m", 0.08))):
            mp = N[f"map_{key}"]
            mp.inputs["Location"].default_value = rng.uniform(0, 10, 3)
            mp.inputs["Scale"].default_value = [1 / tile] * 3
            mp.inputs["Rotation"].default_value = rng.uniform(0, 2 * np.pi, 3)
        for key, default in VALUES.items():
            if key != "anisotropic_rotation":  # a list of choices, picked below
                N[f"value_{key}"].outputs[0].default_value = r(key, default)
        N["normal_map"].inputs["Strength"].default_value = r("normal_strength", 0.3)
        N["tangent"].axis = long_axis
        rot = mcfg.get("anisotropic_rotation", [0.0])  # choices: 0 = around the long axis, 0.25 = along it
        N["value_anisotropic_rotation"].outputs[0].default_value = float(rot[int(rng.integers(len(rot)))])
        return chosen

    def key_frame(self, mcfg, rng, frame):
        """Redraw the per-view values (FRAME_KEYS) and keyframe them at this view."""
        N = self.material().node_tree.nodes
        mcfg = {**mcfg, **getattr(self, "override", {})}  # a random scene keeps its random ranges
        for key in FRAME_KEYS:
            out = N[f"value_{key}"].outputs[0]
            out.default_value = float(draw(rng, mcfg.get(key, VALUES[key])))
            out.keyframe_insert("default_value", frame=frame)
