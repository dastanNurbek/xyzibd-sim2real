"""The four real XYZ-IBD bins: CAD-style meshes, plastic material, physics colliders and the crate-grid background.

Shapes (bmesh, Blender 4.2+): metres, long side along +X, opening up, inner floor top at z = 0, centred on the origin.
Each bin is a closed rim profile swept around the inner rim rectangle plus boxes for its features, following the real
bins as seen from the top camera (sizes measured on val depth):

  light_tote  flat rounded rim ~13 mm, sharp inner corners, walls 2.5 deg
  large_tote  rim 15 mm on the long sides, double rim with handle slots on the short ends, walls 2.3 deg
  black_tote  flange, step and a sloping ledge over the inner wall, stacking pads in the corners, walls 1.5 deg
  black_crate thin flat rim, near-vertical ribbed walls, handle tabs with windows on the short ends

Per scene the sizes are varied a few percent (sample_bin). Physics does not use the bin mesh: five invisible boxes
(floor slab and the sloped walls, collider_boxes) hold the parts. BinMaterial is a gray plastic modulated by an
ambientCG texture and an imperfection overlay, with optional translucency, a floor groove grid and, in a share of
scenes, a "wild" procedural pattern. crate_layers / pallet_layers build the grid the bins stand on.
"""
import math

import numpy as np

from materials import draw

# ---------------------------------------------------------------- parameters (mm)
REAL = {
    #               outer L x W     inner rim L x W   inner depth
    "light_tote": dict(outer=(345, 268), inner=(316, 241), depth=127),
    "large_tote": dict(outer=(513, 335), inner=(456, 303), depth=118),
    "black_tote": dict(outer=(399, 302), inner=(373, 276), depth=145),
    "black_crate": dict(outer=(469, 308), inner=(401, 272), depth=123),
}

STYLE_OF = {"light_tote": "tote", "large_tote": "large", "black_tote": "stack", "black_crate": "crate"}

STYLE_DEFAULTS = {
    "tote": dict(
        wall=3.0, slope_deg=2.5, inner_r=2.0, outer_r=8.0, floor=4.0,
        lip_h=10.0, lip_round=4.0, in_round=2.5,      # thick rim, rounded outer edge
        band_gap=18.0, band_h=5.0, band_out=0.85,
        foot_band_h=7.0, foot_inset=6.0, foot_h=5.0,
        ribs_long=(0.12, 0.30, 0.5), ribs_short=(0.25,), rib_t=4.0,
        fins=11, fin_t=1.8, fin_span=0.45, fin_h=20.0,
        grid_pitch=34.0,
    ),
    "large": dict(
        wall=3.0, slope_deg=2.3, inner_r=7.0, outer_r=20.0, floor=4.0,
        lip_h=12.0, in_round=2.5,
        rim_flat=(18.0, 14.0),     # flat top of the rim (short ends, long sides) from the inner edge
        band_drop=5.0,             # outer band of the short-end double rim sits this much lower
        bow=8.0, bow_y0=50.0,      # short-end outline: corners this much further in, straight for |y| < bow_y0
        slot_dx=(19.5, 23.5), slot_hw=47.0,   # handle slots through the short-end rim (dx range, half length)
        band_gap=20.0, band_h=5.0, band_out=0.85,
        foot_band_h=6.0, foot_inset=5.0, foot_h=5.0,
        strut_t=3.0, struts_long=7, struts_short=2,
        pillar_t=4.0, pillars_long=(0.12, 0.47), pillars_short=(0.22,),
        tab_out=0.0,
        grid_pitch=30.0,
    ),
    "stack": dict(
        wall=3.0, slope_deg=1.5, inner_r=14.0, outer_r=15.0, floor=4.0,
        lip_h=9.0, lip_round=2.0, in_round=1.0,
        step=(2.0, 8.5),           # step below the flange: width, depth
        ledge=((6.0, 3.0), 17.0),  # ledge outer edge (dx, dy) behind the step and its depth
        ledge_in=(19.0, 11.0),     # ledge inner edge inside the flange edge (short ends, long sides)
        ledge_z=22.0, shelf_t=3.0,  # ledge inner edge below the rim; the ledge is a shelf this thick over the wall
        pad_z=15.6, pad_len=(78.0, 77.5),   # corner pads: top below the rim, length from the corner (short, long)
        pocket_dx=(2.0, 6.0), pocket_y=(90.0, 123.0),   # short-end corner pockets, through the shelf
        band_gap=18.0, band_h=5.0, band_out=0.85,
        foot_band_h=7.0, foot_inset=6.0, foot_h=5.0,
        ribs_long=(0.12, 0.30, 0.5), ribs_short=(0.25,), rib_t=4.0,
        grid_pitch=34.0,
    ),
    "crate": dict(
        wall=3.0, slope_deg=2.5, inner_r=7.0, outer_r=19.0, floor=5.0,
        lip_h=8.0, lip_round=1.5, in_round=1.5,   # thin flat rim
        tab_out=17.0, tab_hw=54.0, tab_t=6.0,     # handle tabs on the short ends (flush with the rim top)
        tab_bars=(7.0, 2.0), tab_win_y=(-50.0, -20.0, -16.0, 16.0, 20.0, 50.0),  # inner / outer bar, windows
        irib_pitch=45.0, irib_t=4.0, irib_d=1.5,  # shallow vertical ribs on the inner walls
        bands=(0.84, 0.75, 0.66, 0.57, 0.30), band_h=3.5, band_out=0.97,
        ribs_long=7, ribs_short=4, rib_t=3.5,
        grid_short=(0.10, 0.17),
        foot_inset=7.0, foot_h=8.0,
        grid_pitch=36.0,
    ),
}

SEG = 6  # vertices per corner arc (minus one)


def params_for(bin_name, overrides=None):
    p = dict(REAL[bin_name])
    p.update(STYLE_DEFAULTS[STYLE_OF[bin_name]])
    p["style"] = STYLE_OF[bin_name]
    p.update(overrides or {})
    return p


# ---------------------------------------------------------------- geometry helpers
def rrect(hx, hy, r, z, seg=SEG, edge_y=None):
    """Rounded rectangle loop, CCW, (seg+1) points per corner; edge_y(hy, r) -> increasing y values of extra points
    on the short ends (x = +-hx), the same count for every loop of a sweep."""
    r = max(0.3, min(r, hx - 0.1, hy - 0.1))
    pts = []
    for i, (cx, cy, a0) in enumerate(((hx - r, hy - r, 0), (-hx + r, hy - r, 90),
                                      (-hx + r, -hy + r, 180), (hx - r, -hy + r, 270))):
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
        if edge_y and i == 1:
            pts += [(-hx, y, z) for y in reversed(edge_y(hy, r))]
    if edge_y:
        pts += [(hx, y, z) for y in edge_y(hy, r)]
    return pts


def _bow_edge(y0):
    """Extra short-end points for a bowed end: straight for |y| < y0, then 3 steps to the corner arc."""
    def ys(hy, r):
        half = [y0 + (hy - r - y0) * k / 3 for k in (0, 1, 2)]
        return [-y for y in reversed(half)] + half
    return ys


def profile_loops(F, p, prof):
    """The swept loops (one per profile point, mm). Corner radius grows with the offset from the inner rim edge up
    to outer_r; outer loops on the short ends bow in toward the corners by p['bow'] (large tote)."""
    loops = []
    bow, y0, outer_r = p.get("bow", 0.0), p.get("bow_y0", 0.0), p.get("outer_r")
    for dx, dy, z in prof:
        r = F.ir + 0.5 * (dx + dy)
        if outer_r is not None and dx + dy > 0:
            r = min(r, max(outer_r, F.ir))
        hx, hy = F.ihx + dx, F.ihy + dy
        pts = rrect(hx, hy, r, z, edge_y=_bow_edge(y0) if bow else None)
        if bow and dx > 0:
            w = min(1.0, dx / F.ox)
            pts = [(x - math.copysign(bow * w * min(1.0, max(0.0, (abs(y) - y0) / (hy - y0))), x), y, zz)
                   for x, y, zz in pts]
        loops.append(pts)
    return loops


def hexa_faces():
    """Faces of a box given as 8 corners: bottom quad then top quad, each CCW seen from above."""
    return ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def box(x0, x1, y0, y1, z0, z1):
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]


class Boxes(list):
    """Feature boxes [(kind, 8 corners)] collected by the style builders."""

    def add(self, kind, corners):
        self.append((kind, corners))


class Frame:
    """Inner-rim geometry shared by the style builders (mm)."""

    def __init__(self, p):
        self.D = p["depth"]
        self.ihx, self.ihy = p["inner"][0] / 2, p["inner"][1] / 2
        self.ox = (p["outer"][0] - p["inner"][0]) / 2   # rim overhang on the short ends
        self.oy = (p["outer"][1] - p["inner"][1]) / 2   # ... on the long sides
        self.s = self.D * math.tan(math.radians(p["slope_deg"]))
        self.t = p["wall"]
        self.ir = p["inner_r"]

    def skin(self, z, extra=0.0):
        """Outer wall offset (dx = dy) at height z."""
        return self.t + extra - self.s * (1 - z / self.D)

    def rib(self, boxes, side, pos, z0, z1, th, out, kind="rib"):
        """Vertical rib on the outer wall. side: '+x','-x','+y','-y'; pos along the wall;
        out = absolute offset of the rib face beyond the inner rim (mm)."""
        ax = side[1]
        sg = 1 if side[0] == "+" else -1
        h = self.ihx if ax == "x" else self.ihy
        pts = []
        for z in (z0, z1):
            a = h + self.skin(z) - 1.0
            b = h + out
            for (u, w) in ((a, pos - th / 2), (b, pos - th / 2), (b, pos + th / 2), (a, pos + th / 2)):
                pts.append((sg * u, w, z) if ax == "x" else (w, sg * u, z))
        if (ax == "x") == (sg > 0):  # keep quads CCW from above
            pts = [pts[i] for i in (0, 3, 2, 1, 4, 7, 6, 5)]
        boxes.add(kind, pts)


# ---------------------------------------------------------------- profiles
def lip(F, p, out_x, out_y):
    """Inner round, flat rim top, rounded outer edge, down to the lip bottom."""
    D, hl = F.D, p["lip_h"]
    rl = min(p.get("lip_round", 2.5), hl / 2)
    ri = min(p.get("in_round", 1.5), rl + 1.0)
    return [(0.0, 0.0, D - ri), (ri, ri, D), (out_x - rl, out_y - rl, D), (out_x, out_y, D - rl),
            (out_x, out_y, D - hl), (F.skin(D - hl), F.skin(D - hl), D - hl)]


def band(F, z_top, h, bx, by):
    return [(F.skin(z_top), F.skin(z_top), z_top), (bx, by, z_top),
            (bx, by, z_top - h), (F.skin(z_top - h), F.skin(z_top - h), z_top - h)]


def base(F, p, z_bot):
    """Outer wall down to the floor bottom, then a stepped-in foot."""
    sk = F.skin(z_bot)
    fi, fh, ring = p["foot_inset"], p["foot_h"], p.get("foot_ring", 6.0)
    a = sk - fi - ring
    return [(sk, sk, z_bot), (sk - fi, sk - fi, z_bot), (sk - fi, sk - fi, z_bot - fh),
            (a, a, z_bot - fh), (a, a, z_bot)]


def outside_tote(F, p, pr, ox, oy):
    """Band under the lip, foot band, base (tote and stack)."""
    D = F.D
    zb = D - p["lip_h"] - p["band_gap"]
    pr += band(F, zb, p["band_h"], ox * p["band_out"], oy * p["band_out"])
    zf = -p["floor"] + p["foot_band_h"]
    bo = 0.6
    pr += [(F.skin(zf), F.skin(zf), zf), (ox * bo, oy * bo, zf - p["foot_band_h"] * 0.6),
           (ox * bo, oy * bo, -p["floor"])]
    return pr + base(F, p, -p["floor"])[1:]


def profile_tote(F, p):
    pr = [(-F.s, -F.s, 0.0)] + lip(F, p, F.ox, F.oy)
    return outside_tote(F, p, pr, F.ox, F.oy)


def profile_large(F, p):
    """Long sides: flat rim, rounded outer edge. Short ends: flat inner rim, then a lower outer band (double rim)."""
    D, ri, hl = F.D, p["in_round"], p["lip_h"]
    fx, fy = p["rim_flat"]
    bd = p["band_drop"]
    pr = [(-F.s, -F.s, 0.0), (0.0, 0.0, D - ri), (ri, ri, D), (fx, fy, D),
          (fx + 3.5, F.oy - 1.0, D - bd + 1.0), (fx + 4.5, F.oy - 0.6, D - bd),
          (F.ox - 1.0, F.oy - 0.3, D - bd - 0.3), (F.ox, F.oy, D - bd - 2.0), (F.ox, F.oy, D - hl),
          (F.skin(D - hl), F.skin(D - hl), D - hl)]
    zb = D - hl - p["band_gap"]
    pr += band(F, zb, p["band_h"], F.ox * p["band_out"], F.oy * p["band_out"])
    zf = -p["floor"] + p["foot_band_h"]
    pr += band(F, zf, p["foot_band_h"], F.ox * p["band_out"], F.oy * p["band_out"])[:3]
    return pr + base(F, p, -p["floor"])[1:]


def profile_stack(F, p):
    """Floor and inner wall as a plain tote (wall from the floor edge at -s up to the rim edge); near the top a
    shelf sticks out of the wall: its underside, its inner edge (ledge_in), the sloping ledge, the step, the
    flange. Seen from the top camera this is the real flange / step / ledge."""
    D = F.D
    wx, wy = p["ledge_in"]
    sw, sd = p["step"]
    (lx, ly), ld = p["ledge"]
    zu = D - p["ledge_z"] - p["shelf_t"]  # shelf underside
    w = -F.s * (1 - zu / D)               # wall offset there
    pr = [(-F.s, -F.s, 0.0), (w, w, zu), (-wx, -wy, zu), (-wx, -wy, D - p["ledge_z"]), (-lx, -ly, D - ld),
          (-sw, -sw, D - ld), (-sw, -sw, D - sd), (0.0, 0.0, D - sd)] + lip(F, p, F.ox, F.oy)
    return outside_tote(F, p, pr, F.ox, F.oy)


def profile_crate(F, p):
    """Thin flat rim (the tabs on the short ends are boxes, see features_crate), recessed ribbed outer skin."""
    D = F.D
    ox = F.ox - p["tab_out"]
    pr = [(-F.s, -F.s, 0.0)] + lip(F, p, ox, F.oy)
    for f in p["bands"]:
        pr += band(F, D * f, p["band_h"], ox * p["band_out"], F.oy * p["band_out"])
    zf = 0.12 * D
    pr += band(F, zf, zf + p["floor"], ox * p["band_out"], F.oy * p["band_out"])[:3]
    return pr + base(F, p, -p["floor"])[1:]


# ---------------------------------------------------------------- features
def spread(n, half, margin):
    if n == 1:
        return [0.0]
    a = -half + margin
    return [a + i * (2 * (half - margin)) / (n - 1) for i in range(n)]


def features_tote(bx, F, p):
    D = F.D
    zt = D - p["lip_h"] + 0.5
    z0 = -p["floor"] + p["foot_band_h"] * 0.5
    for f in p["ribs_long"]:
        xs = (0.0,) if f >= 0.5 else (-F.ihx * (1 - 2 * f), F.ihx * (1 - 2 * f))
        for x in xs:
            for s in ("+y", "-y"):
                F.rib(bx, s, x, z0, zt, p["rib_t"], F.oy * 0.8)
    for f in p["ribs_short"]:
        for sy in (-1, 1):
            for s in ("+x", "-x"):
                F.rib(bx, s, sy * F.ihy * (1 - 2 * f), z0, zt, p["rib_t"], F.ox * 0.8)
    if p.get("fins"):  # grip fins under the short-end lip
        for y in spread(p["fins"], p["fin_span"] * F.ihy, 0):
            for s in ("+x", "-x"):
                F.rib(bx, s, y, zt - p["fin_h"], zt, p["fin_t"], F.ox * 0.8)


def features_large(bx, F, p):
    D = F.D
    zt = D - p["lip_h"] + 0.5
    zb = D - p["lip_h"] - p["band_gap"] - 0.5
    for x in spread(p["struts_long"], F.ihx, 0.09 * F.ihx * 2):   # struts between lip and band
        for s in ("+y", "-y"):
            F.rib(bx, s, x, zb, zt, p["strut_t"], F.oy * 0.8)
    for y in spread(p["struts_short"], F.ihy, 0.2 * F.ihy * 2):
        for s in ("+x", "-x"):
            F.rib(bx, s, y, zb, zt, p["strut_t"], F.ox * 0.7)
    z0 = -p["floor"] + p["foot_band_h"] - 0.5                      # full-height pillars
    for f in p["pillars_long"]:
        for sx in (-1, 1):
            for s in ("+y", "-y"):
                F.rib(bx, s, sx * F.ihx * (1 - 2 * f) if f < 0.5 else 0.0, z0, zb + 0.5, p["pillar_t"], F.oy * 0.8)
    for f in p["pillars_short"]:
        for sy in (-1, 1):
            for s in ("+x", "-x"):
                F.rib(bx, s, sy * F.ihy * (1 - 2 * f), z0, zb + 0.5, p["pillar_t"], F.ox * 0.7)


def cuts_large(F, p):
    """Handle slots through the short-end rim (boolean difference)."""
    a, b = p["slot_dx"]
    hw = p["slot_hw"]
    z0, z1 = F.D - p["lip_h"] - 1.0, F.D + 2.0
    return [("slot", box(sg * (F.ihx + a), sg * (F.ihx + b), -hw, hw, z0, z1)) for sg in (-1, 1)]


def features_stack(bx, F, p):
    features_tote(bx, F, {**p, "fins": 0})
    D = F.D
    wx, wy = p["ledge_in"]
    zt, zl = D - p["pad_z"], D - p["ledge_z"] - 1.0
    ls, ll = p["pad_len"]
    sw, px = p["step"][0], p["pocket_dx"][1]
    for sx in (-1, 1):
        for sy in (-1, 1):
            # on the long-side ledge, from the corner toward the middle
            bx.add("pad", box(sx * (F.ihx - ll), sx * (F.ihx - wx), sy * (F.ihy - wy), sy * (F.ihy - sw), zl, zt))
            # on the short-end ledge, between the wall and the corner pocket
            bx.add("pad", box(sx * (F.ihx - wx), sx * (F.ihx - px), sy * (F.ihy - ls), sy * (F.ihy - wy), zl, zt))


def cuts_stack(F, p):
    a, b = p["pocket_dx"]
    y0, y1 = p["pocket_y"]
    z0, z1 = F.D - p["ledge_z"] - p["shelf_t"] - 2.0, F.D - p["step"][1] + 0.5
    return [("pocket", box(sx * (F.ihx - a), sx * (F.ihx - b), sy * y0, sy * y1, z0, z1))
            for sx in (-1, 1) for sy in (-1, 1)]


def features_crate(bx, F, p):
    D = F.D
    zt = D - p["lip_h"] + 0.5
    z0 = 0.12 * D - 0.5
    out = 0.93
    ox = F.ox - p["tab_out"]
    Fr = _Shrunk(F, ox)
    for x in spread(p["ribs_long"], F.ihx, 0.04 * F.ihx * 2):
        for s in ("+y", "-y"):
            Fr.rib(bx, s, x, z0, zt, p["rib_t"], F.oy * out)
    for y in spread(p["ribs_short"], F.ihy, 0.06 * F.ihy * 2):
        for s in ("+x", "-x"):
            Fr.rib(bx, s, y, z0, zt, p["rib_t"], ox * out)
    zg = D * p["bands"][-2]
    for f in p["grid_short"]:
        for sy in (-1, 1):
            for s in ("+x", "-x"):
                Fr.rib(bx, s, sy * F.ihy * (1 - 2 * f), zg, zt, p["rib_t"] * 0.8, ox * out)
    # handle tabs: a flat frame flush with the rim top, three windows
    zt, zb = D, D - p["tab_t"]
    hw, (bi, bo) = p["tab_hw"], p["tab_bars"]
    win = p["tab_win_y"]
    for sg in (-1, 1):
        x0, x1 = F.ihx + ox - 1.0, F.ihx + F.ox
        bx.add("tab", box(sg * x0, sg * (F.ihx + ox + bi), -hw, hw, zb, zt))          # inner bar
        bx.add("tab", box(sg * (x1 - bo), sg * x1, -hw, hw, zb, zt))                   # outer bar
        ys = [-hw] + list(win) + [hw]
        for k in range(0, len(ys), 2):                                                  # bars between windows
            bx.add("tab", box(sg * (F.ihx + ox + bi), sg * (x1 - bo), ys[k], ys[k + 1], zb, zt))
    # shallow vertical ribs on the inner walls, from the floor to just under the rim
    d, t = p["irib_d"], p["irib_t"] / 2
    for ax, h, n_half in (("x", F.ihx, F.ihy), ("y", F.ihy, F.ihx)):
        n = max(2, int(2 * n_half / p["irib_pitch"]))
        for pos in spread(n, n_half, p["irib_pitch"] / 2):
            for sg in (-1, 1):
                pts = []
                for z in (0.0, D - 3.0):
                    a = h - F.s * (1 - z / F.D) + 0.5   # just inside the wall surface
                    b = a - d - 0.5
                    for (u, w) in ((b, pos - t), (a, pos - t), (a, pos + t), (b, pos + t)):
                        pts.append((sg * u, w, z) if ax == "x" else (w, sg * u, z))
                if (ax == "x") == (sg < 0):
                    pts = [pts[i] for i in (0, 3, 2, 1, 4, 7, 6, 5)]
                bx.add("inner_rib", pts)


class _Shrunk:
    """Frame proxy with a smaller short-end overhang (the crate rim sits inside its tabs)."""

    def __init__(self, F, ox):
        self.__dict__.update(F.__dict__)
        self.ox = ox
        self._F = F

    def skin(self, z, extra=0.0):
        return self._F.skin(z, extra)

    def rib(self, boxes, side, pos, z0, z1, th, out, kind="rib"):
        return Frame.rib(self, boxes, side, pos, z0, z1, th, out, kind)


def bottom_grid(bx, F, p):
    """Grid of ribs under the floor, inside the foot ring, flush with the foot bottom."""
    zb = -p["floor"]
    zt, zl = zb + 0.5, zb - p["foot_h"]
    a = F.skin(zb) - p["foot_inset"] - p.get("foot_ring", 6.0) + 0.8
    ax, ay = F.ihx + a, F.ihy + a
    t = p.get("grid_t", 3.0) / 2
    nx = max(2, round(2 * ax / p["grid_pitch"]))
    ny = max(2, round(2 * ay / p["grid_pitch"]))
    for i in range(1, nx):
        x = -ax + i * 2 * ax / nx
        bx.add("grid", box(x - t, x + t, -ay, ay, zl, zt))
    for j in range(1, ny):
        y = -ay + j * 2 * ay / ny
        bx.add("grid", box(-ax, ax, y - t, y + t, zl, zt))


PROFILES = {"tote": profile_tote, "large": profile_large, "stack": profile_stack, "crate": profile_crate}
FEATURES = {"tote": features_tote, "large": features_large, "stack": features_stack, "crate": features_crate}
CUTS = {"large": cuts_large, "stack": cuts_stack}


# ---------------------------------------------------------------- plain geometry (no Blender)
def geometry(bin_name, overrides=None):
    """The model as point lists (mm): params, profile, swept loops, feature boxes and boolean cut boxes."""
    p = params_for(bin_name, overrides)
    F = Frame(p)
    prof = PROFILES[p["style"]](F, p)
    bx = Boxes()
    FEATURES[p["style"]](bx, F, p)
    bottom_grid(bx, F, p)
    cuts = CUTS[p["style"]](F, p) if p["style"] in CUTS else []
    return {"p": p, "F": F, "prof": prof, "loops": profile_loops(F, p, prof), "boxes": bx, "cuts": cuts}


# ---------------------------------------------------------------- build (Blender)
def _mesh_from_bm(bm, name):
    import bpy
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def _add_box(bm, corners):
    v = [bm.verts.new(c) for c in corners]
    for f in hexa_faces():
        bm.faces.new([v[i] for i in f])


def _cut(me, cuts, name):
    """Boolean the cut boxes (slots, pockets) out of the swept shell."""
    import bmesh
    import bpy
    bm = bmesh.new()
    for _, c in cuts:
        _add_box(bm, c)
    cutter_me = _mesh_from_bm(bm, name + "_cut")
    obj = bpy.data.objects.new(name + "_tmp", me)
    cutter = bpy.data.objects.new(name + "_cutter", cutter_me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.scene.collection.objects.link(cutter)
    mod = obj.modifiers.new("cut", "BOOLEAN")
    mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", cutter
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    bpy.data.objects.remove(obj)
    bpy.data.objects.remove(cutter)
    bpy.data.meshes.remove(me)
    bpy.data.meshes.remove(cutter_me)
    return out


def build_bin_mesh(bin_name, overrides=None, name=None):
    """Return a new bpy mesh (metres) for one of the four real bins."""
    import bmesh
    g = geometry(bin_name, overrides)
    name = name or bin_name
    bm = bmesh.new()
    loops = [[bm.verts.new(q) for q in lp] for lp in g["loops"]]
    n = len(loops[0])
    for a, b in zip(loops[:-1], loops[1:]):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    bm.faces.new(loops[0])
    bm.faces.new(list(reversed(loops[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = _mesh_from_bm(bm, name)
    if g["cuts"]:
        me = _cut(me, g["cuts"], name)
    bm = bmesh.new()
    bm.from_mesh(me)
    for _, c in g["boxes"]:
        _add_box(bm, c)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.scale(bm, vec=(1e-3, 1e-3, 1e-3), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    for poly in me.polygons:
        poly.use_smooth = False
        poly.material_index = 0
    return me




def collider_boxes(L, W, H, draft):
    """[(name, centre, size, euler)] in m / rad for a bin L x W inside the rim, H deep, walls sloped by draft (rad):
    a floor slab with its top at z = 0 and four walls leaning outward, their inner faces on the bin's inner walls,
    so long parts can lean on the walls as in the real bins."""
    t, dr = 0.01, draft
    tan = np.tan(dr)
    a0, b0 = L / 2 - H * tan, W / 2 - H * tan  # inner floor half sizes
    hl = H / 2 / np.cos(dr) + t  # half length along the wall, a bit past floor and rim
    off = H / 2 * tan + t / 2 / np.cos(dr)  # wall centre outside the floor contour at half height
    span_x, span_y = 2 * (a0 + H * tan + t), 2 * (b0 + H * tan + t)
    return [("floor", (0, 0, -t / 2), (span_x, span_y, t), (0, 0, 0)),
            ("wall_xn", (-a0 - off, 0, H / 2), (t, span_y, 2 * hl), (0, -dr, 0)),
            ("wall_xp", (a0 + off, 0, H / 2), (t, span_y, 2 * hl), (0, dr, 0)),
            ("wall_yn", (0, -b0 - off, H / 2), (span_x, t, 2 * hl), (dr, 0, 0)),
            ("wall_yp", (0, b0 + off, H / 2), (span_x, t, 2 * hl), (-dr, 0, 0))]


def sample_bin(name, tcfg, rng):
    """bin_cad overrides for one scene: the real sizes (bin_cad.REAL) scaled per axis by 1 +- tcfg.variation (outer and
    inner by the same factor, so the lip keeps its width), plus the collider geometry (m, rad)."""
    real, v = REAL[name], tcfg.get("variation", 0.03)
    fx, fy, fz = (float(rng.uniform(1 - v, 1 + v)) for _ in range(3))
    over = {"outer": (real["outer"][0] * fx, real["outer"][1] * fy),
            "inner": (real["inner"][0] * fx, real["inner"][1] * fy), "depth": real["depth"] * fz}
    p = params_for(name, over)
    geo = {"L": p["inner"][0] / 1000, "W": p["inner"][1] / 1000, "H": p["depth"] / 1000,
           "draft": np.deg2rad(p["slope_deg"]), "bottom": (p["floor"] + p["foot_h"]) / 1000}
    return over, geo


VALUES = {"gray": 0.5, "contrast": 0.15, "dust": 0.3, "strength": 0.6, "roughness": 0.5, "rough_var": 0.3,
          "rough_over": 0.7, "alpha": 1.0, "transmission": 0.0,
          # walls (every face not facing up) can be sharper than the floor; set() makes it = roughness if not given
          "wall_roughness": 0.5,
          # walls / floor can differ: gray multipliers (floor = inner floor only, walls = the rest incl. rim) and a
          # wall specular (set() makes wall_specular = specular if not given)
          "floor_gray_x": 1.0, "wall_gray_x": 1.0, "specular": 0.5, "wall_specular": 0.5,
          # floor grid (0 = off): cell and line width in m, groove darkening, groove relief, grid rotation (rad)
          "grid_cell": 0.01, "grid_line": 0.0, "grid_dark": 0.0, "grid_bump": 0.0, "grid_rot": 0.0,
          # wild pattern (0 = off): mix over the plastic look, its gray, scale (1/m), one weight per pattern
          "wild": 0.0, "wild_gray": 0.5, "wild_scale": 20.0, "w_checker": 0.0, "w_wave": 0.0, "w_voronoi": 0.0,
          "w_noise": 0.0}  # BinMaterial value nodes and their defaults


def glossy_material(mcfg, glossy_cfg, rng):
    """(glossy, material ranges) for one scene: with probability glossy_cfg.p the glossy ranges replace the type's
    (a shiny bin that mirrors the parts); base color, textures and alpha stay the type's."""
    g = glossy_cfg or {}
    if not g or rng.uniform() >= g.get("p", 0.0):
        return False, mcfg
    return True, {**mcfg, **{k: v for k, v in g.items() if k != "p"}}


class BinMaterial:
    """One material for the bin of every scene; set() picks textures and values for a scene.

    Only names and file paths are kept between scenes: Python references to Blender data (images, nodes) go stale
    when render_bin.py deletes objects (ReferenceError: StructRNA ... has been removed), so set() looks the
    material and its nodes up by name and loads the images again (check_existing: no reload from disk)."""

    def __init__(self, texture_dir, plastics, overlays):
        import bpy
        from pathlib import Path

        def first(d, *suffixes):
            for s in suffixes:
                hits = sorted(Path(d).glob(f"*_{s}.jpg"))
                if hits:
                    return hits[0]
            return None

        folder = Path(texture_dir)
        self.plastics = []
        for a in plastics:
            d = folder / a
            self.plastics.append({"color": first(d, "Color"), "rough": first(d, "Roughness", "Color"),
                                  "normal": first(d, "NormalGL")})
        self.overlays = [first(folder / a, "Opacity", "Color") for a in overlays]
        assert self.plastics and self.overlays and all(self.overlays) and all(
            all(p.values()) for p in self.plastics), f"bin textures missing in {folder}"

        mat = bpy.data.materials.new("bin_model")
        self.name = mat.name
        mat.use_nodes = True
        N, L = mat.node_tree.nodes, mat.node_tree.links
        bsdf = N["Principled BSDF"]

        def node(kind, **inputs):
            nd = N.new(kind)
            for k, v in inputs.items():
                nd.inputs[k].default_value = v
            return nd

        def math(op, a, b):
            nd = N.new("ShaderNodeMath")
            nd.operation = op
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    nd.inputs[i].default_value = v
                else:
                    L.new(v, nd.inputs[i])
            return nd.outputs[0]

        def value(v=0.0):
            nd = N.new("ShaderNodeValue")
            nd.outputs[0].default_value = v
            return nd

        coord = N.new("ShaderNodeTexCoord")
        maps = {}
        for key in ("plastic", "overlay"):
            mp = maps[key] = N.new("ShaderNodeMapping")
            mp.name = f"map_{key}"
            L.new(coord.outputs["Object"], mp.inputs["Vector"])
        tex = {}
        for key, mp in (("color", maps["plastic"]), ("rough", maps["plastic"]), ("normal", maps["plastic"]),
                        ("overlay", maps["overlay"])):
            t = tex[key] = N.new("ShaderNodeTexImage")
            t.name = f"tex_{key}"
            t.projection, t.projection_blend = "BOX", 0.3
            L.new(mp.outputs["Vector"], t.inputs["Vector"])

        v = {}
        for k in VALUES:
            v[k] = value()
            v[k].name = f"value_{k}"
        bw = N.new("ShaderNodeRGBToBW")
        L.new(tex["color"].outputs["Color"], bw.inputs["Color"])
        # color = gray * (1 + contrast * (2 * tex - 1)), then towards the dust gray where the overlay is
        mod = math("ADD", math("MULTIPLY", math("SUBTRACT", math("MULTIPLY", bw.outputs[0], 2.0), 1.0),
                               v["contrast"].outputs[0]), 1.0)
        col = math("MULTIPLY", mod, v["gray"].outputs[0])
        ov = N.new("ShaderNodeRGBToBW")
        L.new(tex["overlay"].outputs["Color"], ov.inputs["Color"])
        m = math("MINIMUM", math("MULTIPLY", ov.outputs[0], v["strength"].outputs[0]), 1.0)
        inv = math("SUBTRACT", 1.0, m)
        col = math("ADD", math("MULTIPLY", col, inv), math("MULTIPLY", v["dust"].outputs[0], m))
        # Floor grid: thin grooves on the inner floor only (object z ~ 0, facing up), like the ribbed underside of the
        # real totes showing through their bottom; darker (dirt in the grooves) and slightly recessed.
        geo = N.new("ShaderNodeNewGeometry")
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(coord.outputs["Object"], sep.inputs["Vector"])
        nz = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Normal"], nz.inputs["Vector"])
        floor = math("MULTIPLY", math("GREATER_THAN", nz.outputs["Z"], 0.9),
                     math("LESS_THAN", math("ABSOLUTE", sep.outputs["Z"], 0.0), 0.003))
        rot = v["grid_rot"].outputs[0]
        cs, sn = math("COSINE", rot, 0.0), math("SINE", rot, 0.0)
        gx, gy = sep.outputs["X"], sep.outputs["Y"]
        u = math("ADD", math("MULTIPLY", gx, cs), math("MULTIPLY", gy, sn))
        w = math("SUBTRACT", math("MULTIPLY", gy, cs), math("MULTIPLY", gx, sn))
        half = math("DIVIDE", math("DIVIDE", v["grid_line"].outputs[0], v["grid_cell"].outputs[0]), 2.0)

        def groove(t):  # 1 on a grid line, 0 between: distance to the nearest line in cells, against half the width
            f = math("FRACT", math("DIVIDE", t, v["grid_cell"].outputs[0]), 0.0)
            dist = math("MINIMUM", f, math("SUBTRACT", 1.0, f))
            return math("LESS_THAN", dist, half)

        line = math("MULTIPLY", math("MAXIMUM", groove(u), groove(w)), floor)
        col = math("MULTIPLY", col, math("SUBTRACT", 1.0, math("MULTIPLY", line, v["grid_dark"].outputs[0])))
        # Wild pattern: one of checker / stripes / cells / noise over the whole bin, in a share of scenes
        wmap = N.new("ShaderNodeMapping")
        wmap.name = "map_wild"
        L.new(coord.outputs["Object"], wmap.inputs["Vector"])
        pats = []
        for kind, out, key in (("ShaderNodeTexChecker", "Fac", "w_checker"), ("ShaderNodeTexWave", "Fac", "w_wave"),
                               ("ShaderNodeTexVoronoi", "Distance", "w_voronoi"), ("ShaderNodeTexNoise", "Fac", "w_noise")):
            t = N.new(kind)
            L.new(wmap.outputs["Vector"], t.inputs["Vector"])
            L.new(v["wild_scale"].outputs[0], t.inputs["Scale"])
            pats.append(math("MULTIPLY", t.outputs[out], v[key].outputs[0]))
        pat = math("ADD", math("ADD", pats[0], pats[1]), math("ADD", pats[2], pats[3]))
        wild_col = math("MULTIPLY", math("MINIMUM", math("MULTIPLY", pat, 1.6), 1.0), v["wild_gray"].outputs[0])
        col = math("ADD", math("MULTIPLY", col, math("SUBTRACT", 1.0, v["wild"].outputs[0])),
                   math("MULTIPLY", wild_col, v["wild"].outputs[0]))
        # floor / wall gray multipliers (floor: the inner floor, z ~ 0 facing up)
        col = math("MULTIPLY", col, math("ADD", v["wall_gray_x"].outputs[0],
                                         math("MULTIPLY", math("SUBTRACT", v["floor_gray_x"].outputs[0],
                                                               v["wall_gray_x"].outputs[0]), floor)))
        L.new(col, bsdf.inputs["Base Color"])
        rbw = N.new("ShaderNodeRGBToBW")
        L.new(tex["rough"].outputs["Color"], rbw.inputs["Color"])
        up = math("GREATER_THAN", nz.outputs["Z"], 0.9)  # floor (and rim top): roughness; walls: wall_roughness
        base_rough = math("ADD", v["wall_roughness"].outputs[0],
                          math("MULTIPLY", math("SUBTRACT", v["roughness"].outputs[0], v["wall_roughness"].outputs[0]),
                               up))
        rough = math("ADD", base_rough,
                     math("MULTIPLY", math("SUBTRACT", rbw.outputs[0], 0.5), v["rough_var"].outputs[0]))
        rough = math("ADD", math("MULTIPLY", rough, inv), math("MULTIPLY", v["rough_over"].outputs[0], m))
        L.new(rough, bsdf.inputs["Roughness"])
        spec = math("ADD", v["wall_specular"].outputs[0],
                    math("MULTIPLY", math("SUBTRACT", v["specular"].outputs[0], v["wall_specular"].outputs[0]), up))
        L.new(spec, bsdf.inputs["Specular IOR Level"])
        nm = node("ShaderNodeNormalMap", Strength=0.2)
        nm.name = "normal_map"
        L.new(tex["normal"].outputs["Color"], nm.inputs["Color"])
        bump = N.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.003  # grooves shaded by the light direction, not painted on
        L.new(math("MULTIPLY", math("SUBTRACT", 1.0, line), v["grid_bump"].outputs[0]), bump.inputs["Height"])
        L.new(nm.outputs["Normal"], bump.inputs["Normal"])
        L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        L.new(v["alpha"].outputs[0], bsdf.inputs["Alpha"])
        L.new(v["transmission"].outputs[0], bsdf.inputs["Transmission Weight"])  # translucent plastic (needs
        # transmission bounces); alpha only lets the background show through

    def material(self):
        import bpy
        return bpy.data.materials[self.name]

    def set(self, mcfg, rng, wild=None):
        """Textures, projection and values for one scene, from a type's material ranges (glossy_material first).
        wild: {p, mix, gray, scale}: in this share of scenes one procedural pattern (checker, stripes, cells, noise)
        covers the bin; self.wild says whether it did."""
        def r(key, default):
            return float(draw(rng, mcfg.get(key, default)))

        import bpy

        def image(path):
            im = bpy.data.images.load(str(path), check_existing=True)
            im.colorspace_settings.name = "Non-Color"
            return im

        N = self.material().node_tree.nodes
        pl = self.plastics[int(rng.integers(len(self.plastics)))]
        for key in ("color", "rough", "normal"):
            N[f"tex_{key}"].image = image(pl[key])
        N["tex_overlay"].image = image(self.overlays[int(rng.integers(len(self.overlays)))])
        for key, tile in (("plastic", r("texture_tile_m", 0.3)), ("overlay", r("overlay_tile_m", 0.25))):
            mp = N[f"map_{key}"]
            mp.inputs["Location"].default_value = rng.uniform(0, 10, 3)
            mp.inputs["Scale"].default_value = [1 / tile] * 3
            mp.inputs["Rotation"].default_value = [0, 0, rng.uniform(0, 2 * np.pi)]
        for key, default in VALUES.items():
            N[f"value_{key}"].outputs[0].default_value = r(key, default)
        if "wall_roughness" not in mcfg:
            N["value_wall_roughness"].outputs[0].default_value = N["value_roughness"].outputs[0].default_value
        N["normal_map"].inputs["Strength"].default_value = r("normal_strength", 0.2)
        if "wall_specular" not in mcfg:
            N["value_wall_specular"].outputs[0].default_value = N["value_specular"].outputs[0].default_value
        if "max_wall_gray" in mcfg:  # gray x wall_gray_x at most this: the widest ranges reached albedo 1.6 (glowing)
            g, wx = N["value_gray"].outputs[0], N["value_wall_gray_x"].outputs[0]
            wx.default_value = min(wx.default_value, mcfg["max_wall_gray"] / max(g.default_value, 1e-6))
        self.wild = bool(wild) and rng.uniform() < wild.get("p", 0.0)
        if self.wild:
            w = {**{k: 0.0 for k in ("w_checker", "w_wave", "w_voronoi", "w_noise")},
                 ("w_checker", "w_wave", "w_voronoi", "w_noise")[int(rng.integers(4))]: 1.0,
                 "wild": float(rng.uniform(*wild.get("mix", [0.6, 1.0]))),
                 "wild_gray": float(rng.uniform(*wild.get("gray", [0.1, 0.8]))),
                 "wild_scale": float(rng.uniform(*wild.get("scale", [5.0, 60.0])))}
            for key, val in w.items():
                N[f"value_{key}"].outputs[0].default_value = val
            N["map_wild"].inputs["Rotation"].default_value = rng.uniform(0, 2 * np.pi, 3)


PATTERNS = ("grid", "ribs", "brick", "diagonal", "coarse_fine")


def crate_layers(cfg, W, L, z_top, rng):
    """Boxes of the background crate grid for one scene: {material key: [(centre, size, z rotation)]} in m / rad.

    1-3 grid layers stacked below the bin bottom (z_top) with gaps between them, each with its own pattern (PATTERNS)
    and random pitch, rib width / height, offset and a slight turn, so deeper layers show through the slots; a dark
    back panel further down; sometimes a light plate on the top layer (the real logo plates). Pure numpy.
    Returns (boxes, the pattern of each layer, top first)."""
    def r(key, default):
        return float(draw(rng, cfg.get(key, default)))

    fs = cfg.get("floor_scale", 4)
    sx, sy = W * fs / 2, L * fs / 2
    pal = cfg.get("pallet")
    if pal and rng.uniform() < pal.get("p", 0.0):
        return pallet_layers(pal, sx, sy, z_top, rng), ["pallet"]
    n_layers = int(rng.integers(cfg.get("layers", [1, 3])[0], cfg.get("layers", [1, 3])[1] + 1))
    weights = cfg.get("pattern_weights", {}) or {}
    pw = np.array([float(weights.get(pn, 1.0)) for pn in PATTERNS])
    out, z, patterns = {}, z_top, []
    for li in range(n_layers):
        pattern = PATTERNS[int(rng.choice(len(PATTERNS), p=pw / pw.sum()))]
        patterns.append(pattern)
        rib, h = r("rib_mm", [8, 15]) / 1000, r("rib_height_mm", [10, 20]) / 1000
        px, py = (r("slot_mm", [30, 60]) / 1000 + rib, r("slot_mm", [30, 60]) / 1000 + rib)
        turn = np.deg2rad(r("turn_deg", [-3, 3])) + (np.pi / 4 if pattern == "diagonal" else 0.0)
        zc = z - h / 2
        half = max(sx, sy) * (1.5 if pattern == "diagonal" else 1.0)  # a turned layer still covers the footprint
        ox, oy = rng.uniform(0, px), rng.uniform(0, py)
        boxes = []
        xs = np.arange(-half + ox, half, px)
        ys = np.arange(-half + oy, half, py)
        if pattern in ("grid", "diagonal", "coarse_fine"):
            every = int(rng.integers(3, 6))
            for k, x in enumerate(xs):
                big = pattern == "coarse_fine" and k % every == 0
                boxes.append(((x, 0, zc - (h * 0.5 if big else 0)), (rib * (2.2 if big else 1), 2 * half,
                                                                      h * (2 if big else 1))))
            for k, y in enumerate(ys):
                big = pattern == "coarse_fine" and k % every == 0
                boxes.append(((0, y, zc - (h * 0.5 if big else 0)), (2 * half, rib * (2.2 if big else 1),
                                                                      h * (2 if big else 1))))
        elif pattern == "ribs":  # parallel ribs only, along x or y
            if rng.uniform() < 0.5:
                boxes += [((x, 0, zc), (rib, 2 * half, h)) for x in xs]
            else:
                boxes += [((0, y, zc), (2 * half, rib, h)) for y in ys]
        else:  # brick: long ribs along x, short cross ribs staggered by half a pitch from row to row
            px2 = px * 2
            for j, y in enumerate(ys):
                boxes.append(((0, y, zc), (2 * half, rib, h)))
                for x in np.arange(-half + ox + (px if j % 2 else 0), half, px2):
                    boxes.append(((x, y + py / 2, zc), (rib, py, h)))
        c, s_ = np.cos(turn), np.sin(turn)
        out[f"layer{li}"] = [((c * b[0] - s_ * b[1], s_ * b[0] + c * b[1], b[2]), size, turn) for b, size in boxes]
        z -= h + r("layer_gap_mm", [20, 120]) / 1000
    back = cfg.get("back_scale", 6)
    out["back"] = [((0, 0, z_top - r("back_depth_m", [0.15, 0.5])), (W * back, L * back, 0.004), 0.0)]
    if rng.uniform() < cfg.get("plate_p", 0.3):  # outside the bin footprint, on the top layer
        side = rng.choice([-1, 1])
        pxp = side * rng.uniform(W / 2 + 0.08, min(sx - 0.07, W / 2 + 0.3))
        out["plate"] = [((pxp, rng.uniform(-L / 2, L / 2), z_top + 0.0015),
                         (rng.uniform(0.08, 0.14), rng.uniform(0.03, 0.06), 0.003), 0.0)]
    return out, patterns


def pallet_layers(pal, sx, sy, z_top, rng):
    """The real pallet grid under the val bins (fitted on the real val scenes; real val and test
    use the same setup): one layer of ribs, x ribs at a fixed pitch and y ribs repeating every y_period_mm, then a
    solid dark plate (key "back") back_depth_m lower. pal: x_pitch_mm, x_rib_mm [[centre, width]], y_period_mm,
    y_ribs_mm [[centre, width], ...], height_mm, rib_scale (width factor range), turn_deg; offsets random."""
    def r(key, default):
        return float(draw(rng, pal.get(key, default)))

    h, k = r("height_mm", 25.0) / 1000, r("rib_scale", 1.0)
    turn = np.deg2rad(r("turn_deg", 0.0))
    half = max(sx, sy)
    zc = z_top - h / 2
    boxes = []
    px = pal["x_pitch_mm"] / 1000
    ox = rng.uniform(0, px)
    for c, w in pal["x_ribs_mm"]:
        for x in np.arange(-half + ox + c / 1000, half, px):
            boxes.append(((x, 0, zc), (k * w / 1000, 2 * half, h)))
    py = pal["y_period_mm"] / 1000
    oy = rng.uniform(0, py)
    for c, w in pal["y_ribs_mm"]:
        for y in np.arange(-half + oy + c / 1000, half, py):
            boxes.append(((0, y, zc), (2 * half, k * w / 1000, h)))
    c, s_ = np.cos(turn), np.sin(turn)
    out = {"layer0": [((c * b[0] - s_ * b[1], s_ * b[0] + c * b[1], b[2]), size, turn) for b, size in boxes]}
    back = pal.get("back_scale", 6) / 2
    out["back"] = [((0, 0, z_top - r("back_depth_m", 0.147)), (sx * back, sy * back, 0.025), 0.0)]
    return out


def build_crate_grid(layers, mats):
    """Blender objects (one per material key) from crate_layers(); mats: {key: bpy material}."""
    import bmesh
    import bpy
    from mathutils import Matrix

    objs = []
    for key, bx in layers.items():
        bm = bmesh.new()
        for c, s, turn in bx:
            m = np.diag([s[0], s[1], s[2], 1.0])
            rz = np.array([[np.cos(turn), -np.sin(turn), 0, 0], [np.sin(turn), np.cos(turn), 0, 0], [0, 0, 1, 0],
                           [0, 0, 0, 1]])
            m = rz @ m
            m[:3, 3] = c
            bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix(m.tolist()))
        mesh = bpy.data.meshes.new(f"crate_{key}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"crate_{key}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(mats[key])
        objs.append(obj)
    return objs
