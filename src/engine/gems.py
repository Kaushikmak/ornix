"""Parametric, watertight gemstone cut generators (11 cuts) and contour helpers."""

from __future__ import annotations

import math

import bmesh
import bpy

from src.engine.materials import MM


def _contour_point(cut: str, angle: float, half_w: float, half_l: float) -> tuple[float, float]:
    """Return (x, y) on the gemstone girdle contour in meters for CCW angle in [0, 2*pi)."""
    ca = math.cos(angle)
    sa = math.sin(angle)

    if cut in ("emerald_step", "asscher", "princess"):
        chamfer_ratio = 0.34 if cut == "emerald_step" else (0.42 if cut == "asscher" else 0.08)
        cx = half_w * (1.0 - chamfer_ratio)
        cy = half_l - (half_w - cx)
        c_diag = (cx + cy) / math.sqrt(2.0)
        denom = max(
            abs(ca) / max(half_w, 1e-9),
            abs(sa) / max(half_l, 1e-9),
            (abs(ca) + abs(sa)) / max(c_diag * math.sqrt(2.0), 1e-9),
        )
        return ca / denom, sa / denom

    if cut == "cushion":
        # Superellipse pillow shape (n = 2.9)
        p = 2.9
        scale = (abs(ca) ** p + abs(sa) ** p) ** (-1.0 / p)
        return half_w * ca * scale, half_l * sa * scale

    if cut == "marquise":
        # Sharp pointed lens (vesica piscis) along Y
        x = half_w * math.copysign(ca * ca, ca)
        y = half_l * sa
        return x, y

    if cut == "pear":
        taper = 1.0 - 0.58 * max(0.0, sa) ** 1.35
        x = half_w * ca * taper
        y = half_l * sa - half_l * 0.06
        return x, y

    if cut == "trillion":
        # 3-cornered curved triangle with apex at +Y
        r = 0.70 / (1.0 - 0.30 * math.cos(3.0 * (angle - math.pi * 0.5)))
        return half_w * r * ca, half_l * r * sa - half_l * 0.10

    if cut == "heart":
        t = angle - math.pi * 0.5
        hx = -16.0 * (math.sin(t) ** 3)
        hy = 13.0 * math.cos(t) - 5.0 * math.cos(2.0 * t) - 2.0 * math.cos(3.0 * t) - math.cos(4.0 * t)
        # Normalize heart to [-half_w, half_w] x [-half_l, half_l]
        return half_w * (hx / 16.0), half_l * ((hy + 2.5) / 14.5)

    # round_brilliant, oval, cabochon -> smooth ellipse
    return half_w * ca, half_l * sa


def _contour_center(cut: str, half_w: float, half_l: float) -> tuple[float, float]:
    """Visual center inside the girdle for table/culet placement."""
    if cut == "pear":
        return (0.0, -half_l * 0.06)
    if cut == "trillion":
        return (0.0, -half_l * 0.08)
    if cut == "heart":
        return (0.0, half_l * 0.12)
    return (0.0, 0.0)


def gem_contour_xy(
    cut: str, length_mm: float, width_mm: float, n_points: int = 32
) -> list[tuple[float, float]]:
    """Sample ordered CCW (x, y) contour points in meters around the stone girdle."""
    hw = (width_mm * 0.5) * MM
    hl = (length_mm * 0.5) * MM
    return [
        _contour_point(cut, 2.0 * math.pi * i / n_points, hw, hl)
        for i in range(n_points)
    ]


def _make_brilliant_bmesh(
    bm: bmesh.types.BMesh,
    cut: str,
    length_m: float,
    width_m: float,
    depth_m: float,
) -> None:
    """Build a watertight 57-facet brilliant cut (round, oval, pear, marquise, cushion, heart, trillion)."""
    hw = width_m * 0.5
    hl = length_m * 0.5
    cx, cy = _contour_center(cut, hw, hl)

    girdle_h = max(0.00018, depth_m * 0.035)
    crown_h = depth_m * 0.30
    pav_h = depth_m * 0.665

    r_table = 0.55
    r_cmid = 0.77
    r_pmid = 0.42

    z_cmid = girdle_h * 0.5 + crown_h * ((1.0 - r_cmid * math.cos(math.pi / 8.0)) / (1.0 - r_table))
    z_pmid = -girdle_h * 0.5 - pav_h * (1.0 - r_pmid * math.cos(math.pi / 8.0))

    def pt(r_scale: float, angle: float, z: float) -> bmesh.types.BMVert:
        px, py = _contour_point(cut, angle, hw, hl)
        x = cx + (px - cx) * r_scale
        y = cy + (py - cy) * r_scale
        return bm.verts.new((x, y, z))

    table = [pt(r_table, 2.0 * math.pi * i / 8, girdle_h * 0.5 + crown_h) for i in range(8)]
    cmid = [pt(r_cmid, 2.0 * math.pi * (i + 0.5) / 8, z_cmid) for i in range(8)]
    gu = [pt(1.0, 2.0 * math.pi * j / 16, girdle_h * 0.5) for j in range(16)]
    gl = [pt(1.0, 2.0 * math.pi * j / 16, -girdle_h * 0.5) for j in range(16)]
    pmid = [pt(r_pmid, 2.0 * math.pi * (i + 0.5) / 8, z_pmid) for i in range(8)]
    culet = bm.verts.new((cx, cy, -girdle_h * 0.5 - pav_h))

    bm.faces.new(table)

    for i in range(8):
        i_next = (i + 1) % 8
        i_prev = (i - 1) % 8
        j0 = 2 * i
        j1 = (2 * i + 1) % 16
        j2 = (2 * i + 2) % 16

        bm.faces.new((table[i], cmid[i], table[i_next]))
        bm.faces.new((table[i], cmid[i_prev], gu[j0], cmid[i]))
        bm.faces.new((cmid[i], gu[j0], gu[j1]))
        bm.faces.new((cmid[i], gu[j1], gu[j2]))

    for j in range(16):
        jn = (j + 1) % 16
        bm.faces.new((gu[j], gl[j], gl[jn], gu[jn]))

    for i in range(8):
        i_prev = (i - 1) % 8
        j0 = 2 * i
        j1 = (2 * i + 1) % 16
        j2 = (2 * i + 2) % 16

        bm.faces.new((pmid[i], gl[j1], gl[j0]))
        bm.faces.new((pmid[i], gl[j2], gl[j1]))
        bm.faces.new((culet, pmid[i], gl[j0], pmid[i_prev]))


def _make_step_cut_bmesh(
    bm: bmesh.types.BMesh,
    cut: str,
    length_m: float,
    width_m: float,
    depth_m: float,
) -> None:
    """Build an authentic step-cut gemstone (emerald_step, asscher, princess)."""
    hw = width_m * 0.5
    hl = length_m * 0.5
    chamfer_ratio = 0.34 if cut == "emerald_step" else (0.42 if cut == "asscher" else 0.08)
    chamfer = min(hw, hl) * chamfer_ratio

    def oct_ring(sx: float, sy: float, c_scale: float, z: float) -> list[bmesh.types.BMVert]:
        x = hw * sx
        y = hl * sy
        c = chamfer * c_scale
        coords = [
            (x - c, y),
            (x, y - c),
            (x, -y + c),
            (x - c, -y),
            (-x + c, -y),
            (-x, -y + c),
            (-x, y - c),
            (-x + c, y),
        ]
        return [bm.verts.new((px, py, z)) for px, py in reversed(coords)]

    girdle_h = max(0.0002, depth_m * 0.04)
    crown_h = depth_m * 0.30
    pav_h = depth_m * 0.66

    c0 = oct_ring(1.0, 1.0, 1.0, girdle_h * 0.5)
    c1 = oct_ring(0.88, 0.90, 0.92, girdle_h * 0.5 + crown_h * 0.36)
    c2 = oct_ring(0.75, 0.78, 0.85, girdle_h * 0.5 + crown_h * 0.72)
    c3 = oct_ring(0.62, 0.66, 0.78, girdle_h * 0.5 + crown_h)

    p0 = oct_ring(1.0, 1.0, 1.0, -girdle_h * 0.5)
    p1 = oct_ring(0.84, 0.86, 0.90, -girdle_h * 0.5 - pav_h * 0.30)
    p2 = oct_ring(0.62, 0.66, 0.75, -girdle_h * 0.5 - pav_h * 0.60)
    p3 = oct_ring(0.34, 0.42, 0.55, -girdle_h * 0.5 - pav_h * 0.86)

    keel_y = max(0.0, (hl - hw) * 0.65)
    k_top = bm.verts.new((0.0, keel_y, -girdle_h * 0.5 - pav_h))
    k_bot = bm.verts.new((0.0, -keel_y, -girdle_h * 0.5 - pav_h))

    def bridge_rings(r_a: list[bmesh.types.BMVert], r_b: list[bmesh.types.BMVert]) -> None:
        n = len(r_a)
        for i in range(n):
            inext = (i + 1) % n
            bm.faces.new((r_a[i], r_a[inext], r_b[inext], r_b[i]))

    bm.faces.new(c3)
    bridge_rings(c0, c1)
    bridge_rings(c1, c2)
    bridge_rings(c2, c3)
    bridge_rings(p0, c0)
    bridge_rings(p1, p0)
    bridge_rings(p2, p1)
    bridge_rings(p3, p2)

    bm.faces.new((p3[7], p3[0], k_top))
    bm.faces.new((p3[0], p3[1], k_top))
    bm.faces.new((p3[1], p3[2], k_bot, k_top))
    bm.faces.new((p3[2], p3[3], k_bot))
    bm.faces.new((p3[3], p3[4], k_bot))
    bm.faces.new((p3[4], p3[5], k_bot))
    bm.faces.new((p3[5], p3[6], k_top, k_bot))
    bm.faces.new((p3[6], p3[7], k_top))


def _make_cabochon_bmesh(
    bm: bmesh.types.BMesh,
    length_m: float,
    width_m: float,
    depth_m: float,
) -> None:
    """Build a smooth polished domed cabochon with a crisp flat/beveled base."""
    hw = width_m * 0.5
    hl = length_m * 0.5
    n_seg = 64
    n_lat = 24

    dome_h = depth_m * 0.85
    base_h = depth_m * 0.15

    rings: list[list[bmesh.types.BMVert]] = []
    rings.append(
        [
            bm.verts.new(
                (
                    hw * 0.94 * math.cos(2.0 * math.pi * i / n_seg),
                    hl * 0.94 * math.sin(2.0 * math.pi * i / n_seg),
                    -base_h,
                )
            )
            for i in range(n_seg)
        ]
    )
    for lat in range(n_lat):
        phi = (math.pi * 0.5) * (lat / n_lat)
        r_f = math.cos(phi)
        z = dome_h * math.sin(phi)
        rings.append(
            [
                bm.verts.new(
                    (
                        hw * r_f * math.cos(2.0 * math.pi * i / n_seg),
                        hl * r_f * math.sin(2.0 * math.pi * i / n_seg),
                        z,
                    )
                )
                for i in range(n_seg)
            ]
        )

    apex = bm.verts.new((0.0, 0.0, dome_h))
    bottom_center = bm.verts.new((0.0, 0.0, -base_h))

    for i in range(n_seg):
        inext = (i + 1) % n_seg
        bm.faces.new((bottom_center, rings[0][inext], rings[0][i]))

    for r_idx in range(len(rings) - 1):
        ra, rb = rings[r_idx], rings[r_idx + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            f = bm.faces.new((ra[i], ra[inext], rb[inext], rb[i]))
            if r_idx >= 1:
                f.smooth = True

    top_ring = rings[-1]
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        f = bm.faces.new((top_ring[i], top_ring[inext], apex))
        f.smooth = True


def create_gemstone_object(
    cut: str,
    length_mm: float,
    width_mm: float,
    depth_mm: float,
    material: bpy.types.Material,
    name: str = "Ornix_Gemstone",
) -> bpy.types.Object:
    """Create a Blender mesh object for the specified cut and dimensions (in mm)."""
    bm = bmesh.new()
    lm, wm, dm = length_mm * MM, width_mm * MM, depth_mm * MM

    if cut in ("emerald_step", "asscher", "princess"):
        _make_step_cut_bmesh(bm, cut, lm, wm, dm)
    elif cut == "cabochon":
        _make_cabochon_bmesh(bm, lm, wm, dm)
    else:
        _make_brilliant_bmesh(bm, cut, lm, wm, dm)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)
    return obj
