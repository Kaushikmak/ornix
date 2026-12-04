"""Parametric jewellery motif archetypes (butterfly, crescent moon, star, lotus, snake, infinity, cross, crown, leaf)."""

from __future__ import annotations

import math
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.gems import create_gemstone_object
from src.engine.materials import MM


def _add_beveled_contour_plate(
    bm: bmesh.types.BMesh,
    pts_2d: list[tuple[float, float]],
    thickness_m: float,
    z_offset_m: float = 0.0,
    dome_m: float = 0.25 * MM,
) -> None:
    """Build a watertight, beveled, gently domed 3D plate from a closed CCW 2D contour."""
    area = sum(
        pts_2d[i][0] * pts_2d[(i + 1) % len(pts_2d)][1]
        - pts_2d[(i + 1) % len(pts_2d)][0] * pts_2d[i][1]
        for i in range(len(pts_2d))
    )
    if area < 0.0:
        pts_2d = list(reversed(pts_2d))

    cx = sum(p[0] for p in pts_2d) / len(pts_2d)
    cy = sum(p[1] for p in pts_2d) / len(pts_2d)
    bevel = min(0.24 * MM, thickness_m * 0.26)
    z_f = z_offset_m + thickness_m * 0.5
    z_b = z_offset_m - thickness_m * 0.5

    def ring(scale: float, z: float) -> list[bmesh.types.BMVert]:
        return [bm.verts.new((cx + (px - cx) * scale, cy + (py - cy) * scale, z)) for px, py in pts_2d]

    rb0 = ring(0.90, z_b)
    rb1 = ring(1.00, z_b + bevel)
    rt1 = ring(1.00, z_f - bevel)
    rt0 = ring(0.90, z_f)

    n = len(pts_2d)
    for ra, rb in ((rb0, rb1), (rb1, rt1), (rt1, rt0)):
        for i in range(n):
            inext = (i + 1) % n
            bm.faces.new((ra[i], ra[inext], rb[inext], rb[i])).smooth = True

    f_top = bm.faces.new(rt0)
    f_bot = bm.faces.new(list(reversed(rb0)))
    res_t = bmesh.ops.poke(bm, faces=[f_top])
    for v in res_t["verts"]:
        v.co.z += dome_m
    for f in res_t["faces"]:
        f.smooth = True
    res_b = bmesh.ops.poke(bm, faces=[f_bot])
    for v in res_b["verts"]:
        v.co.z -= dome_m
    for f in res_b["faces"]:
        f.smooth = True


def _add_accent_gem(
    bm: bmesh.types.BMesh,
    pos: Vector,
    d_mm: float,
    accent_mat: bpy.types.Material,
    add_bezel_fn: Callable[..., tuple[float, float]],
    collection: bpy.types.Collection,
    extra_objs: list[bpy.types.Object],
    name: str,
) -> None:
    stone = create_gemstone_object(
        cut="round_brilliant",
        length_mm=d_mm,
        width_mm=d_mm,
        depth_mm=d_mm * 0.62,
        material=accent_mat,
        name=name,
    )
    stone.location = pos + Vector((0.0, 0.0, 0.22 * MM))
    collection.objects.link(stone)
    extra_objs.append(stone)
    add_bezel_fn(bm, "round_brilliant", d_mm, d_mm, d_mm * 0.62, 0.40, stone.location)


def build_butterfly_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sculpted 4-wing butterfly pendant with filigree rims, veins, antennae, and optional gem body."""
    h_mm = float(custom_shape.get("height_mm", 20.0))
    scale = max(0.75, min(1.8, h_mm / 20.0))
    S = MM * scale
    extra_objs: list[bpy.types.Object] = []

    # 1. Central body (thorax + abdomen) & 2 curled antennae
    body_ctrl = [
        Vector((0.0, 4.2 * S, 0.9 * S)),
        Vector((0.0, 1.8 * S, 1.2 * S)),
        Vector((0.0, -1.2 * S, 0.9 * S)),
        Vector((0.0, -4.8 * S, 0.5 * S)),
    ]
    body_pts = catmull_fn(body_ctrl, subdivisions=4, closed=False)
    body_r = [0.85 * S, 1.05 * S, 0.72 * S, 0.42 * S]
    radii = [
        body_r[0] * (1 - i / max(len(body_pts) - 1, 1)) + body_r[-1] * (i / max(len(body_pts) - 1, 1))
        for i in range(len(body_pts))
    ]
    sweep_tube_fn(bm, body_pts, radii, n_sides=12)

    for sx in (-1.0, 1.0):
        ant = catmull_fn(
            [
                Vector((sx * 0.3 * S, 4.1 * S, 0.9 * S)),
                Vector((sx * 1.4 * S, 6.2 * S, 0.8 * S)),
                Vector((sx * 2.6 * S, 7.2 * S, 0.6 * S)),
            ],
            subdivisions=4,
            closed=False,
        )
        sweep_tube_fn(bm, ant, [0.34 * S, 0.24 * S, 0.18 * S] * (len(ant) // 3 + 1), n_sides=8)
        res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.35 * S, matrix=Matrix.Translation(ant[-1]))
        for v in res["verts"]:
            for f in v.link_faces:
                f.smooth = True

    # 2. Symmetric 4 Wings (2 large upper forewings + 2 smaller lower hindwings)
    upper_wing_half = [
        (0.5 * S, 1.8 * S),
        (3.8 * S, 5.4 * S),
        (8.6 * S, 7.6 * S),
        (10.8 * S, 6.2 * S),
        (10.2 * S, 2.8 * S),
        (7.4 * S, 0.2 * S),
        (3.2 * S, -0.3 * S),
        (0.5 * S, 0.2 * S),
    ]
    lower_wing_half = [
        (0.5 * S, -0.3 * S),
        (5.4 * S, -0.4 * S),
        (7.8 * S, -3.2 * S),
        (6.8 * S, -6.8 * S),
        (3.8 * S, -7.6 * S),
        (1.4 * S, -5.2 * S),
        (0.4 * S, -2.0 * S),
    ]

    for sx in (-1.0, 1.0):
        # Upper wing frame + recessed domed wing plate + vein
        u_pts_3d = catmull_fn([Vector((sx * x, y, 0.25 * S)) for x, y in upper_wing_half], subdivisions=3, closed=True)
        sweep_tube_fn(bm, u_pts_3d, [0.55 * S] * len(u_pts_3d), n_sides=10, cap_start=False, cap_end=False)
        _add_beveled_contour_plate(
            bm,
            [(sx * x, y) for x, y in upper_wing_half],
            thickness_m=0.85 * S,
            z_offset_m=-0.15 * S,
            dome_m=0.22 * S,
        )
        # Wing inner filigree vein
        vein_u = catmull_fn(
            [Vector((sx * 0.8 * S, 1.2 * S, 0.35 * S)), Vector((sx * 4.8 * S, 3.4 * S, 0.45 * S)), Vector((sx * 8.4 * S, 5.2 * S, 0.38 * S))],
            subdivisions=4,
            closed=False,
        )
        sweep_tube_fn(bm, vein_u, [0.36 * S] * len(vein_u), n_sides=8)

        # Lower wing frame + recessed domed wing plate + vein
        l_pts_3d = catmull_fn([Vector((sx * x, y, 0.20 * S)) for x, y in lower_wing_half], subdivisions=3, closed=True)
        sweep_tube_fn(bm, l_pts_3d, [0.50 * S] * len(l_pts_3d), n_sides=10, cap_start=False, cap_end=False)
        _add_beveled_contour_plate(
            bm,
            [(sx * x, y) for x, y in lower_wing_half],
            thickness_m=0.80 * S,
            z_offset_m=-0.20 * S,
            dome_m=0.18 * S,
        )
        vein_l = catmull_fn(
            [Vector((sx * 0.8 * S, -1.0 * S, 0.30 * S)), Vector((sx * 3.6 * S, -3.4 * S, 0.38 * S)), Vector((sx * 5.6 * S, -5.4 * S, 0.32 * S))],
            subdivisions=4,
            closed=False,
        )
        sweep_tube_fn(bm, vein_l, [0.32 * S] * len(vein_l), n_sides=8)

        # Accent diamond on upper & lower wing
        _add_accent_gem(
            bm, Vector((sx * 6.4 * S, 4.2 * S, 0.45 * S)), 1.7 * scale, accent_mat, add_bezel_fn, collection, extra_objs, f"Ornix_ButterflyWingU_{sx}"
        )
        _add_accent_gem(
            bm, Vector((sx * 4.2 * S, -4.4 * S, 0.40 * S)), 1.3 * scale, accent_mat, add_bezel_fn, collection, extra_objs, f"Ornix_ButterflyWingL_{sx}"
        )

    # 3. Optional center gemstone mounted on thorax
    if custom_shape.get("include_main_gem", True):
        g_pos = Vector((0.0, 0.8 * S, 1.3 * S))
        g_len = min(7.5, spec_gem.length_mm * 0.65) * scale
        g_wid = min(4.8, spec_gem.width_mm * 0.52) * scale
        main_gem = create_gemstone_object(spec_gem.cut, g_len, g_wid, g_wid * 0.60, main_gem_mat, "Ornix_Main_Gemstone")
        main_gem.location = g_pos
        collection.objects.link(main_gem)
        extra_objs.append(main_gem)
        add_bezel_fn(bm, spec_gem.cut, g_len, g_wid, g_wid * 0.60, 0.50, g_pos)

    # Center bail bridge connecting cleanly between upper wing arches
    top_y = 6.2 * S
    sweep_tube_fn(bm, [Vector((0.0, 3.8 * S, 0.7 * S)), Vector((0.0, top_y, 0.2 * S))], [0.65 * S, 0.55 * S], n_sides=10)
    return 0.0, top_y, extra_objs


def build_crescent_moon_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a smooth sculpted 3D crescent moon with optional nestled diamond accents."""
    h_mm = float(custom_shape.get("height_mm", 22.0))
    S = MM * max(0.75, min(1.8, h_mm / 22.0))
    extra_objs: list[bpy.types.Object] = []

    # Smooth crescent arc from top horn (+X, +Y) around left belly (-X) to bottom horn (+X, -Y)
    n_arc = 44
    r_arc = 9.4 * S
    pts: list[Vector] = []
    radii: list[float] = []
    for i in range(n_arc + 1):
        t = i / n_arc
        ang = math.radians(52.0 + 256.0 * t)
        pts.append(Vector((r_arc * math.cos(ang), r_arc * math.sin(ang), 0.0)))
        # Taper cleanly to sharp crescent horns at t=0 and t=1, thick belly at t=0.5
        radii.append((0.24 + 2.15 * (math.sin(math.pi * t) ** 0.85)) * S)

    sweep_tube_fn(bm, pts, radii, n_sides=18, cap_start=True, cap_end=True)

    # 3 sparkling diamond accents nestled cleanly along the front belly ridge
    for t_pos, d in [(0.34, 1.35), (0.50, 1.75), (0.66, 1.35)]:
        idx = int(round(t_pos * n_arc))
        p = pts[idx] + Vector((0.0, 0.0, radii[idx] * 0.85))
        _add_accent_gem(bm, p, d * (S / MM), accent_mat, add_bezel_fn, collection, extra_objs, f"Ornix_MoonGem_{idx}")

    if custom_shape.get("include_main_gem"):
        g_pos = Vector((0.8 * S, 0.0, 0.1 * S))
        g_d = min(6.2, spec_gem.width_mm * 0.65)
        g_obj = create_gemstone_object(spec_gem.cut, g_d, g_d, g_d * 0.60, main_gem_mat, "Ornix_Main_Gemstone")
        g_obj.location = g_pos
        collection.objects.link(g_obj)
        extra_objs.append(g_obj)
        add_bezel_fn(bm, spec_gem.cut, g_d, g_d, g_d * 0.60, 0.50, g_pos)
        sweep_tube_fn(bm, [pts[n_arc // 2], g_pos], [0.55 * S, 0.55 * S], n_sides=8)

    top_x, top_y = pts[0].x, pts[0].y
    return top_x, top_y, extra_objs


def build_star_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sculpted 5- or 8-pointed bevelled star pendant."""
    h_mm = float(custom_shape.get("height_mm", 20.0))
    S = MM * max(0.75, min(1.8, h_mm / 20.0))
    extra_objs: list[bpy.types.Object] = []
    n_points = 5
    r_outer = 10.0 * S
    r_inner = 4.3 * S

    pts_2d: list[tuple[float, float]] = []
    for k in range(n_points * 2):
        ang = math.pi * 0.5 + math.pi * k / n_points
        r = r_outer if k % 2 == 0 else r_inner
        pts_2d.append((r * math.cos(ang), r * math.sin(ang)))

    _add_beveled_contour_plate(bm, pts_2d, thickness_m=1.6 * S, dome_m=0.85 * S)
    if custom_shape.get("include_main_gem", True):
        g_d = 4.5 * (S / MM)
        g_pos = Vector((0.0, 0.0, 1.3 * S))
        g_obj = create_gemstone_object("round_brilliant", g_d, g_d, g_d * 0.62, main_gem_mat, "Ornix_Main_Gemstone")
        g_obj.location = g_pos
        collection.objects.link(g_obj)
        extra_objs.append(g_obj)
        add_bezel_fn(bm, "round_brilliant", g_d, g_d, g_d * 0.62, 0.45, g_pos)

    return 0.0, r_outer, extra_objs


def build_infinity_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a 3D braided lemniscate infinity pendant."""
    h_mm = float(custom_shape.get("height_mm", 22.0))
    S = MM * max(0.75, min(1.8, h_mm / 22.0))
    extra_objs: list[bpy.types.Object] = []
    n_pts = 72
    pts: list[Vector] = []
    for i in range(n_pts + 1):
        t = 2.0 * math.pi * i / n_pts
        denom = 1.0 + math.sin(t) ** 2
        x = (6.2 * S * math.sin(t) * math.cos(t)) / denom
        y = (10.5 * S * math.cos(t)) / denom
        z = 0.9 * S * math.sin(t)
        pts.append(Vector((x, y, z)))
    sweep_tube_fn(bm, pts, [1.05 * S] * len(pts), n_sides=14, cap_start=False, cap_end=False)

    if custom_shape.get("include_main_gem", True):
        g_d = 4.6 * (S / MM)
        g_pos = Vector((0.0, 0.0, 1.3 * S))
        g_obj = create_gemstone_object(spec_gem.cut, g_d, g_d, g_d * 0.62, main_gem_mat, "Ornix_Main_Gemstone")
        g_obj.location = g_pos
        collection.objects.link(g_obj)
        extra_objs.append(g_obj)
        add_bezel_fn(bm, spec_gem.cut, g_d, g_d, g_d * 0.62, 0.48, g_pos)

    return 0.0, 10.5 * S, extra_objs


def build_lotus_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sculpted multi-petal lotus flower pendant."""
    h_mm = float(custom_shape.get("height_mm", 20.0))
    S = MM * max(0.75, min(1.8, h_mm / 20.0))
    extra_objs: list[bpy.types.Object] = []

    petal_angles = [90, 52, 128, 18, 162]
    for idx, deg in enumerate(petal_angles):
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        p_len = (10.2 if idx == 0 else (9.2 if idx < 3 else 7.8)) * S
        p_w = (3.1 if idx == 0 else 2.6) * S
        # Local petal rotated along ang
        raw = [(0.0, -1.2 * S), (p_w, p_len * 0.45), (0.0, p_len), (-p_w, p_len * 0.45)]
        rot_2d = [(px * sa + py * ca, -px * ca + py * sa) for px, py in raw]
        _add_beveled_contour_plate(bm, rot_2d, thickness_m=1.2 * S, z_offset_m=(0.3 if idx == 0 else -0.2) * S, dome_m=0.35 * S)

    if custom_shape.get("include_main_gem", True):
        g_d = 4.8 * (S / MM)
        g_pos = Vector((0.0, -0.5 * S, 1.1 * S))
        g_obj = create_gemstone_object("round_brilliant", g_d, g_d, g_d * 0.62, main_gem_mat, "Ornix_Main_Gemstone")
        g_obj.location = g_pos
        collection.objects.link(g_obj)
        extra_objs.append(g_obj)
        add_bezel_fn(bm, "round_brilliant", g_d, g_d, g_d * 0.62, 0.45, g_pos)

    return 0.0, 10.2 * S, extra_objs


def build_cross_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sculpted flared jeweller's cross with optional center gem."""
    h_mm = float(custom_shape.get("height_mm", 24.0))
    S = MM * max(0.75, min(1.8, h_mm / 24.0))
    extra_objs: list[bpy.types.Object] = []

    pts = [
        (1.6 * S, 11.5 * S),
        (1.3 * S, 4.2 * S),
        (7.5 * S, 4.5 * S),
        (7.5 * S, 1.5 * S),
        (1.3 * S, 1.8 * S),
        (1.7 * S, -11.5 * S),
        (-1.7 * S, -11.5 * S),
        (-1.3 * S, 1.8 * S),
        (-7.5 * S, 1.5 * S),
        (-7.5 * S, 4.5 * S),
        (-1.3 * S, 4.2 * S),
        (-1.6 * S, 11.5 * S),
    ]
    _add_beveled_contour_plate(bm, pts, thickness_m=1.8 * S, dome_m=0.55 * S)
    if custom_shape.get("include_main_gem", True):
        g_d = 3.6 * (S / MM)
        g_pos = Vector((0.0, 3.0 * S, 1.45 * S))
        g_obj = create_gemstone_object("round_brilliant", g_d, g_d, g_d * 0.62, main_gem_mat, "Ornix_Main_Gemstone")
        g_obj.location = g_pos
        collection.objects.link(g_obj)
        extra_objs.append(g_obj)
        add_bezel_fn(bm, "round_brilliant", g_d, g_d, g_d * 0.62, 0.42, g_pos)

    return 0.0, 11.5 * S, extra_objs


def build_snake_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sinuous S-curved serpent pendant with diamond eyes."""
    h_mm = float(custom_shape.get("height_mm", 24.0))
    S = MM * max(0.75, min(1.8, h_mm / 24.0))
    extra_objs: list[bpy.types.Object] = []

    ctrl = [
        Vector((-2.8 * S, 10.2 * S, 1.1 * S)),
        Vector((-0.4 * S, 11.4 * S, 1.2 * S)),
        Vector((3.2 * S, 8.6 * S, 0.8 * S)),
        Vector((-3.4 * S, 3.2 * S, 0.5 * S)),
        Vector((3.6 * S, -2.8 * S, 0.6 * S)),
        Vector((-2.6 * S, -8.2 * S, 0.4 * S)),
        Vector((1.2 * S, -11.5 * S, 0.2 * S)),
    ]
    pts = catmull_fn(ctrl, subdivisions=6, closed=False)
    radii = []
    for i in range(len(pts)):
        t = i / max(len(pts) - 1, 1)
        r = (0.75 * S if t < 0.08 else (1.30 * S * (1.0 - 0.82 * ((t - 0.08) / 0.92))))
        radii.append(max(0.22 * S, r))
    sweep_tube_fn(bm, pts, radii, n_sides=14)

    _add_accent_gem(
        bm, Vector((-1.2 * S, 11.2 * S, 1.8 * S)), 1.2 * (S / MM), accent_mat, add_bezel_fn, collection, extra_objs, "Ornix_SnakeEye"
    )
    return -0.4 * S, 11.4 * S, extra_objs


def build_crown_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a sculpted royal crown pendant with gem-tipped spires."""
    h_mm = float(custom_shape.get("height_mm", 18.0))
    S = MM * max(0.75, min(1.8, h_mm / 18.0))
    extra_objs: list[bpy.types.Object] = []

    pts = [
        (-7.5 * S, -5.5 * S),
        (7.5 * S, -5.5 * S),
        (9.2 * S, 4.5 * S),
        (4.6 * S, -0.5 * S),
        (0.0, 7.2 * S),
        (-4.6 * S, -0.5 * S),
        (-9.2 * S, 4.5 * S),
    ]
    _add_beveled_contour_plate(bm, pts, thickness_m=1.7 * S, dome_m=0.45 * S)
    for px, py, d in [(-9.2 * S, 4.5 * S, 1.5), (0.0, 7.2 * S, 1.9), (9.2 * S, 4.5 * S, 1.5)]:
        _add_accent_gem(bm, Vector((px, py, 0.9 * S)), d * (S / MM), accent_mat, add_bezel_fn, collection, extra_objs, f"Ornix_CrownGem_{int(px*1000)}")

    return 0.0, 7.2 * S, extra_objs


def build_leaf_motif(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build a curved botanical leaf / feather pendant with raised midrib stem."""
    h_mm = float(custom_shape.get("height_mm", 22.0))
    S = MM * max(0.75, min(1.8, h_mm / 22.0))
    extra_objs: list[bpy.types.Object] = []

    leaf_pts = [
        (0.0, 10.5 * S),
        (3.8 * S, 5.2 * S),
        (5.0 * S, 0.0),
        (3.4 * S, -6.2 * S),
        (0.0, -10.8 * S),
        (-3.4 * S, -6.2 * S),
        (-5.0 * S, 0.0),
        (-3.8 * S, 5.2 * S),
    ]
    _add_beveled_contour_plate(bm, leaf_pts, thickness_m=1.3 * S, dome_m=0.45 * S)
    stem = catmull_fn([Vector((0.0, 10.8 * S, 0.6 * S)), Vector((0.3 * S, 0.0, 0.95 * S)), Vector((0.0, -10.8 * S, 0.4 * S))], subdivisions=4, closed=False)
    sweep_tube_fn(bm, stem, [0.45 * S, 0.65 * S, 0.25 * S] * (len(stem) // 3 + 1), n_sides=10)
    return 0.0, 10.8 * S, extra_objs


MOTIF_BUILDERS = {
    "butterfly": build_butterfly_motif,
    "crescent_moon": build_crescent_moon_motif,
    "moon": build_crescent_moon_motif,
    "star": build_star_motif,
    "lotus": build_lotus_motif,
    "flower": build_lotus_motif,
    "cross": build_cross_motif,
    "snake": build_snake_motif,
    "serpent": build_snake_motif,
    "crown": build_crown_motif,
    "leaf": build_leaf_motif,
    "feather": build_leaf_motif,
    "infinity": build_infinity_motif,
}


def match_motif_builder(name_or_prompt: str):
    """Return a matching parametric motif builder or None."""
    lower = name_or_prompt.lower().replace("-", " ").replace("_", " ")
    if "crescent" in lower or "moon" in lower:
        return "crescent_moon", build_crescent_moon_motif
    for key, fn in MOTIF_BUILDERS.items():
        if key in lower:
            return key, fn
    return None, None
