"""High-detail sculpted Winged Dragon pendant archetype (and external motif GLB hook)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.gems import create_gemstone_object
from src.engine.materials import MM


def _add_spike(
    bm: bmesh.types.BMesh,
    base: Vector,
    tip: Vector,
    base_r: float,
    sides: int = 8,
) -> None:
    """Create a sharp sculpted horn, dorsal spine, or fang from base to tip."""
    axis = (tip - base)
    if axis.length < 1e-6:
        return
    t = axis.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = t.cross(ref).normalized()
    v = t.cross(u).normalized()

    mid = base.lerp(tip, 0.48)
    ring_b = [
        bm.verts.new(base + (u * math.cos(2.0 * math.pi * k / sides) + v * math.sin(2.0 * math.pi * k / sides)) * base_r)
        for k in range(sides)
    ]
    ring_m = [
        bm.verts.new(mid + (u * math.cos(2.0 * math.pi * k / sides) + v * math.sin(2.0 * math.pi * k / sides)) * (base_r * 0.52))
        for k in range(sides)
    ]
    v_tip = bm.verts.new(tip)
    v_bot = bm.verts.new(base - t * (base_r * 0.25))

    for k in range(sides):
        kn = (k + 1) % sides
        bm.faces.new((v_bot, ring_b[kn], ring_b[k])).smooth = True
        bm.faces.new((ring_b[k], ring_b[kn], ring_m[kn], ring_m[k])).smooth = True
        bm.faces.new((ring_m[k], ring_m[kn], v_tip)).smooth = True


def _add_scalloped_wing(
    bm: bmesh.types.BMesh,
    shoulder: Vector,
    finger_tips: list[Vector],
    sweep_tube_fn: Callable[..., None],
    catmull_fn: Callable[..., list[Vector]],
    membrane_z_offset: float = -0.35 * MM,
) -> None:
    """Build a ribbed dragon bat-wing with tapered bone spars and recessed scalloped webbing."""
    # Tapered bone spars radiating from shoulder to finger tips
    for idx, tip in enumerate(finger_tips):
        mid = shoulder.lerp(tip, 0.52) + Vector((0.0, 0.6 * MM, 0.35 * MM))
        pts = catmull_fn([shoulder, mid, tip], subdivisions=5, closed=False)
        r0 = (0.72 if idx == 0 else 0.52) * MM
        rm = (0.48 if idx == 0 else 0.34) * MM
        r1 = 0.18 * MM
        radii = [((1 - i / max(len(pts) - 1, 1)) ** 2) * r0 + 2 * (1 - i / max(len(pts) - 1, 1)) * (i / max(len(pts) - 1, 1)) * rm + ((i / max(len(pts) - 1, 1)) ** 2) * r1 for i in range(len(pts))]
        sweep_tube_fn(bm, pts, radii, n_sides=10, cap_start=True, cap_end=True)

    # Scalloped wing webbing panels between adjacent finger spars
    for idx in range(len(finger_tips) - 1):
        a = finger_tips[idx]
        b = finger_tips[idx + 1]
        # Scalloped inward curve between tips a and b
        scallop = a.lerp(b, 0.5) * 0.80 + shoulder * 0.20
        poly = [shoulder, a, scallop, b]
        # Build thin double-sided recessed membrane
        front = [bm.verts.new(p + Vector((0.0, 0.0, membrane_z_offset + 0.30 * MM))) for p in poly]
        back = [bm.verts.new(p + Vector((0.0, 0.0, membrane_z_offset - 0.30 * MM))) for p in poly]
        f_top = bm.faces.new(front)
        f_bot = bm.faces.new(list(reversed(back)))
        for k in range(len(poly)):
            kn = (k + 1) % len(poly)
            bm.faces.new((back[k], back[kn], front[kn], front[k])).smooth = True
        bmesh.ops.triangulate(bm, faces=[f_top, f_bot])


def build_winged_dragon_pendant(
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
    """Build a detailed sculpted winged dragon clutching a gemstone."""
    scale_f = max(0.75, min(1.8, float(custom_shape.get("height_mm", 28.0)) / 28.0))
    S = MM * scale_f
    extra_objs: list[bpy.types.Object] = []

    # 1. Centerpiece gemstone cradled in lower chest/claws
    gem_center = Vector((0.2 * S, -2.5 * S, 0.6 * S))
    include_gem = bool(custom_shape.get("include_main_gem", True))
    if include_gem:
        g_len = max(7.0, min(11.5, spec_gem.length_mm * 0.88)) * scale_f
        g_wid = max(5.5, min(8.8, spec_gem.width_mm * 0.88)) * scale_f
        g_dep = g_wid * 0.60
        gem_obj = create_gemstone_object(
            cut=spec_gem.cut,
            length_mm=g_len,
            width_mm=g_wid,
            depth_mm=g_dep,
            material=main_gem_mat,
            name="Ornix_Main_Gemstone",
        )
        gem_obj.location = gem_center
        collection.objects.link(gem_obj)
        extra_objs.append(gem_obj)
        # Bezel seat + 4 sharp claw prongs gripping the gem
        add_bezel_fn(bm, spec_gem.cut, g_len * 0.96, g_wid * 0.96, g_dep * 0.7, 0.55, gem_center + Vector((0.0, 0.0, -0.8 * S)))
        for ang_deg in (42, 138, 222, 318):
            ang = math.radians(ang_deg)
            rx = (g_wid * 0.52) * MM * math.cos(ang)
            ry = (g_len * 0.52) * MM * math.sin(ang)
            base = gem_center + Vector((rx * 1.15, ry * 1.15, -1.2 * S))
            mid = gem_center + Vector((rx * 1.08, ry * 1.08, 0.5 * S))
            tip = gem_center + Vector((rx * 0.86, ry * 0.86, 1.3 * S))
            pts = catmull_fn([base, mid, tip], subdivisions=4, closed=False)
            sweep_tube_fn(bm, pts, [0.55 * S, 0.45 * S, 0.16 * S] * (len(pts) // 3 + 1), n_sides=10, cap_start=True, cap_end=True)

    # 2. S-Curved Scaled Neck, Chest Spine & Coiled Tail
    spine_ctrl = [
        Vector((-1.2 * S, 9.2 * S, 1.6 * S)),   # Neck top behind skull
        Vector((2.6 * S, 8.2 * S, 1.3 * S)),    # Upper neck arch
        Vector((4.2 * S, 4.6 * S, 0.8 * S)),    # Mid neck curve
        Vector((2.2 * S, 0.6 * S, -0.4 * S)),   # Behind chest
        Vector((0.2 * S, -4.5 * S, -0.5 * S)),  # Behind gem
        Vector((-0.8 * S, -9.2 * S, 0.4 * S)),  # Tail loop down
        Vector((0.6 * S, -13.5 * S, 0.9 * S)),  # Tail sweep
        Vector((2.8 * S, -11.2 * S, 1.2 * S)),  # Tail curl tip
    ]
    spine_pts = catmull_fn(spine_ctrl, subdivisions=6, closed=False)
    spine_radii = []
    for i in range(len(spine_pts)):
        t = i / max(len(spine_pts) - 1, 1)
        if t < 0.45:
            r = (1.35 + 0.35 * math.sin(t * math.pi)) * S
        else:
            u = (t - 0.45) / 0.55
            r = (1.55 * (1.0 - u) + 0.25 * u) * S
        spine_radii.append(r)
    sweep_tube_fn(bm, spine_pts, spine_radii, n_sides=14, cap_start=True, cap_end=True)

    # Dorsal spikes along outer neck arch and tail
    for i in range(2, len(spine_pts) - 5, 3):
        p = spine_pts[i]
        out = Vector((p.x - 0.5 * S, p.y - 2.0 * S, 0.4 * S)).normalized()
        if p.y > 1.0 * S:
            _add_spike(bm, p + out * (spine_radii[i] * 0.6), p + out * (spine_radii[i] + 1.8 * S), 0.48 * S)

    # 3. Sculpted Dragon Head (Snout, Open Lower Jaw, Fangs, Horns, Diamond Eye)
    head_base = Vector((-1.2 * S, 9.2 * S, 1.6 * S))
    snout_tip = Vector((-5.2 * S, 7.6 * S, 2.1 * S))
    jaw_tip = Vector((-4.6 * S, 5.2 * S, 1.7 * S))

    upper_head = catmull_fn([head_base, Vector((-3.2 * S, 8.8 * S, 2.0 * S)), snout_tip], subdivisions=4, closed=False)
    sweep_tube_fn(bm, upper_head, [1.35 * S * (1 - 0.45 * i / max(len(upper_head) - 1, 1)) for i in range(len(upper_head))], n_sides=12)

    lower_jaw = catmull_fn([Vector((-1.5 * S, 7.6 * S, 1.3 * S)), Vector((-3.0 * S, 6.2 * S, 1.6 * S)), jaw_tip], subdivisions=4, closed=False)
    sweep_tube_fn(bm, lower_jaw, [0.85 * S * (1 - 0.45 * i / max(len(lower_jaw) - 1, 1)) for i in range(len(lower_jaw))], n_sides=10)

    # Sharp upper & lower fangs
    for fx in (-3.6, -4.4, -4.9):
        _add_spike(bm, Vector((fx * S, 7.3 * S, 1.9 * S)), Vector((fx * S, 6.2 * S, 1.8 * S)), 0.22 * S, sides=6)
    for fx in (-3.5, -4.3):
        _add_spike(bm, Vector((fx * S, 5.8 * S, 1.7 * S)), Vector((fx * S, 6.6 * S, 1.75 * S)), 0.18 * S, sides=6)

    # Sweeping dragon horns & brow crest
    for h_idx, (dy, dz, len_x, len_y) in enumerate([(0.6, 0.3, 4.2, 4.0), (0.1, -0.2, 4.8, 2.4), (-0.4, 0.1, 3.4, 1.4)]):
        h_pts = catmull_fn(
            [
                head_base + Vector((0.0, dy * S, dz * S)),
                head_base + Vector((len_x * 0.55 * S, (dy + len_y * 0.45) * S, (dz + 0.6) * S)),
                head_base + Vector((len_x * S, (dy + len_y) * S, (dz + 0.2) * S)),
            ],
            subdivisions=4,
            closed=False,
        )
        sweep_tube_fn(bm, h_pts, [0.55 * S * (1 - 0.78 * i / max(len(h_pts) - 1, 1)) for i in range(len(h_pts))], n_sides=10)

    # Deep-set sparkling eye gem
    eye_pos = Vector((-2.7 * S, 8.7 * S, 2.85 * S))
    eye_gem = create_gemstone_object("round_brilliant", 1.3 * scale_f, 1.3 * scale_f, 0.8 * scale_f, accent_mat, "Ornix_DragonEye")
    eye_gem.location = eye_pos
    collection.objects.link(eye_gem)
    extra_objs.append(eye_gem)
    add_bezel_fn(bm, "round_brilliant", 1.3 * scale_f, 1.3 * scale_f, 0.8 * scale_f, 0.35, eye_pos)

    # 4. Left & Right Outspread Ribbed Bat Wings
    left_shoulder = Vector((-2.6 * S, 2.2 * S, 0.4 * S))
    left_tips = [
        Vector((-11.8 * S, 10.8 * S, 0.6 * S)),
        Vector((-11.0 * S, 4.8 * S, 0.3 * S)),
        Vector((-9.2 * S, -0.8 * S, 0.2 * S)),
        Vector((-6.5 * S, -5.2 * S, 0.2 * S)),
    ]
    _add_scalloped_wing(bm, left_shoulder, left_tips, sweep_tube_fn, catmull_fn)

    right_shoulder = Vector((2.6 * S, 0.5 * S, 0.4 * S))
    right_tips = [
        Vector((11.5 * S, 4.2 * S, 0.6 * S)),
        Vector((10.6 * S, -2.5 * S, 0.3 * S)),
        Vector((8.4 * S, -7.8 * S, 0.2 * S)),
        Vector((5.2 * S, -10.8 * S, 0.2 * S)),
    ]
    _add_scalloped_wing(bm, right_shoulder, right_tips, sweep_tube_fn, catmull_fn)

    # Bridge left wing shoulder cleanly across behind the gem to spine
    bridge_pts = catmull_fn([left_shoulder, Vector((0.0, 0.8 * S, -0.5 * S)), right_shoulder], subdivisions=4, closed=False)
    sweep_tube_fn(bm, bridge_pts, [0.95 * S] * len(bridge_pts), n_sides=10)

    # 5. Solid Top Bail Post centered at (0, 12.2mm) above skull/neck so heavy bail sits centered
    top_x = 0.0
    top_y = 11.4 * S
    post_pts = [Vector((0.0, 8.2 * S, 1.0 * S)), Vector((0.0, top_y, 0.2 * S))]
    sweep_tube_fn(bm, post_pts, [0.85 * S, 0.75 * S], n_sides=10)
    return top_x, top_y, extra_objs
