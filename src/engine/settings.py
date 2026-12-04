"""Parametric gemstone settings, multi-stone pendant designs, and bails."""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.custom_shape import build_custom_shape_geometry
from src.engine.gems import create_gemstone_object, gem_contour_xy
from src.engine.materials import MM
from src.schema import PendantSpec


def _sweep_closed_loop(
    bm: bmesh.types.BMesh,
    center_pts: list[Vector],
    profile_pts: list[tuple[float, float]],
) -> None:
    """Sweep a 2D (radial_offset, z_offset) closed cross-section around a closed XY loop."""
    n_path = len(center_pts)
    n_prof = len(profile_pts)
    rings: list[list[bmesh.types.BMVert]] = []

    for i in range(n_path):
        p_prev = center_pts[(i - 1) % n_path]
        p_curr = center_pts[i]
        p_next = center_pts[(i + 1) % n_path]

        tangent = (p_next - p_prev).normalized()
        outward = Vector((tangent.y, -tangent.x, 0.0)).normalized()
        up = Vector((0.0, 0.0, 1.0))

        ring = []
        for r_off, z_off in profile_pts:
            ring.append(bm.verts.new(p_curr + outward * r_off + up * z_off))
        rings.append(ring)

    for i in range(n_path):
        inext = (i + 1) % n_path
        ra, rb = rings[i], rings[inext]
        for j in range(n_prof):
            jnext = (j + 1) % n_prof
            f = bm.faces.new((ra[j], rb[j], rb[jnext], ra[jnext]))
            f.smooth = True


def _sweep_open_tube(
    bm: bmesh.types.BMesh,
    path_pts: list[Vector],
    radii: list[float],
    n_sides: int = 14,
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    """Sweep a variable-radius circular tube along an open 3D path using parallel transport."""
    n_pts = len(path_pts)
    rings: list[list[bmesh.types.BMVert]] = []

    t0 = (path_pts[1] - path_pts[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    normal = t0.cross(ref).normalized()
    binormal = t0.cross(normal).normalized()
    prev_t = t0

    for i in range(n_pts):
        if i == 0:
            t = t0
        elif i == n_pts - 1:
            t = (path_pts[i] - path_pts[i - 1]).normalized()
        else:
            t = (path_pts[i + 1] - path_pts[i - 1]).normalized()

        rot = prev_t.rotation_difference(t)
        normal = (rot @ normal).normalized()
        binormal = t.cross(normal).normalized()
        prev_t = t

        r = radii[i]
        ring = []
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            pos = path_pts[i] + (normal * math.cos(ang) + binormal * math.sin(ang)) * r
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    for i in range(n_pts - 1):
        ra, rb = rings[i], rings[i + 1]
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            f = bm.faces.new((ra[k], ra[knext], rb[knext], rb[k]))
            f.smooth = True

    if cap_start:
        c0 = bm.verts.new(path_pts[0] - t0 * (radii[0] * 0.45))
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            f = bm.faces.new((c0, rings[0][knext], rings[0][k]))
            f.smooth = True

    if cap_end:
        t_end = (path_pts[-1] - path_pts[-2]).normalized()
        mid_ring = []
        for k in range(n_sides):
            p = (rings[-1][k].co - path_pts[-1]) * 0.65 + path_pts[-1] + t_end * (radii[-1] * 0.55)
            mid_ring.append(bm.verts.new(p))
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            f = bm.faces.new((rings[-1][k], rings[-1][knext], mid_ring[knext], mid_ring[k]))
            f.smooth = True
        c1 = bm.verts.new(path_pts[-1] + t_end * (radii[-1] * 0.85))
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            f = bm.faces.new((mid_ring[k], mid_ring[knext], c1))
            f.smooth = True


def _add_gallery_ring(
    bm: bmesh.types.BMesh,
    contour_xy: list[tuple[float, float]],
    scale_xy: float,
    z: float,
    tube_r: float,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> None:
    pts = [Vector((x * scale_xy + offset_xy[0], y * scale_xy + offset_xy[1], z)) for x, y in contour_xy]
    n_prof = 12
    profile = [
        (tube_r * math.cos(2.0 * math.pi * i / n_prof), tube_r * math.sin(2.0 * math.pi * i / n_prof))
        for i in range(n_prof)
    ]
    _sweep_closed_loop(bm, pts, profile)


def _add_bezel_geometry(
    bm: bmesh.types.BMesh,
    cut: str,
    length_mm: float,
    width_mm: float,
    depth_mm: float,
    wall_mm: float,
    offset: Vector = Vector((0.0, 0.0, 0.0)),
) -> tuple[float, float]:
    """Add a contoured bezel around a stone. Returns (min_x, max_x, max_y) via (max_x, max_y)."""
    wall = wall_mm * MM
    n_pts = 56 if cut not in ("emerald_step", "asscher", "princess") else 40
    xy = gem_contour_xy(cut, length_mm, width_mm, n_points=n_pts)
    center_pts = [Vector((x * 1.005 + offset.x, y * 1.005 + offset.y, offset.z)) for x, y in xy]

    if cut == "cabochon":
        z_bot = -(depth_mm * 0.22) * MM
        z_top = (depth_mm * 0.24) * MM
        inward_lip = -0.25 * MM
    else:
        z_bot = -(depth_mm * 0.52) * MM
        z_top = (depth_mm * 0.10) * MM
        inward_lip = -0.22 * MM

    profile = [
        (inward_lip, z_top),
        (wall * 0.55, z_top + 0.12 * MM),
        (wall, z_top - 0.15 * MM),
        (wall * 0.95, z_bot + 0.15 * MM),
        (wall * 0.50, z_bot),
        (-0.20 * MM, z_bot),
        (-0.18 * MM, -0.15 * MM),
        (0.02 * MM, 0.02 * MM),
    ]
    _sweep_closed_loop(bm, center_pts, profile)
    return max(p.x for p in center_pts) + wall, max(p.y for p in center_pts) + wall


def _add_half_bezel_geometry(
    bm: bmesh.types.BMesh,
    cut: str,
    length_mm: float,
    width_mm: float,
    depth_mm: float,
    wall_mm: float,
    offset: Vector = Vector((0.0, 0.0, 0.0)),
) -> tuple[float, float]:
    """Open-ended C-channel tension half-bezel gripping the left and right flanks."""
    wall = wall_mm * MM
    n_pts = 64
    xy = gem_contour_xy(cut, length_mm, width_mm, n_points=n_pts)
    rail_r = max(0.32 * MM, wall * 0.48)
    z_lower = -(depth_mm * 0.48) * MM
    _add_gallery_ring(bm, xy, 0.96, -0.45 * MM, rail_r, (offset.x, offset.y))
    _add_gallery_ring(bm, xy, 0.72, z_lower, rail_r * 0.9, (offset.x, offset.y))

    # Build left and right C-bezel arcs wrapping +/-38 degrees around X flanks
    for side_angle in (0.0, math.pi):
        arc_pts: list[Vector] = []
        radii: list[float] = []
        for k in range(-6, 7):
            ang = side_angle + math.radians(k * 5.8)
            best = min(
                xy,
                key=lambda p: abs(((math.atan2(p[1], p[0]) - ang + math.pi) % (2.0 * math.pi)) - math.pi),
            )
            radial = Vector((best[0], best[1], 0.0)).normalized()
            r_len = math.hypot(best[0], best[1])
            arc_pts.append(
                offset + radial * (r_len + wall * 0.35) + Vector((0.0, 0.0, 0.10 * MM))
            )
            radii.append(wall * 0.65)
        _sweep_open_tube(bm, arc_pts, radii, n_sides=12)

    return (width_mm * 0.5) * MM + wall, (length_mm * 0.5) * MM + rail_r


def _add_prong_basket_geometry(
    bm: bmesh.types.BMesh,
    cut: str,
    length_mm: float,
    width_mm: float,
    depth_mm: float,
    prong_mm: float,
    num_prongs: int = 4,
    offset: Vector = Vector((0.0, 0.0, 0.0)),
) -> tuple[float, float]:
    """Add a 4-prong or 6-prong basket with upper/lower gallery rails."""
    prong_r = (prong_mm * 0.5) * MM
    n_pts = 56 if cut not in ("emerald_step", "asscher", "princess") else 40
    xy = gem_contour_xy(cut, length_mm, width_mm, n_points=n_pts)

    rail_r = max(0.30 * MM, prong_r * 0.78)
    z_upper = offset.z - 0.45 * MM
    z_lower = offset.z - (depth_mm * 0.52) * MM

    _add_gallery_ring(bm, xy, 0.98, z_upper, rail_r, (offset.x, offset.y))
    _add_gallery_ring(bm, xy, 0.72, z_lower, rail_r * 0.92, (offset.x, offset.y))

    if cut == "trillion" and num_prongs == 4:
        angles_deg = [90.0, 210.0, 330.0]
    elif cut == "heart" and num_prongs == 4:
        angles_deg = [42.0, 138.0, 270.0]
    elif num_prongs >= 6:
        angles_deg = [30.0, 90.0, 150.0, 210.0, 270.0, 330.0]
    else:
        angles_deg = [48.0, 132.0, 228.0, 312.0]

    for deg in angles_deg:
        ang = math.radians(deg)
        best = min(
            xy,
            key=lambda p: abs(((math.atan2(p[1], p[0]) - ang + math.pi) % (2.0 * math.pi)) - math.pi),
        )
        cx, cy = best[0], best[1]
        radial = Vector((cx, cy, 0.0)).normalized()
        r_len = math.hypot(cx, cy)

        p0 = Vector((offset.x, offset.y, z_lower - 0.15 * MM)) + radial * (r_len * 0.68)
        p1 = Vector((offset.x, offset.y, z_upper)) + radial * (r_len * 0.96 + prong_r * 0.45)
        p2 = Vector((offset.x, offset.y, offset.z + 0.05 * MM)) + radial * (r_len + prong_r * 0.55)
        p3 = Vector((offset.x, offset.y, offset.z + 0.58 * MM)) + radial * (r_len * 0.94 + prong_r * 0.15)
        p4 = Vector((offset.x, offset.y, offset.z + 0.72 * MM)) + radial * (r_len * 0.87)

        _sweep_open_tube(
            bm,
            [p0, p1, p2, p3, p4],
            [prong_r * 0.88, prong_r, prong_r * 1.02, prong_r * 0.92, prong_r * 0.75],
            n_sides=14,
        )

    return (width_mm * 0.5) * MM + prong_r * 1.1, (length_mm * 0.5) * MM + prong_r * 1.1


def _add_halo_rings(
    bm: bmesh.types.BMesh,
    spec: PendantSpec,
    halo_mat: bpy.types.Material,
    parent_collection: bpy.types.Collection,
    tiers: int = 1,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build 1 or 2 concentric pavé halo tiers around the centerpiece basket."""
    gem = spec.gemstone
    _add_prong_basket_geometry(
        bm, gem.cut, gem.length_mm, gem.width_mm, gem.depth_mm, spec.setting.prong_thickness_mm, 4
    )
    accent_d = spec.setting.halo_stone_diameter_mm
    n_pts = 64 if gem.cut not in ("emerald_step", "asscher", "princess") else 48
    base_xy = gem_contour_xy(gem.cut, gem.length_mm, gem.width_mm, n_points=n_pts)

    accent_objs: list[bpy.types.Object] = []
    max_x = (gem.width_mm * 0.5) * MM
    max_y = (gem.length_mm * 0.5) * MM

    for tier in range(tiers):
        accent_r = (accent_d * 0.5) * MM
        halo_width = (accent_d + 0.65) * MM
        offset_dist = (0.65 + tier * (accent_d + 0.75)) * MM + accent_r

        halo_center_pts: list[Vector] = []
        for px, py in base_xy:
            v = Vector((px, py, 0.0))
            halo_center_pts.append(v + v.normalized() * offset_dist)

        z_seat = -(0.35 + tier * 0.30) * MM
        shelf_profile = [
            (-halo_width * 0.45, z_seat + 0.15 * MM),
            (halo_width * 0.52, z_seat + 0.15 * MM),
            (halo_width * 0.55, z_seat - 0.75 * MM),
            (-halo_width * 0.42, z_seat - 0.75 * MM),
        ]
        _sweep_closed_loop(bm, halo_center_pts, shelf_profile)

        cum_len = [0.0]
        for i in range(n_pts):
            cum_len.append(cum_len[-1] + (halo_center_pts[(i + 1) % n_pts] - halo_center_pts[i]).length)
        total_len = cum_len[-1]
        spacing = (accent_d + 0.28) * MM
        n_stones = max(10, int(round(total_len / spacing)))

        for k in range(n_stones):
            target_s = (k / n_stones) * total_len
            seg = 0
            while seg < n_pts - 1 and cum_len[seg + 1] < target_s:
                seg += 1
            t = (target_s - cum_len[seg]) / max(cum_len[seg + 1] - cum_len[seg], 1e-9)
            pos = halo_center_pts[seg].lerp(halo_center_pts[(seg + 1) % n_pts], t)

            stone = create_gemstone_object(
                cut="round_brilliant",
                length_mm=accent_d,
                width_mm=accent_d,
                depth_mm=accent_d * 0.62,
                material=halo_mat,
                name=f"Ornix_HaloGem_T{tier}_{k:02d}",
            )
            stone.location = (pos.x, pos.y, z_seat + 0.30 * MM)
            parent_collection.objects.link(stone)
            accent_objs.append(stone)

            bead_t = ((k + 0.5) / n_stones) * total_len
            b_seg = 0
            while b_seg < n_pts - 1 and cum_len[b_seg + 1] < bead_t:
                b_seg += 1
            bt = (bead_t - cum_len[b_seg]) / max(cum_len[b_seg + 1] - cum_len[b_seg], 1e-9)
            bpos = halo_center_pts[b_seg].lerp(halo_center_pts[(b_seg + 1) % n_pts], bt)
            b_mat = Matrix.Translation((bpos.x, bpos.y, z_seat + 0.34 * MM))
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.20 * MM, matrix=b_mat)

        max_x = max(max_x, max(p.x for p in halo_center_pts) + halo_width * 0.55)
        max_y = max(max_y, max(p.y for p in halo_center_pts) + halo_width * 0.55)

    return max_x, max_y, accent_objs


def _build_setting_for_main_stone(
    bm: bmesh.types.BMesh,
    spec: PendantSpec,
    halo_mat: bpy.types.Material,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Dispatch the chosen setting style for the primary gemstone."""
    gem = spec.gemstone
    s = spec.setting
    if s.style == "bezel":
        mx, my = _add_bezel_geometry(bm, gem.cut, gem.length_mm, gem.width_mm, gem.depth_mm, s.wall_thickness_mm)
        return mx, my, []
    if s.style == "half_bezel":
        mx, my = _add_half_bezel_geometry(bm, gem.cut, gem.length_mm, gem.width_mm, gem.depth_mm, s.wall_thickness_mm)
        return mx, my, []
    if s.style == "six_prong":
        mx, my = _add_prong_basket_geometry(
            bm, gem.cut, gem.length_mm, gem.width_mm, gem.depth_mm, s.prong_thickness_mm, num_prongs=6
        )
        return mx, my, []
    if s.style == "halo":
        return _add_halo_rings(bm, spec, halo_mat, collection, tiers=1)
    if s.style == "double_halo":
        return _add_halo_rings(bm, spec, halo_mat, collection, tiers=2)

    mx, my = _add_prong_basket_geometry(
        bm, gem.cut, gem.length_mm, gem.width_mm, gem.depth_mm, s.prong_thickness_mm, num_prongs=4
    )
    return mx, my, []


def _add_bail_geometry(
    bm: bmesh.types.BMesh,
    spec: PendantSpec,
    setting_top_y: float,
    chain_wire_mm: float = 0.55,
    anchor_x: float = 0.0,
) -> Vector:
    """Add jump ring eyelet + bail at +Y top of setting. Returns bail center in local space."""
    clearance = spec.bail.inner_clearance_mm * MM
    style = spec.bail.style
    tube_r = max(0.55 * MM, chain_wire_mm * 0.95 * MM)

    eyelet_r = 0.85 * MM
    eyelet_wire = 0.40 * MM
    eyelet_center = Vector((anchor_x, setting_top_y + eyelet_r * 0.72, 0.0))
    eye_pts = [
        eyelet_center + Vector((eyelet_r * math.cos(2.0 * math.pi * i / 28), eyelet_r * math.sin(2.0 * math.pi * i / 28), 0.0))
        for i in range(28)
    ]
    _sweep_open_tube(bm, eye_pts + [eye_pts[0]], [eyelet_wire] * 29, n_sides=10, cap_start=False, cap_end=False)

    if style == "hidden":
        bail_r_y = clearance * 0.62
        bail_r_z = clearance * 0.55
        bail_center = Vector((anchor_x, setting_top_y - 0.6 * MM, -1.6 * MM))
    else:
        bail_r_y = clearance * 0.72
        bail_r_z = clearance * 0.58
        bail_center = Vector((anchor_x, eyelet_center.y + eyelet_r + bail_r_y * 0.78, -0.15 * MM))

    if style == "v_bail":
        for x_sign in (-1.0, 1.0):
            arm = [
                eyelet_center + Vector((x_sign * 0.35 * MM, eyelet_r * 0.3, 0.0)),
                bail_center + Vector((x_sign * 1.15 * MM, 0.0, bail_r_z * 0.95)),
                bail_center + Vector((x_sign * 0.85 * MM, bail_r_y * 0.95, 0.0)),
                bail_center + Vector((x_sign * 0.55 * MM, 0.0, -bail_r_z * 0.95)),
                eyelet_center + Vector((x_sign * 0.25 * MM, eyelet_r * 0.2, -0.25 * MM)),
            ]
            _sweep_open_tube(bm, arm, [tube_r * 0.85] * 5, n_sides=12, cap_start=True, cap_end=True)
        return bail_center

    n_seg = 36
    loop_pts: list[Vector] = []
    radii: list[float] = []
    for i in range(n_seg + 1):
        ang = 2.0 * math.pi * i / n_seg
        ca = math.cos(ang)
        sa = math.sin(ang)
        if style == "teardrop":
            z_scale = 0.55 + 0.48 * (0.5 * (ca + 1.0))
            width_taper = 0.78 + 0.45 * (0.5 * (ca + 1.0))
        else:
            z_scale = 1.0
            width_taper = 1.0
        loop_pts.append(bail_center + Vector((0.0, bail_r_y * ca, bail_r_z * z_scale * sa)))
        radii.append(tube_r * width_taper)

    _sweep_open_tube(bm, loop_pts, radii, n_sides=14, cap_start=False, cap_end=False)
    return bail_center


def build_pendant_assembly(
    spec: PendantSpec,
    metal_mat: bpy.types.Material,
    gem_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
    collection: bpy.types.Collection,
    chain_wire_mm: float = 0.55,
) -> tuple[bpy.types.Object, Vector]:
    """Create the complete pendant assembly supporting solitaire, trilogy, drop, cluster, frame, and medallion."""
    root = bpy.data.objects.new("Ornix_Pendant_Root", None)
    root.empty_display_size = 0.005
    collection.objects.link(root)

    bm = bmesh.new()
    design = spec.design

    if design == "custom" and spec.custom_shape:
        top_x, top_y, extra_objs = build_custom_shape_geometry(
            bm=bm,
            custom_shape=spec.custom_shape,
            sweep_tube_fn=_sweep_open_tube,
            add_bezel_fn=_add_bezel_geometry,
            accent_mat=accent_mat,
            main_gem_mat=gem_mat,
            spec_gem=spec.gemstone,
            collection=collection,
        )
        for obj in extra_objs:
            obj.parent = root
        bail_center_local = _add_bail_geometry(
            bm, spec, top_y, chain_wire_mm=chain_wire_mm, anchor_x=top_x
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        setting_mesh = bpy.data.meshes.new("Ornix_Setting_Mesh")
        bm.to_mesh(setting_mesh)
        bm.free()

        setting_obj = bpy.data.objects.new("Ornix_Pendant_Setting", setting_mesh)
        setting_obj.data.materials.append(metal_mat)
        collection.objects.link(setting_obj)
        setting_obj.parent = root
        return root, bail_center_local

    gem = spec.gemstone
    gem_obj = create_gemstone_object(
        cut=gem.cut,
        length_mm=gem.length_mm,
        width_mm=gem.width_mm,
        depth_mm=gem.depth_mm,
        material=gem_mat,
        name="Ornix_Main_Gemstone",
    )
    collection.objects.link(gem_obj)
    gem_obj.parent = root

    max_x, top_y, extra_objs = _build_setting_for_main_stone(bm, spec, accent_mat, collection)

    # Elaborative multi-stone / sculpted pendant designs
    if design == "three_stone":
        side_d = max(3.0, min(gem.width_mm, gem.length_mm) * 0.44)
        offset_x = max_x + (side_d * 0.52) * MM + 0.45 * MM
        for sx in (-1.0, 1.0):
            s_pos = Vector((sx * offset_x, 0.0, -0.25 * MM))
            side_gem = create_gemstone_object(
                cut="round_brilliant",
                length_mm=side_d,
                width_mm=side_d,
                depth_mm=side_d * 0.62,
                material=accent_mat,
                name=f"Ornix_TrilogyGem_{'L' if sx < 0 else 'R'}",
            )
            side_gem.location = s_pos
            collection.objects.link(side_gem)
            extra_objs.append(side_gem)
            _add_prong_basket_geometry(bm, "round_brilliant", side_d, side_d, side_d * 0.62, 0.72, 4, s_pos)
            # Bridge bar linking side basket to centerpiece gallery
            _sweep_open_tube(
                bm,
                [Vector((sx * (max_x - 0.3 * MM), 0.0, -1.1 * MM)), Vector((sx * offset_x, 0.0, -1.1 * MM))],
                [0.45 * MM, 0.45 * MM],
                n_sides=10,
            )

    elif design == "drop_dangle":
        # Upper accent stone above main pendant connected via articulated jump ring
        upper_d = max(3.2, min(gem.width_mm, gem.length_mm) * 0.40)
        link_r = 0.85 * MM
        top_eye_y = top_y + link_r * 0.55
        eye_pts = [
            Vector((link_r * math.cos(2.0 * math.pi * i / 24), top_eye_y + link_r * math.sin(2.0 * math.pi * i / 24), -0.35 * MM))
            for i in range(24)
        ]
        _sweep_open_tube(bm, eye_pts + [eye_pts[0]], [0.38 * MM] * 25, n_sides=10, cap_start=False, cap_end=False)

        upper_y = top_eye_y + link_r + (upper_d * 0.55) * MM + 0.8 * MM
        u_pos = Vector((0.0, upper_y, 0.0))
        u_gem = create_gemstone_object(
            cut="round_brilliant",
            length_mm=upper_d,
            width_mm=upper_d,
            depth_mm=upper_d * 0.62,
            material=accent_mat,
            name="Ornix_DropHeaderGem",
        )
        u_gem.location = u_pos
        collection.objects.link(u_gem)
        extra_objs.append(u_gem)
        _, u_top_y = _add_bezel_geometry(bm, "round_brilliant", upper_d, upper_d, upper_d * 0.62, 0.60, u_pos)
        top_y = u_top_y

    elif design == "cluster":
        # Floral cluster of 6 larger accent gems around the center stone
        petal_d = max(2.8, min(gem.width_mm, gem.length_mm) * 0.38)
        n_petals = 6
        for k in range(n_petals):
            ang = 2.0 * math.pi * k / n_petals + math.pi / 6.0
            rx = max_x + (petal_d * 0.42) * MM
            ry = top_y + (petal_d * 0.42) * MM
            px, py = rx * math.cos(ang), ry * math.sin(ang)
            p_pos = Vector((px, py, -0.30 * MM))
            p_gem = create_gemstone_object(
                cut="round_brilliant",
                length_mm=petal_d,
                width_mm=petal_d,
                depth_mm=petal_d * 0.62,
                material=accent_mat,
                name=f"Ornix_ClusterGem_{k}",
            )
            p_gem.location = p_pos
            collection.objects.link(p_gem)
            extra_objs.append(p_gem)
            _add_prong_basket_geometry(bm, "round_brilliant", petal_d, petal_d, petal_d * 0.62, 0.68, 4, p_pos)
            _sweep_open_tube(
                bm,
                [Vector((px * 0.45, py * 0.45, -1.1 * MM)), Vector((px, py, -1.1 * MM))],
                [0.42 * MM, 0.42 * MM],
                n_sides=10,
            )
        top_y = top_y + (petal_d * 0.85) * MM

    elif design == "teardrop_frame":
        # Sculpted open teardrop metal halo frame floating around centerpiece
        frame_rx = max_x + 3.2 * MM
        frame_ry = top_y + 3.8 * MM
        frame_pts: list[Vector] = []
        frame_radii: list[float] = []
        n_f = 56
        for i in range(n_f + 1):
            ang = 2.0 * math.pi * i / n_f
            ca, sa = math.cos(ang), math.sin(ang)
            # Pinch slightly at top (+Y)
            taper = 1.0 - 0.34 * max(0.0, sa) ** 1.3
            frame_pts.append(Vector((frame_rx * ca * taper, frame_ry * sa + 0.6 * MM, -0.45 * MM)))
            frame_radii.append((0.75 + 0.30 * max(0.0, -sa)) * MM)
        _sweep_open_tube(bm, frame_pts, frame_radii, n_sides=14, cap_start=False, cap_end=False)
        # Top & bottom connecting struts holding center setting inside frame
        _sweep_open_tube(
            bm,
            [Vector((0.0, top_y - 0.3 * MM, -0.5 * MM)), Vector((0.0, frame_ry + 0.6 * MM, -0.45 * MM))],
            [0.52 * MM, 0.52 * MM],
            n_sides=10,
        )
        _sweep_open_tube(
            bm,
            [Vector((0.0, -(top_y - 0.3 * MM), -0.5 * MM)), Vector((0.0, -frame_ry + 0.6 * MM, -0.45 * MM))],
            [0.45 * MM, 0.45 * MM],
            n_sides=10,
        )
        top_y = frame_ry + 1.4 * MM

    elif design == "medallion":
        # Sculpted gold medallion coin disc with beaded border behind center stone
        med_r = max(max_x, top_y) + 4.0 * MM
        disc_h = 1.2 * MM
        z_back = -1.7 * MM
        n_d = 48
        top_ring = [bm.verts.new((med_r * math.cos(2.0 * math.pi * i / n_d), med_r * math.sin(2.0 * math.pi * i / n_d), z_back + disc_h * 0.5)) for i in range(n_d)]
        bot_ring = [bm.verts.new((med_r * math.cos(2.0 * math.pi * i / n_d), med_r * math.sin(2.0 * math.pi * i / n_d), z_back - disc_h * 0.5)) for i in range(n_d)]
        bm.faces.new(top_ring)
        bm.faces.new(list(reversed(bot_ring)))
        for i in range(n_d):
            inext = (i + 1) % n_d
            f = bm.faces.new((bot_ring[i], bot_ring[inext], top_ring[inext], top_ring[i]))
            f.smooth = True
        # Raised beaded rim
        rim_pts = [Vector((med_r * 0.94 * math.cos(2.0 * math.pi * i / n_d), med_r * 0.94 * math.sin(2.0 * math.pi * i / n_d), z_back + disc_h * 0.55)) for i in range(n_d)]
        _sweep_open_tube(bm, rim_pts + [rim_pts[0]], [0.55 * MM] * (n_d + 1), n_sides=10, cap_start=False, cap_end=False)
        top_y = med_r + 0.4 * MM

    for obj in extra_objs:
        obj.parent = root

    bail_center_local = _add_bail_geometry(bm, spec, top_y, chain_wire_mm=chain_wire_mm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    setting_mesh = bpy.data.meshes.new("Ornix_Setting_Mesh")
    bm.to_mesh(setting_mesh)
    bm.free()

    setting_obj = bpy.data.objects.new("Ornix_Pendant_Setting", setting_mesh)
    setting_obj.data.materials.append(metal_mat)
    collection.objects.link(setting_obj)
    setting_obj.parent = root

    return root, bail_center_local
