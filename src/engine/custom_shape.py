"""Sculpted bespoke pendant geometry builder from LLM custom_shape DSL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.dragon_motif import build_winged_dragon_pendant
from src.engine.gems import create_gemstone_object
from src.engine.materials import MM
from src.engine.motifs import match_motif_builder


def _import_external_motif_into_bmesh(
    bm: bmesh.types.BMesh,
    file_path: Path,
    target_height_mm: float,
) -> tuple[float, float] | None:
    """Import an external .svg/.glb/.obj/.stl into a temporary collection, scale to mm, and merge into bm."""
    if not file_path.exists():
        return None
    ext = file_path.suffix.lower()
    before_objs = set(bpy.data.objects)

    if ext == ".svg":
        bpy.ops.preferences.addon_enable(module="io_curve_svg")
        bpy.ops.import_curve.svg(filepath=str(file_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(file_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(file_path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(file_path))
    else:
        return None

    imported = [o for o in bpy.data.objects if o not in before_objs]
    if not imported:
        return None

    # Convert imported curves (SVG) into extruded beveled meshes
    mesh_objs: list[bpy.types.Object] = []
    bpy.ops.object.select_all(action="DESELECT")
    for obj in imported:
        if obj.type == "CURVE":
            obj.data.dimensions = "2D"
            obj.data.fill_mode = "BOTH"
            obj.data.extrude = 0.0012
            obj.data.bevel_depth = 0.00025
            obj.data.bevel_resolution = 2
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.convert(target="MESH")
            obj.select_set(False)
            mesh_objs.append(obj)
        elif obj.type == "MESH":
            mesh_objs.append(obj)

    if not mesh_objs:
        for o in imported:
            bpy.data.objects.remove(o, do_unlink=True)
        return None

    # Merge into bm (applying world transform) and normalize to target_height_mm centered at (0, 0, 0)
    bpy.context.view_layer.update()
    tmp_bm = bmesh.new()
    for obj in mesh_objs:
        temp_mesh = obj.data.copy()
        temp_mesh.transform(obj.matrix_world)
        tmp_bm.from_mesh(temp_mesh)
        bpy.data.meshes.remove(temp_mesh)

    for o in imported:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except ReferenceError:
            pass

    if len(tmp_bm.verts) == 0:
        tmp_bm.free()
        return None

    # Auto-rotate glTF upright meshes (height along Z, depth along Y) into pendant frame (height Y, front +Z)
    xs = [v.co.x for v in tmp_bm.verts]
    ys = [v.co.y for v in tmp_bm.verts]
    zs = [v.co.z for v in tmp_bm.verts]
    span_y = max(ys) - min(ys)
    span_z = max(zs) - min(zs)
    if span_y < span_z * 0.8:
        for v in tmp_bm.verts:
            v.co = Vector((v.co.x, v.co.z, -v.co.y))
        xs = [v.co.x for v in tmp_bm.verts]
        ys = [v.co.y for v in tmp_bm.verts]
        zs = [v.co.z for v in tmp_bm.verts]

    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
    span_y = max(max(ys) - min(ys), 1e-6)
    scale = (target_height_mm * MM) / span_y

    idx_offset = len(bm.verts)
    new_verts = []
    for v in tmp_bm.verts:
        nv = bm.verts.new(((v.co.x - cx) * scale, (v.co.y - cy) * scale, (v.co.z - cz) * scale))
        new_verts.append(nv)
    tmp_bm.verts.ensure_lookup_table()
    for f in tmp_bm.faces:
        try:
            bm.faces.new(tuple(new_verts[v.index] for v in f.verts)).smooth = True
        except ValueError:
            pass
    tmp_bm.free()

    bm.verts.ensure_lookup_table()
    # Anchor bail near top-center (|x| < 3mm) so asymmetrical reliefs hang balanced
    top_candidates = [v for v in bm.verts[idx_offset:] if abs(v.co.x) < 3.0 * MM] or list(bm.verts[idx_offset:])
    top_v = max(top_candidates, key=lambda v: v.co.y)
    return top_v.co.x, top_v.co.y


def _catmull_rom_3d(points: list[Vector], subdivisions: int = 5, closed: bool = False) -> list[Vector]:
    """Subdivide a 3D polyline into a smooth Catmull-Rom spline."""
    if len(points) < 2:
        return points
    if len(points) == 2 and not closed:
        p0, p1 = points[0], points[1]
        return [p0.lerp(p1, i / subdivisions) for i in range(subdivisions + 1)]

    out: list[Vector] = []
    n = len(points)
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        if closed:
            p0 = points[(i - 1) % n]
            p1 = points[i % n]
            p2 = points[(i + 1) % n]
            p3 = points[(i + 2) % n]
        else:
            p0 = points[max(0, i - 1)]
            p1 = points[i]
            p2 = points[i + 1]
            p3 = points[min(n - 1, i + 2)]

        steps = subdivisions if (closed or i < seg_count - 1) else subdivisions + 1
        for s in range(steps):
            t = s / subdivisions
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pos)
    if closed and out:
        out.append(out[0].copy())
    return out


def _chaikin_smooth_2d(pts: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    """Apply Chaikin corner cutting on a closed 2D polygon for organic relief silhouettes."""
    cur = list(pts)
    for _ in range(iterations):
        nxt: list[tuple[float, float]] = []
        n = len(cur)
        for i in range(n):
            ax, ay = cur[i]
            bx, by = cur[(i + 1) % n]
            nxt.append((0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by))
            nxt.append((0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by))
        cur = nxt
    return cur


def _ensure_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += (x1 * y2) - (x2 * y1)
    return list(reversed(pts)) if area < 0.0 else pts


def _add_relief_plate(
    bm: bmesh.types.BMesh,
    raw_pts: list[list[float]],
    half_w: float,
    half_h: float,
    thickness_m: float,
    z_offset_m: float,
    smooth: bool,
) -> None:
    """Create a beveled 3D relief plate from normalized 2D points."""
    pts_2d = [(float(p[0]) * half_w, float(p[1]) * half_h) for p in raw_pts]
    pts_2d = _ensure_ccw(pts_2d)
    if smooth and len(pts_2d) >= 4:
        pts_2d = _chaikin_smooth_2d(pts_2d, iterations=2)

    z_front = z_offset_m + thickness_m * 0.5
    z_back = z_offset_m - thickness_m * 0.5
    bevel_d = min(0.28 * MM, thickness_m * 0.28)
    inset_s = max(0.75, 1.0 - (bevel_d / max(min(half_w, half_h), 1e-4)) * 0.35)

    # Compute plate centroid for gentle chamfered top/bottom bevel rings
    cx = sum(p[0] for p in pts_2d) / len(pts_2d)
    cy = sum(p[1] for p in pts_2d) / len(pts_2d)

    def make_ring(scale: float, z: float) -> list[bmesh.types.BMVert]:
        return [
            bm.verts.new((cx + (px - cx) * scale, cy + (py - cy) * scale, z))
            for px, py in pts_2d
        ]

    r_bot_cap = make_ring(inset_s, z_back)
    r_bot_edge = make_ring(1.0, z_back + bevel_d)
    r_top_edge = make_ring(1.0, z_front - bevel_d)
    r_top_cap = make_ring(inset_s, z_front)

    n = len(pts_2d)
    for ring_a, ring_b in ((r_bot_cap, r_bot_edge), (r_bot_edge, r_top_edge), (r_top_edge, r_top_cap)):
        for i in range(n):
            inext = (i + 1) % n
            f = bm.faces.new((ring_a[i], ring_a[inext], ring_b[inext], ring_b[i]))
            f.smooth = True

    f_top = bm.faces.new(r_top_cap)
    f_bot = bm.faces.new(list(reversed(r_bot_cap)))
    res_top = bmesh.ops.poke(bm, faces=[f_top])
    for v in res_top["verts"]:
        v.co.z += thickness_m * 0.24
    for f in res_top["faces"]:
        f.smooth = True
    res_bot = bmesh.ops.poke(bm, faces=[f_bot])
    for v in res_bot["verts"]:
        v.co.z -= thickness_m * 0.24
    for f in res_bot["faces"]:
        f.smooth = True


def build_custom_shape_geometry(
    bm: bmesh.types.BMesh,
    custom_shape: dict[str, Any],
    sweep_tube_fn: Callable[..., None],
    add_bezel_fn: Callable[..., tuple[float, float]],
    accent_mat: bpy.types.Material,
    main_gem_mat: bpy.types.Material,
    spec_gem: Any,
    collection: bpy.types.Collection,
) -> tuple[float, float, list[bpy.types.Object]]:
    """Build sculpted tubes, relief plates, accents, and optional held centerpiece gem."""
    motif_name = str(custom_shape.get("name", "")).lower()
    motif_file = custom_shape.get("motif_file")
    if motif_file:
        res = _import_external_motif_into_bmesh(
            bm, Path(motif_file), float(custom_shape.get("height_mm", 22.0))
        )
        if res is not None:
            return res[0], res[1], []

    if "dragon" in motif_name:
        return build_winged_dragon_pendant(
            bm=bm,
            custom_shape=custom_shape,
            sweep_tube_fn=sweep_tube_fn,
            catmull_fn=_catmull_rom_3d,
            add_bezel_fn=add_bezel_fn,
            accent_mat=accent_mat,
            main_gem_mat=main_gem_mat,
            spec_gem=spec_gem,
            collection=collection,
        )

    _, motif_fn = match_motif_builder(motif_name)
    if motif_fn is not None:
        return motif_fn(
            bm=bm,
            custom_shape=custom_shape,
            sweep_tube_fn=sweep_tube_fn,
            catmull_fn=_catmull_rom_3d,
            add_bezel_fn=add_bezel_fn,
            accent_mat=accent_mat,
            main_gem_mat=main_gem_mat,
            spec_gem=spec_gem,
            collection=collection,
        )

    half_w = (float(custom_shape.get("width_mm", 18.0)) * 0.5) * MM
    half_h = (float(custom_shape.get("height_mm", 22.0)) * 0.5) * MM
    z_scale = 4.0 * MM
    extra_objs: list[bpy.types.Object] = []

    # Normalize shape coordinates so even off-center LLM motifs stay centered & full-scale
    all_xy: list[tuple[float, float]] = []
    for tube in custom_shape.get("tubes", []):
        all_xy.extend((float(p[0]), float(p[1])) for p in tube["points"])
    for plate in custom_shape.get("plates", []):
        all_xy.extend((float(p[0]), float(p[1])) for p in plate["points"])
    if all_xy:
        xs = [p[0] for p in all_xy]
        ys = [p[1] for p in all_xy]
        cx_n = 0.5 * (min(xs) + max(xs))
        cy_n = 0.5 * (min(ys) + max(ys))
        span_x = max(max(xs) - min(xs), 0.35)
        span_y = max(max(ys) - min(ys), 0.35)
        sx = 1.9 / span_x if span_x < 1.25 else 1.0
        sy = 1.9 / span_y if span_y < 1.25 else 1.0
        scale_n = min(sx, sy, 2.2)
    else:
        cx_n, cy_n, scale_n = 0.0, 0.0, 1.0

    def norm_xy(px: float, py: float) -> tuple[float, float]:
        return (px - cx_n) * scale_n * half_w, (py - cy_n) * scale_n * half_h

    # 1. Tapered sculpted 3D spline tubes
    for tube in custom_shape.get("tubes", []):
        ctrl = []
        for p in tube["points"]:
            mx, my = norm_xy(float(p[0]), float(p[1]))
            ctrl.append(Vector((mx, my, float(p[2]) * z_scale)))
        closed = bool(tube.get("closed", False))
        spline_pts = _catmull_rom_3d(ctrl, subdivisions=5, closed=closed)
        n_s = len(spline_pts)
        r0 = float(tube["r_start_mm"]) * MM
        rm = float(tube["r_mid_mm"]) * MM
        r1 = float(tube["r_end_mm"]) * MM

        radii: list[float] = []
        for i in range(n_s):
            t = i / max(n_s - 1, 1)
            r = ((1.0 - t) ** 2) * r0 + 2.0 * (1.0 - t) * t * rm + (t ** 2) * r1
            radii.append(r)

        sweep_tube_fn(
            bm,
            spline_pts,
            radii,
            n_sides=14,
            cap_start=not closed,
            cap_end=not closed,
        )

    # 2. Beveled & domed 3D relief plates
    for plate in custom_shape.get("plates", []):
        norm_pts = [list(norm_xy(float(p[0]), float(p[1]))) for p in plate["points"]]
        _add_relief_plate(
            bm,
            norm_pts,
            half_w=1.0,
            half_h=1.0,
            thickness_m=float(plate.get("thickness_mm", 1.4)) * MM,
            z_offset_m=float(plate.get("z_offset_mm", 0.0)) * MM,
            smooth=bool(plate.get("smooth", True)),
        )

    # 3. Accents (gem sockets or metal beads) — snap floating accents to nearest metal point
    metal_pts = [v.co.copy() for v in bm.verts]
    for idx, acc in enumerate(custom_shape.get("accents", [])):
        px, py, pz = acc["pos"]
        mx, my = norm_xy(float(px), float(py))
        pos = Vector((mx, my, pz * z_scale))
        if metal_pts:
            nearest = min(metal_pts, key=lambda mp: (mp - pos).length)
            if (nearest - pos).length > 1.8 * MM:
                pos = nearest + Vector((0.0, 0.0, 0.35 * MM))
        d_mm = float(acc.get("diameter_mm", 1.6))
        if acc.get("kind") == "gem":
            stone = create_gemstone_object(
                cut="round_brilliant",
                length_mm=d_mm,
                width_mm=d_mm,
                depth_mm=d_mm * 0.62,
                material=accent_mat,
                name=f"Ornix_CustomAccentGem_{idx:02d}",
            )
            stone.location = pos + Vector((0.0, 0.0, 0.25 * MM))
            collection.objects.link(stone)
            extra_objs.append(stone)
            add_bezel_fn(bm, "round_brilliant", d_mm, d_mm, d_mm * 0.62, 0.45, stone.location)
        else:
            res = bmesh.ops.create_icosphere(
                bm, subdivisions=2, radius=(d_mm * 0.5) * MM, matrix=Matrix.Translation(pos)
            )
            for v in res["verts"]:
                for f in v.link_faces:
                    f.smooth = True

    # 4. Optional held main gemstone (e.g. dragon holding an emerald orb)
    if custom_shape.get("include_main_gem"):
        gx, gy, gz = custom_shape.get("gem_offset_norm", [0.0, 0.0, 0.0])
        mgx, mgy = norm_xy(float(gx), float(gy))
        gem_pos = Vector((mgx, mgy, gz * z_scale))
        g_len = min(spec_gem.length_mm, half_h * 2.0 / MM * 0.55)
        g_wid = min(spec_gem.width_mm, half_w * 2.0 / MM * 0.55)
        g_dep = g_wid * 0.58
        main_gem = create_gemstone_object(
            cut=spec_gem.cut,
            length_mm=g_len,
            width_mm=g_wid,
            depth_mm=g_dep,
            material=main_gem_mat,
            name="Ornix_Main_Gemstone",
        )
        main_gem.location = gem_pos
        collection.objects.link(main_gem)
        extra_objs.append(main_gem)
        add_bezel_fn(bm, spec_gem.cut, g_len, g_wid, g_dep, 0.65, gem_pos)

    bm.verts.ensure_lookup_table()
    if len(bm.verts) > 0:
        top_v = max(bm.verts, key=lambda v: v.co.y)
        top_x = top_v.co.x
        top_y = top_v.co.y
    else:
        top_x, top_y = 0.0, half_h
    return top_x, top_y, extra_objs
