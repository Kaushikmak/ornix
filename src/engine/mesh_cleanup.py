"""Blender headless mesh cleanup, normalization, and VLM-guided gem replacement."""

from __future__ import annotations

from collections import deque
from typing import Callable

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.gems import create_gemstone_object
from src.engine.materials import MM, build_gem_material
from src.schema import GemRegionSpec


def _prune_loose_islands_bmesh(bm: bmesh.types.BMesh, min_ratio: float = 0.12) -> int:
    """Keep the main solid mesh island(s) and delete tiny floating fragments."""
    bm.verts.ensure_lookup_table()
    if not bm.verts:
        return 0

    visited: set[int] = set()
    islands: list[list[bmesh.types.BMVert]] = []

    for v in bm.verts:
        if v.index in visited:
            continue
        comp: list[bmesh.types.BMVert] = []
        q: deque[bmesh.types.BMVert] = deque([v])
        visited.add(v.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                other = e.other_vert(cur)
                if other.index not in visited:
                    visited.add(other.index)
                    q.append(other)
        islands.append(comp)

    if len(islands) <= 1:
        return 0

    max_len = max(len(c) for c in islands)
    threshold = max(12, int(max_len * min_ratio))
    to_delete = [v for comp in islands if len(comp) < threshold for v in comp]
    if to_delete:
        bmesh.ops.delete(bm, geom=to_delete, context="VERTS")
    return len(to_delete)


def cleanup_and_normalize_mesh(
    obj: bpy.types.Object,
    target_height_mm: float = 24.0,
    do_remesh: bool = True,
    voxel_mm: float = 0.22,
    smooth_iterations: int = 2,
) -> dict[str, float]:
    """Normalize scale/center, prune loose islands, remesh, fill small holes, and smooth."""
    if obj.type != "MESH":
        return {}

    bm = bmesh.new()
    bm.from_mesh(obj.data)

    removed_verts = _prune_loose_islands_bmesh(bm, min_ratio=0.12)
    bm.verts.ensure_lookup_table()
    if not bm.verts:
        bm.free()
        return {"removed_verts": 0.0}

    # Normalize center to (0,0,0) and scale height (Y) to target_height_mm
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    cz = 0.5 * (min(zs) + max(zs))
    span_y = max(max(ys) - min(ys), 1e-6)
    scale = (target_height_mm * MM) / span_y

    for v in bm.verts:
        v.co = Vector(((v.co.x - cx) * scale, (v.co.y - cy) * scale, (v.co.z - cz) * scale))

    # Fill small boundary holes
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    if boundary_edges:
        bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=12)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    if do_remesh:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        remesh = obj.modifiers.new(name="Ornix_Remesh", type="REMESH")
        remesh.mode = "VOXEL"
        remesh.voxel_size = max(0.08 * MM, voxel_mm * MM)
        remesh.use_smooth_shade = True
        bpy.ops.object.modifier_apply(modifier=remesh.name)

        if smooth_iterations > 0:
            smooth = obj.modifiers.new(name="Ornix_Smooth", type="SMOOTH")
            smooth.factor = 0.45
            smooth.iterations = smooth_iterations
            bpy.ops.object.modifier_apply(modifier=smooth.name)

    return {
        "removed_verts": float(removed_verts),
        "vertex_count": float(len(obj.data.vertices)),
        "face_count": float(len(obj.data.polygons)),
    }


def replace_gem_regions(
    metal_obj: bpy.types.Object,
    gem_regions: list[GemRegionSpec],
    metal_mat: bpy.types.Material,
    collection: bpy.types.Collection,
    add_bezel_fn: Callable[..., tuple[float, float]] | None = None,
    parent_root: bpy.types.Object | None = None,
) -> list[bpy.types.Object]:
    """Carve clean seats into metal_obj at detected gem_regions and mount parametric gems."""
    if not gem_regions or metal_obj.type != "MESH":
        return []

    bpy.context.view_layer.update()
    xs = [v.co.x for v in metal_obj.data.vertices]
    ys = [v.co.y for v in metal_obj.data.vertices]
    zs = [v.co.z for v in metal_obj.data.vertices]
    if not xs:
        return []

    half_w = max(0.5 * (max(xs) - min(xs)), 0.004)
    half_h = max(0.5 * (max(ys) - min(ys)), 0.004)
    z_front = max(zs)

    gem_objs: list[bpy.types.Object] = []
    bezel_bm = bmesh.new()

    for idx, region in enumerate(gem_regions):
        gx = region.norm_pos[0] * half_w
        gy = region.norm_pos[1] * half_h
        gz = max(min(zs), min(z_front, region.norm_pos[2] * max(0.5 * (max(zs) - min(zs)), 0.002)))
        pos = Vector((gx, gy, gz))

        d_mm = region.diameter_mm
        cut_len = d_mm
        cut_wid = d_mm * (0.78 if region.cut in ("oval", "emerald_step", "pear", "marquise") else 1.0)
        cut_dep = cut_wid * 0.58

        # Carve pocket seat into raw AI mesh using a clean cylinder cutter
        cutter_bm = bmesh.new()
        bmesh.ops.create_cone(
            cutter_bm,
            cap_ends=True,
            cap_tris=False,
            segments=24,
            radius1=(cut_wid * 0.45) * MM,
            radius2=(cut_wid * 0.48) * MM,
            depth=(cut_dep * 0.95) * MM,
            matrix=Matrix.Translation(pos + Vector((0.0, 0.0, 0.25 * MM))),
        )
        cutter_mesh = bpy.data.meshes.new(f"Ornix_SeatCutter_{idx}")
        cutter_bm.to_mesh(cutter_mesh)
        cutter_bm.free()

        cutter_obj = bpy.data.objects.new(f"Ornix_SeatCutter_{idx}", cutter_mesh)
        collection.objects.link(cutter_obj)
        try:
            bpy.ops.object.select_all(action="DESELECT")
            metal_obj.select_set(True)
            bpy.context.view_layer.objects.active = metal_obj
            bool_mod = metal_obj.modifiers.new(name=f"Ornix_SeatBool_{idx}", type="BOOLEAN")
            bool_mod.operation = "DIFFERENCE"
            bool_mod.object = cutter_obj
            bpy.ops.object.modifier_apply(modifier=bool_mod.name)
        except Exception:
            if f"Ornix_SeatBool_{idx}" in metal_obj.modifiers:
                metal_obj.modifiers.remove(metal_obj.modifiers[f"Ornix_SeatBool_{idx}"])
        finally:
            bpy.data.objects.remove(cutter_obj, do_unlink=True)

        gem_mat = build_gem_material(region.species, name=f"Ornix_ReplacedGem_{idx}_{region.species}")
        gem_obj = create_gemstone_object(
            cut=region.cut,
            length_mm=cut_len,
            width_mm=cut_wid,
            depth_mm=cut_dep,
            material=gem_mat,
            name=f"Ornix_ReplacedGem_{idx:02d}",
        )
        gem_obj.location = pos + Vector((0.0, 0.0, 0.35 * MM))
        collection.objects.link(gem_obj)
        if parent_root is not None:
            gem_obj.parent = parent_root
        gem_objs.append(gem_obj)

        if add_bezel_fn is not None:
            add_bezel_fn(bezel_bm, region.cut, cut_len, cut_wid, cut_dep, 0.55, gem_obj.location)

    if len(bezel_bm.verts) > 0:
        bmesh.ops.recalc_face_normals(bezel_bm, faces=bezel_bm.faces)
        bezel_mesh = bpy.data.meshes.new("Ornix_ReplacedBezels_Mesh")
        bezel_bm.to_mesh(bezel_mesh)
        bezel_obj = bpy.data.objects.new("Ornix_ReplacedBezels", bezel_mesh)
        bezel_obj.data.materials.append(metal_mat)
        collection.objects.link(bezel_obj)
        if parent_root is not None:
            bezel_obj.parent = parent_root
        gem_objs.append(bezel_obj)
    bezel_bm.free()

    return gem_objs
