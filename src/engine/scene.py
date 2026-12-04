"""Assemble necklace scene, studio lighting, bust stand, Cycles ray-traced photos, and .glb export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix, Vector

from src.engine.chains import build_bust_stand_object, build_chain_object
from src.engine.materials import build_gem_material, build_metal_material
from src.engine.mesh_cleanup import cleanup_and_normalize_mesh, replace_gem_regions
from src.engine.settings import _add_bezel_geometry, build_pendant_assembly
from src.schema import NecklaceSpec, load_knowledge


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _setup_world_studio_hdri(scene: bpy.types.Scene, bg_key: str) -> None:
    """Create a procedural studio softbox environment for crisp gold & gem reflections."""
    kb = load_knowledge()
    bg_cfg = kb["studio_backgrounds"].get(bg_key, kb["studio_backgrounds"]["obsidian"])
    is_bright = sum(bg_cfg["floor_rgb"]) > 1.2

    world = bpy.data.worlds.new("Ornix_Studio_World")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    out.location = (600, 0)

    bg = nodes.new("ShaderNodeBackground")
    bg.location = (380, 0)
    bg.inputs["Strength"].default_value = 1.15 if is_bright else 1.0

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-500, 0)

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-300, 0)
    links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-40, 0)
    elts = ramp.color_ramp.elements
    base_dark = (0.18, 0.18, 0.19, 1.0) if is_bright else (0.015, 0.016, 0.020, 1.0)
    base_mid = (0.35, 0.35, 0.36, 1.0) if is_bright else (0.045, 0.045, 0.052, 1.0)
    elts[0].position = 0.0
    elts[0].color = base_dark
    elts[1].position = 0.45
    elts[1].color = base_mid

    e2 = ramp.color_ramp.elements.new(0.66)
    e2.color = (0.85, 0.84, 0.82, 1.0)
    e3 = ramp.color_ramp.elements.new(0.74)
    e3.color = (0.20, 0.20, 0.21, 1.0) if is_bright else (0.10, 0.10, 0.11, 1.0)
    e4 = ramp.color_ramp.elements.new(0.86)
    e4.color = (1.10, 1.08, 1.04, 1.0)
    e5 = ramp.color_ramp.elements.new(0.95)
    e5.color = (0.22, 0.22, 0.23, 1.0) if is_bright else (0.06, 0.06, 0.07, 1.0)

    links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])


def _add_area_light(
    name: str,
    location: tuple[float, float, float],
    target: Vector,
    energy: float,
    size: float,
    color: tuple[float, float, float],
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.size = size
    light_data.color = color
    light_obj = bpy.data.objects.new(name, light_data)
    light_obj.location = location
    direction = (target - Vector(location)).normalized()
    light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    collection.objects.link(light_obj)
    return light_obj


def _setup_studio_rig(
    necklace_bounds: tuple[Vector, Vector],
    collection: bpy.types.Collection,
    bg_key: str = "obsidian",
    lighting_key: str = "jeweller_softbox",
) -> bpy.types.Object:
    """Create studio backdrop, 3-point softbox lighting, and default camera."""
    kb = load_knowledge()
    bg_cfg = kb["studio_backgrounds"].get(bg_key, kb["studio_backgrounds"]["obsidian"])
    light_cfg = kb["lighting_presets"].get(lighting_key, kb["lighting_presets"]["jeweller_softbox"])

    bmin, bmax = necklace_bounds
    center = (bmin + bmax) * 0.5
    span = max((bmax - bmin).length, 0.12)

    bpy.ops.mesh.primitive_plane_add(size=span * 7.0, location=(center.x, center.y + 0.02, bmin.z - 0.015))
    floor = bpy.context.active_object
    floor.name = "Ornix_Studio_Backdrop"
    for col in list(floor.users_collection):
        col.objects.unlink(floor)
    collection.objects.link(floor)

    floor_mat = bpy.data.materials.new("Ornix_Backdrop_Mat")
    floor_mat.use_nodes = True
    bsdf = floor_mat.node_tree.nodes["Principled BSDF"]
    fr, fg, fb = bg_cfg["floor_rgb"]
    bsdf.inputs["Base Color"].default_value = (fr, fg, fb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.80
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    floor.data.materials.append(floor_mat)

    scale_e = light_cfg["intensity_scale"] * ((span / 0.18) ** 2)
    _add_area_light(
        "Ornix_KeyLight",
        (center.x - span * 0.9, center.y - span * 1.1, center.z + span * 1.3),
        center,
        energy=11.0 * scale_e,
        size=span * 1.1,
        color=tuple(light_cfg["key_color"]),
        collection=collection,
    )
    _add_area_light(
        "Ornix_FillLight",
        (center.x + span * 1.1, center.y - span * 0.9, center.z + span * 0.7),
        center,
        energy=4.5 * scale_e,
        size=span * 1.5,
        color=tuple(light_cfg["fill_color"]),
        collection=collection,
    )
    _add_area_light(
        "Ornix_RimLight",
        (center.x + span * 0.2, center.y + span * 1.1, center.z + span * 1.1),
        center,
        energy=9.5 * scale_e,
        size=span * 0.8,
        color=tuple(light_cfg["rim_color"]),
        collection=collection,
    )

    cam_data = bpy.data.cameras.new("Ornix_Camera")
    cam_data.lens = 60.0
    cam_data.clip_start = 0.001
    cam_data.clip_end = 10.0
    cam_obj = bpy.data.objects.new("Ornix_Camera", cam_data)
    collection.objects.link(cam_obj)

    cam_dir = Vector((0.10, -1.0, 0.88)).normalized()
    dist = span * 1.65
    cam_obj.location = center + cam_dir * dist
    cam_obj.rotation_euler = (center - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    return cam_obj


def _compute_meshes_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    mins = Vector((float("inf"), float("inf"), float("inf")))
    maxs = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
    if mins.x == float("inf"):
        return Vector((-0.08, -0.08, -0.08)), Vector((0.08, 0.08, 0.08))
    return mins, maxs


def _compute_collection_bounds(collection: bpy.types.Collection) -> tuple[Vector, Vector]:
    return _compute_meshes_bounds(list(collection.all_objects))


def _compute_object_tree_bounds(root: bpy.types.Object) -> tuple[Vector, Vector]:
    return _compute_meshes_bounds([root, *root.children_recursive])


def _configure_render(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    samples: int,
    res_x: int,
    res_y: int,
    raytrace_quality: str = "standard",
) -> None:
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015 if raytrace_quality == "ultra" else 0.02
    scene.cycles.use_denoising = True

    if raytrace_quality == "ultra":
        scene.cycles.max_bounces = 18
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 10
        scene.cycles.transmission_bounces = 14
        scene.cycles.transparent_max_bounces = 12
        scene.cycles.caustics_reflective = True
        scene.cycles.caustics_refractive = True
    else:
        scene.cycles.max_bounces = 12
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 6
        scene.cycles.transmission_bounces = 10
        scene.cycles.transparent_max_bounces = 8

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    gpu_backend = None
    for backend in ("OPTIX", "CUDA"):
        if any(d.type == backend for d in prefs.devices):
            gpu_backend = backend
            break
    if gpu_backend:
        prefs.compute_device_type = gpu_backend
        for d in prefs.devices:
            d.use = d.type == gpu_backend
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"


def _export_collection_glb(collection: bpy.types.Collection, glb_path: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in collection.all_objects:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )


def _threejs_to_blender(vec: list[float] | tuple[float, float, float]) -> Vector:
    """Convert glTF/Three.js Y-up coordinates back to Blender Z-up coordinates."""
    return Vector((float(vec[0]), -float(vec[2]), float(vec[1])))


def build_and_export_necklace(
    spec: NecklaceSpec,
    output_dir: Path,
    basename: str = "necklace",
    render_png: bool = True,
    export_glb: bool = True,
    save_blend: bool = True,
    samples: int = 96,
    resolution: tuple[int, int] = (1280, 1280),
    background: str = "obsidian",
    lighting: str = "jeweller_softbox",
    show_bust: bool = False,
    raytrace_quality: str = "standard",
    custom_camera: dict[str, Any] | None = None,
    photo_filename: str | None = None,
    transparent_bg: bool = False,
    turntable_frames: int = 0,
) -> dict[str, str]:
    """Build necklace + optional bust stand, export .glb/.blend, and render stills/turntable."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_scene()
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    necklace_col = bpy.data.collections.new("Necklace")
    bust_col = bpy.data.collections.new("Bust")
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(necklace_col)
    scene.collection.children.link(bust_col)
    scene.collection.children.link(studio_col)

    metal_mat = build_metal_material(spec.metal.alloy, spec.metal.finish, name="Ornix_Metal")
    gem_mat = build_gem_material(spec.pendant.gemstone.species, name="Ornix_MainGem")
    accent_mat = build_gem_material(spec.pendant.accent_species, name="Ornix_AccentGem")

    _, front_pos, _ = build_chain_object(
        spec.chain,
        metal_mat=metal_mat,
        has_pendant=spec.pendant.enabled,
        collection=necklace_col,
    )

    pendant_root = None
    if spec.pendant.enabled:
        pendant_root, bail_center_local = build_pendant_assembly(
            spec.pendant,
            metal_mat=metal_mat,
            gem_mat=gem_mat,
            accent_mat=accent_mat,
            collection=necklace_col,
            chain_wire_mm=spec.chain.wire_thickness_mm,
        )
        # If an external/raw open-ended mesh was imported, clean it and replace gem regions
        if spec.pendant.design == "custom" and (spec.pendant.custom_shape or {}).get("motif_file"):
            setting_obj = next(
                (o for o in pendant_root.children if o.name == "Ornix_Pendant_Setting"), None
            )
            if setting_obj is not None:
                target_h = float((spec.pendant.custom_shape or {}).get("height_mm", 24.0))
                cleanup_and_normalize_mesh(setting_obj, target_height_mm=target_h, do_remesh=False)
                if spec.gem_regions:
                    replace_gem_regions(
                        setting_obj,
                        spec.gem_regions,
                        metal_mat=metal_mat,
                        collection=necklace_col,
                        add_bezel_fn=_add_bezel_geometry,
                        parent_root=pendant_root,
                    )

        slope = math.radians(56.0)
        px = Vector((1.0, 0.0, 0.0))
        py = Vector((0.0, math.cos(slope), math.sin(slope))).normalized()
        pz = px.cross(py).normalized()
        rot_m = Matrix((px, py, pz)).transposed()
        pendant_root.rotation_euler = rot_m.to_euler()
        pendant_root.location = front_pos - (rot_m @ bail_center_local)

    bust_obj = build_bust_stand_object(spec.chain, has_pendant=spec.pendant.enabled, collection=bust_col)
    bust_obj.hide_render = not show_bust

    bounds = _compute_collection_bounds(bust_col if show_bust else necklace_col)
    _setup_world_studio_hdri(scene, background)
    cam = _setup_studio_rig(bounds, studio_col, bg_key=background, lighting_key=lighting)
    if transparent_bg:
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        floor_obj = bpy.data.objects.get("Ornix_Studio_Backdrop")
        if floor_obj:
            floor_obj.hide_render = True
    _configure_render(
        scene,
        cam,
        samples=samples,
        res_x=resolution[0],
        res_y=resolution[1],
        raytrace_quality=raytrace_quality,
    )

    artifacts: dict[str, str] = {}

    if save_blend:
        blend_path = (output_dir / f"{basename}.blend").resolve()
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        artifacts["blend"] = str(blend_path)

    if export_glb:
        glb_path = (output_dir / f"{basename}.glb").resolve()
        _export_collection_glb(necklace_col, glb_path)
        artifacts["glb"] = str(glb_path)

        bust_glb_path = (output_dir / "bust.glb").resolve()
        _export_collection_glb(bust_col, bust_glb_path)
        artifacts["bust_glb"] = str(bust_glb_path)

    if render_png:
        if custom_camera:
            offset_b = _threejs_to_blender(custom_camera.get("gltf_offset", [0.0, 0.0, 0.0]))
            cam_pos = _threejs_to_blender(custom_camera["position"]) + offset_b
            cam_target = _threejs_to_blender(custom_camera["target"]) + offset_b
            fov_deg = float(custom_camera.get("fov", 38.0))
            cam.data.lens_unit = "FOV"
            cam.data.angle = math.radians(fov_deg)
            cam.location = cam_pos
            cam.rotation_euler = (cam_target - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()

        png_name = photo_filename or f"{basename}.png"
        png_path = (output_dir / png_name).resolve()
        scene.render.filepath = str(png_path)
        bpy.ops.render.render(write_still=True)
        artifacts["png"] = str(png_path)

        if not custom_camera and spec.pendant.enabled and pendant_root is not None:
            p_bounds = _compute_object_tree_bounds(pendant_root)
            p_center = (p_bounds[0] + p_bounds[1]) * 0.5
            p_span = max((p_bounds[1] - p_bounds[0]).length, 0.015)
            macro_dir = Vector((0.20, -1.0, 0.72)).normalized()
            cam.data.lens_unit = "MILLIMETERS"
            cam.data.lens = 85.0
            cam.location = p_center + macro_dir * (p_span * 2.15)
            cam.rotation_euler = (p_center - cam.location).normalized().to_track_quat("-Z", "Y").to_euler()
            closeup_path = (output_dir / f"{basename}_pendant.png").resolve()
            scene.render.filepath = str(closeup_path)
            bpy.ops.render.render(write_still=True)
            artifacts["pendant_png"] = str(closeup_path)

    if turntable_frames > 0:
        tt_dir = (output_dir / "turntable").resolve()
        tt_dir.mkdir(parents=True, exist_ok=True)
        # Reset camera to full-view framing and rotate necklace around center Z
        center = (bounds[0] + bounds[1]) * 0.5
        span = max((bounds[1] - bounds[0]).length, 0.12)
        cam.data.lens_unit = "MILLIMETERS"
        cam.data.lens = 60.0
        cam_dir = Vector((0.10, -1.0, 0.88)).normalized()
        cam.location = center + cam_dir * (span * 1.65)
        cam.rotation_euler = (center - cam.location).normalized().to_track_quat("-Z", "Y").to_euler()

        pivot = bpy.data.objects.new("Ornix_Turntable_Pivot", None)
        pivot.location = center
        studio_col.objects.link(pivot)
        top_objs = [o for o in necklace_col.objects if o.parent is None]
        for o in top_objs:
            o.matrix_parent_inverse = pivot.matrix_world.inverted()
            o.parent = pivot

        scene.cycles.samples = max(24, min(samples, 48))
        for frame_i in range(turntable_frames):
            pivot.rotation_euler.z = 2.0 * math.pi * (frame_i / turntable_frames)
            bpy.context.view_layer.update()
            f_path = tt_dir / f"frame_{frame_i + 1:04d}.png"
            scene.render.filepath = str(f_path)
            bpy.ops.render.render(write_still=True)
        artifacts["turntable_dir"] = str(tt_dir)

    return artifacts
