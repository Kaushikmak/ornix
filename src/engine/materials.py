"""Physically based metal and gemstone materials for Blender Cycles and glTF."""

from __future__ import annotations

import bpy

from src.schema import load_knowledge

MM = 0.001  # 1 millimeter in Blender meters


def build_metal_material(alloy: str, finish: str, name: str = "Ornix_Metal") -> bpy.types.Material:
    """Create a realistic PBR metal shader with micro-surface roughness and bump."""
    kb = load_knowledge()
    metal_cfg = kb["metals"][alloy]
    finish_cfg = kb["metal_finishes"][finish]

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    r, g, b = metal_cfg["base_color"]
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Metallic"].default_value = metal_cfg["metallic"]

    # Antique oxidized patina: darken recessed crevices via instant Geometry Pointiness (zero extra ray cost)
    if finish_cfg.get("oxidized"):
        geom = nodes.new("ShaderNodeNewGeometry")
        geom.location = (-260, 240)
        ao_ramp = nodes.new("ShaderNodeValToRGB")
        ao_ramp.location = (-20, 240)
        ao_ramp.color_ramp.elements[0].position = 0.488
        ao_ramp.color_ramp.elements[0].color = (r * 0.04, g * 0.04, b * 0.04, 1.0)
        ao_ramp.color_ramp.elements[1].position = 0.514
        ao_ramp.color_ramp.elements[1].color = (r, g, b, 1.0)
        links.new(geom.outputs["Pointiness"], ao_ramp.inputs["Fac"])
        links.new(ao_ramp.outputs["Color"], bsdf.inputs["Base Color"])

    base_rough = finish_cfg["roughness"]
    rough_var = finish_cfg["roughness_variation"]
    bump_strength = finish_cfg["bump_strength"]
    noise_scale = finish_cfg["noise_scale"]

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-650, -100)

    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-460, -100)
    if finish == "satin_brushed":
        mapping.inputs["Scale"].default_value = (1.0, 18.0, 1.0)
        bsdf.inputs["Anisotropic"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-260, -100)
    noise.inputs["Scale"].default_value = noise_scale / 0.02  # scaled for mm-sized objects
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    # Set scalar roughness directly so glTF/GLB export preserves exact mirror-polish roughness
    bsdf.inputs["Roughness"].default_value = base_rough

    # Subtle micro-surface bump for Cycles renders
    if finish == "hammered":
        voronoi = nodes.new("ShaderNodeTexVoronoi")
        voronoi.location = (-260, -320)
        voronoi.feature = "SMOOTH_F1"
        voronoi.inputs["Scale"].default_value = 650.0
        links.new(mapping.outputs["Vector"], voronoi.inputs["Vector"])
        bump_src = voronoi.outputs["Distance"]
    else:
        bump_src = noise.outputs["Fac"]

    bump = nodes.new("ShaderNodeBump")
    bump.location = (-40, -240)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.00015
    links.new(bump_src, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_gem_material(species: str, name: str = "Ornix_Gemstone") -> bpy.types.Material:
    """Create a physically refractive gemstone shader with Beer-Lambert volume absorption."""
    kb = load_knowledge()
    gem_cfg = kb["gemstones"][species]

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 80)

    sr, sg, sb = gem_cfg["surface_color"]
    is_opaque = gem_cfg.get("opaque", False)

    if is_opaque:
        bsdf.inputs["Base Color"].default_value = (sr, sg, sb, 1.0)
        bsdf.inputs["Roughness"].default_value = gem_cfg["roughness"]
        bsdf.inputs["IOR"].default_value = gem_cfg["ior"]
        bsdf.inputs["Transmission Weight"].default_value = gem_cfg["transmission"]
        if species in ("jade", "pearl", "turquoise"):
            bsdf.inputs["Subsurface Weight"].default_value = 0.55 if species == "pearl" else 0.40
            bsdf.inputs["Subsurface Scale"].default_value = 0.003
        bsdf.inputs["Coat Weight"].default_value = 0.70 if species == "pearl" else 0.45
        bsdf.inputs["Coat Roughness"].default_value = 0.06 if species == "pearl" else 0.025
    else:
        # Keep surface transmission bright so Volume Absorption shapes deep internal jewel tone
        tint = (0.45 + 0.55 * sr, 0.45 + 0.55 * sg, 0.45 + 0.55 * sb, 1.0)
        bsdf.inputs["Base Color"].default_value = tint
        bsdf.inputs["Roughness"].default_value = gem_cfg["roughness"]
        bsdf.inputs["IOR"].default_value = gem_cfg["ior"]
        bsdf.inputs["Transmission Weight"].default_value = gem_cfg["transmission"]
        bsdf.inputs["Coat Weight"].default_value = 0.12
        bsdf.inputs["Coat Roughness"].default_value = 0.01
        bsdf.inputs["Transmission Dispersion Scale"].default_value = 0.35
        bsdf.inputs["Transmission Dispersion Abbe Number"].default_value = (
            55.0 if species == "diamond" else 42.0
        )

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if not is_opaque or gem_cfg["transmission"] > 0.05:
        vol = nodes.new("ShaderNodeVolumeAbsorption")
        vol.location = (180, -240)
        ar, ag, ab = gem_cfg["absorption_color"]
        vol.inputs["Color"].default_value = (ar, ag, ab, 1.0)
        vol.inputs["Density"].default_value = gem_cfg["absorption_density"]
        links.new(vol.outputs["Volume"], out.inputs["Volume"])

    return mat
