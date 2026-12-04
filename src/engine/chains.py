"""Parametric 3D necklace drape curve, 8 interlocking chain styles, clasps, and bust stand."""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

from src.engine.materials import MM
from src.schema import ChainSpec, load_knowledge


def _raw_drape_point(u: float, has_pendant: bool) -> Vector:
    """Evaluate an unscaled 3D neck-drape curve for u in [0, 1]."""
    phi = 2.0 * math.pi * u
    v_pinch = 0.14 if has_pendant else 0.03
    x = 0.068 * math.sin(phi) * (1.0 - v_pinch * (0.5 * (1.0 - math.cos(phi))) ** 2)

    base_y = 0.072 * math.cos(phi)
    front_weight = (0.5 * (1.0 - math.cos(phi))) ** 2.2
    drop = (0.022 if has_pendant else 0.008) * front_weight

    tilt = math.radians(50.0)
    plane_v = base_y - drop
    y = plane_v * math.cos(tilt)
    z = plane_v * math.sin(tilt)

    collar_arch = 0.012 * (math.sin(phi) ** 2)
    z += collar_arch
    return Vector((x, y, z))


def build_drape_samples(
    length_mm: float,
    has_pendant: bool,
    n_samples: int = 800,
) -> tuple[list[Vector], list[float], float]:
    """Sample the necklace drape curve scaled to exact length_mm in meters."""
    raw_pts = [_raw_drape_point(i / n_samples, has_pendant) for i in range(n_samples + 1)]
    raw_len = sum((raw_pts[i + 1] - raw_pts[i]).length for i in range(n_samples))

    target_len_m = length_mm * MM
    scale = target_len_m / max(raw_len, 1e-9)

    pts = [p * scale for p in raw_pts]
    center = sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)
    pts = [p - center for p in pts]

    cum = [0.0]
    for i in range(n_samples):
        cum.append(cum[-1] + (pts[i + 1] - pts[i]).length)
    return pts, cum, cum[-1]


def sample_curve_at_s(
    pts: list[Vector],
    cum: list[float],
    s: float,
) -> tuple[Vector, Vector]:
    """Return (position, unit_tangent) along sampled curve at arc-length s."""
    total = cum[-1]
    s = max(0.0, min(total, s))
    lo, hi = 0, len(cum) - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if cum[mid + 1] < s:
            lo = mid + 1
        else:
            hi = mid
    seg_len = max(cum[lo + 1] - cum[lo], 1e-9)
    t = (s - cum[lo]) / seg_len
    pos = pts[lo].lerp(pts[lo + 1], t)

    p_a = pts[max(0, lo - 1)]
    p_b = pts[min(len(pts) - 1, lo + 2)]
    tang = (p_b - p_a).normalized()
    return pos, tang


def _make_link_template(
    style: str,
    link_width_m: float,
    wire_d_m: float,
    link_length_m: float,
) -> tuple[list[Vector], list[tuple[int, int, int, int]]]:
    """Create local vertex positions & quad faces for one chain link aligned along local +X."""
    r_wire = wire_d_m * 0.5
    half_w = max(r_wire * 1.35, (link_width_m - wire_d_m) * 0.5)
    half_l = max(half_w + 1e-5, (link_length_m - wire_d_m) * 0.5)

    n_path = 18
    n_sides = 8
    centerline: list[Vector] = []

    if style == "box":
        for i in range(n_path):
            ang = 2.0 * math.pi * i / n_path
            ca, sa = math.cos(ang), math.sin(ang)
            p = 4.0
            scale = (abs(ca) ** p + abs(sa) ** p) ** (-1.0 / p)
            centerline.append(Vector((half_l * ca * scale, half_w * sa * scale, 0.0)))
    else:
        straight = max(0.0, half_l - half_w)
        for i in range(n_path):
            ang = 2.0 * math.pi * i / n_path
            ca, sa = math.cos(ang), math.sin(ang)
            x = half_w * ca + (straight if ca >= 0 else -straight)
            y = half_w * sa
            z = (0.18 * r_wire * math.sin(2.0 * ang)) if style in ("curb", "figaro") else 0.0
            centerline.append(Vector((x, y, z)))

    verts: list[Vector] = []
    for i in range(n_path):
        p_prev = centerline[(i - 1) % n_path]
        p_curr = centerline[i]
        p_next = centerline[(i + 1) % n_path]
        t = (p_next - p_prev).normalized()
        up = Vector((0.0, 0.0, 1.0))
        out = t.cross(up).normalized()
        up = out.cross(t).normalized()
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            verts.append(p_curr + (out * math.cos(ang) + up * math.sin(ang)) * r_wire)

    faces: list[tuple[int, int, int, int]] = []
    for i in range(n_path):
        inext = (i + 1) % n_path
        b0 = i * n_sides
        b1 = inext * n_sides
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            faces.append((b0 + k, b1 + k, b1 + knext, b0 + knext))

    return verts, faces


def _build_rope_chain_bmesh(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    cum: list[float],
    total_len: float,
    clasp_half_gap: float,
    link_w: float,
    wire_d: float,
) -> None:
    """Generate a tight, braided 2-strand helical rope chain along the drape spline."""
    usable_len = max(0.05, total_len - 2.0 * clasp_half_gap)
    n_steps = max(240, int(usable_len / (0.45 * MM)))
    strand_r = max(0.28 * MM, link_w * 0.25)
    helix_r = strand_r * 0.92
    turns = usable_len / max(2.0 * MM, link_w * 1.15)

    up_world = Vector((0.0, 0.0, 1.0))
    _, prev_t = sample_curve_at_s(pts, cum, clasp_half_gap)
    normal = prev_t.cross(up_world)
    if normal.length < 1e-5:
        normal = Vector((0.0, 1.0, 0.0))
    normal.normalize()

    frames: list[tuple[Vector, Vector, Vector, Vector]] = []
    for idx in range(n_steps + 1):
        s = clasp_half_gap + (idx / n_steps) * usable_len
        pos, tang = sample_curve_at_s(pts, cum, s)
        normal = (prev_t.rotation_difference(tang) @ normal).normalized()
        prev_t = tang
        binormal = tang.cross(normal).normalized()
        frames.append((pos, tang, normal, binormal))

    n_sides = 8
    for phase_offset in (0.0, math.pi):
        rings: list[list[bmesh.types.BMVert]] = []
        for idx, (pos, tang, norm, binorm) in enumerate(frames):
            ang = phase_offset + 2.0 * math.pi * turns * (idx / n_steps)
            center = pos + (norm * math.cos(ang) + binorm * math.sin(ang)) * helix_r
            ring = []
            for k in range(n_sides):
                ka = 2.0 * math.pi * k / n_sides
                ring.append(bm.verts.new(center + (norm * math.cos(ka) + binorm * math.sin(ka)) * strand_r))
            rings.append(ring)
        for idx in range(n_steps):
            ra, rb = rings[idx], rings[idx + 1]
            for k in range(n_sides):
                knext = (k + 1) % n_sides
                f = bm.faces.new((ra[k], ra[knext], rb[knext], rb[k]))
                f.smooth = True


def _build_snake_chain_bmesh(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    cum: list[float],
    total_len: float,
    clasp_half_gap: float,
    link_w: float,
) -> None:
    """Generate a sleek segmented snake/herringbone tube chain."""
    usable_len = max(0.05, total_len - 2.0 * clasp_half_gap)
    n_seg = max(160, int(usable_len / (1.0 * MM)))
    r_base = link_w * 0.45

    up_world = Vector((0.0, 0.0, 1.0))
    _, prev_t = sample_curve_at_s(pts, cum, clasp_half_gap)
    normal = prev_t.cross(up_world)
    if normal.length < 1e-5:
        normal = Vector((0.0, 1.0, 0.0))
    normal.normalize()

    n_sides = 12
    rings: list[list[bmesh.types.BMVert]] = []
    for idx in range(n_seg + 1):
        s = clasp_half_gap + (idx / n_seg) * usable_len
        pos, tang = sample_curve_at_s(pts, cum, s)
        normal = (prev_t.rotation_difference(tang) @ normal).normalized()
        prev_t = tang
        binormal = tang.cross(normal).normalized()
        # Subtle micro-bevel groove between snake segments
        r = r_base * (0.91 if idx % 2 == 1 else 1.0)
        ring = []
        for k in range(n_sides):
            ka = 2.0 * math.pi * k / n_sides
            ring.append(bm.verts.new(pos + (normal * math.cos(ka) + binormal * math.sin(ka)) * r))
        rings.append(ring)

    for idx in range(n_seg):
        ra, rb = rings[idx], rings[idx + 1]
        for k in range(n_sides):
            knext = (k + 1) % n_sides
            f = bm.faces.new((ra[k], ra[knext], rb[knext], rb[k]))
            f.smooth = True


def _add_clasp_bmesh(
    bm: bmesh.types.BMesh,
    pos: Vector,
    tangent: Vector,
    up_hint: Vector,
    wire_d_m: float,
    clasp_type: str,
) -> None:
    """Build a lobster or spring-ring clasp + end jump rings at the back seam."""
    x_ax = tangent.normalized()
    z_ax = (up_hint - x_ax * up_hint.dot(x_ax)).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    rot_m = Matrix((x_ax, y_ax, z_ax)).transposed().to_4x4()
    xform = Matrix.Translation(pos) @ rot_m

    ring_r = max(1.35 * MM, wire_d_m * 2.1)
    ring_tube = max(0.32 * MM, wire_d_m * 0.55)

    def add_torus(center_local: Vector, rx: float, ry: float, tube: float, tilt_x: float = 0.0) -> None:
        n_u, n_v = 20, 8
        local_rot = Matrix.Rotation(tilt_x, 4, "X")
        rings: list[list[bmesh.types.BMVert]] = []
        for i in range(n_u):
            au = 2.0 * math.pi * i / n_u
            cu, su = math.cos(au), math.sin(au)
            p_c = Vector((rx * cu, ry * su, 0.0))
            rad = Vector((cu, su, 0.0)).normalized()
            z_v = Vector((0.0, 0.0, 1.0))
            ring = []
            for j in range(n_v):
                av = 2.0 * math.pi * j / n_v
                p_l = p_c + (rad * math.cos(av) + z_v * math.sin(av)) * tube
                p_w = xform @ (center_local + (local_rot @ p_l))
                ring.append(bm.verts.new(p_w))
            rings.append(ring)
        for i in range(n_u):
            inext = (i + 1) % n_u
            for j in range(n_v):
                jnext = (j + 1) % n_v
                f = bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]))
                f.smooth = True

    if clasp_type == "spring_ring":
        add_torus(Vector((0.0, 0.0, 0.0)), ring_r * 1.4, ring_r * 1.4, ring_tube * 1.25)
        add_torus(Vector((-ring_r * 1.85, 0.0, 0.0)), ring_r * 0.65, ring_r * 0.65, ring_tube * 0.85, math.pi * 0.5)
        add_torus(Vector((ring_r * 1.85, 0.0, 0.0)), ring_r * 0.65, ring_r * 0.65, ring_tube * 0.85, math.pi * 0.5)
        return

    add_torus(Vector((0.0, 0.0, 0.0)), ring_r * 1.9, ring_r * 1.05, ring_tube * 1.35)
    add_torus(Vector((-ring_r * 2.35, 0.0, 0.0)), ring_r * 0.65, ring_r * 0.65, ring_tube * 0.85, math.pi * 0.5)
    add_torus(Vector((ring_r * 2.35, 0.0, 0.0)), ring_r * 0.65, ring_r * 0.65, ring_tube * 0.85, math.pi * 0.5)

    lever_mat = xform @ Matrix.Translation((0.2 * ring_r, ring_r * 1.15, 0.0)) @ Matrix.Scale(0.45 * ring_r, 4)
    res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=lever_mat)
    for v in res["verts"]:
        for f in v.link_faces:
            f.smooth = True


def build_chain_object(
    spec: ChainSpec,
    metal_mat: bpy.types.Material,
    has_pendant: bool,
    collection: bpy.types.Collection,
) -> tuple[bpy.types.Object, Vector, Vector]:
    """Create the draped chain + clasp mesh object supporting 8 jewellery chain styles."""
    kb = load_knowledge()
    style_cfg = kb["chain_standards"]["styles"][spec.style]

    pts, cum, total_len = build_drape_samples(spec.length_mm, has_pendant=has_pendant)
    front_pos, front_tang = sample_curve_at_s(pts, cum, total_len * 0.5)
    back_pos, back_tang = sample_curve_at_s(pts, cum, 0.0)

    link_w = spec.link_width_mm * MM
    wire_d = spec.wire_thickness_mm * MM
    clasp_half_gap = 4.6 * MM

    bm = bmesh.new()

    if spec.style == "rope":
        _build_rope_chain_bmesh(bm, pts, cum, total_len, clasp_half_gap, link_w, wire_d)
    elif spec.style == "snake":
        _build_snake_chain_bmesh(bm, pts, cum, total_len, clasp_half_gap, link_w)
    else:
        link_l = link_w * style_cfg["link_aspect"]
        twist_rad = math.radians(style_cfg["twist_deg"])
        pitch = max(link_l * 0.53, link_l - 2.25 * wire_d)
        pitch = min(pitch, link_l - 1.55 * wire_d)
        usable_len = max(0.05, total_len - 2.0 * clasp_half_gap)

        tmpl_short_v, tmpl_short_f = _make_link_template(spec.style, link_w, wire_d, link_l)
        tmpl_long_v, tmpl_long_f = _make_link_template(spec.style, link_w, wire_d, link_l * 1.65)

        up_world = Vector((0.0, 0.0, 1.0))
        _, prev_t = sample_curve_at_s(pts, cum, clasp_half_gap)
        normal = prev_t.cross(up_world)
        if normal.length < 1e-5:
            normal = Vector((0.0, 1.0, 0.0))
        normal.normalize()

        # Place links (figaro alternates 3 short + 1 long)
        if spec.style == "figaro":
            long_pitch = pitch * 1.72
            s_cur = clasp_half_gap + pitch * 0.5
            idx = 0
            positions: list[tuple[float, bool]] = []
            while s_cur < total_len - clasp_half_gap - pitch * 0.35:
                is_long = (idx % 4) == 3
                positions.append((s_cur, is_long))
                s_cur += long_pitch if is_long else pitch
                idx += 1
        else:
            n_links = max(16, int(round(usable_len / pitch)))
            actual_pitch = usable_len / n_links
            positions = [(clasp_half_gap + (i + 0.5) * actual_pitch, False) for i in range(n_links)]

        for idx, (s, is_long) in enumerate(positions):
            pos, tang = sample_curve_at_s(pts, cum, s)
            normal = (prev_t.rotation_difference(tang) @ normal).normalized()
            prev_t = tang
            binormal = tang.cross(normal).normalized()

            roll = idx * twist_rad
            cr, sr = math.cos(roll), math.sin(roll)
            n_rolled = normal * cr + binormal * sr
            b_rolled = -normal * sr + binormal * cr

            basis = Matrix((tang, n_rolled, b_rolled)).transposed().to_4x4()
            xform = Matrix.Translation(pos) @ basis

            tv, tf = (tmpl_long_v, tmpl_long_f) if is_long else (tmpl_short_v, tmpl_short_f)
            new_verts = [bm.verts.new(xform @ v) for v in tv]
            for f_idx in tf:
                f = bm.faces.new(tuple(new_verts[i] for i in f_idx))
                f.smooth = True

        # Satellite beads every ~18mm (skipping front pendant bail zone)
        if spec.style == "beaded":
            bead_spacing = 18.0 * MM
            n_beads = max(6, int(usable_len / bead_spacing))
            bead_r = max(link_w * 0.68, 1.35 * MM)
            for k in range(1, n_beads):
                sb = clasp_half_gap + (k / n_beads) * usable_len
                if abs(sb - total_len * 0.5) < 14.0 * MM:
                    continue
                bpos, _ = sample_curve_at_s(pts, cum, sb)
                res = bmesh.ops.create_icosphere(
                    bm, subdivisions=2, radius=bead_r, matrix=Matrix.Translation(bpos)
                )
                for v in res["verts"]:
                    for f in v.link_faces:
                        f.smooth = True

    _add_clasp_bmesh(bm, back_pos, back_tang, Vector((0.0, 0.0, 1.0)), wire_d, spec.clasp)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Ornix_Chain_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Ornix_Necklace_Chain", mesh)
    obj.data.materials.append(metal_mat)
    collection.objects.link(obj)
    return obj, front_pos, front_tang


def build_bust_stand_object(
    chain_spec: ChainSpec,
    has_pendant: bool,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a sculpted dark velvet jewellery display bust fitted to the necklace drape."""
    pts, cum, total_len = build_drape_samples(chain_spec.length_mm, has_pendant=has_pendant)
    front_pos, _ = sample_curve_at_s(pts, cum, total_len * 0.5)
    back_pos, _ = sample_curve_at_s(pts, cum, 0.0)
    left_pos, _ = sample_curve_at_s(pts, cum, total_len * 0.25)
    right_pos, _ = sample_curve_at_s(pts, cum, total_len * 0.75)

    # Fit bust neck/chest proportions around the necklace collar opening
    neck_half_w = max(0.042, abs(right_pos.x - left_pos.x) * 0.44)
    collar_center = (front_pos + back_pos) * 0.5
    tilt = math.radians(50.0)
    # Plane normal pointing up/forward from the 50-deg drape
    plane_n = Vector((0.0, -math.sin(tilt), math.cos(tilt))).normalized()
    slope_up = Vector((0.0, math.cos(tilt), math.sin(tilt))).normalized()

    bm = bmesh.new()
    n_seg = 56
    # Smoothly interpolated ergonomic display bust profile (z_off, rx, ry, y_shift)
    ctrl = [
        (-0.125, neck_half_w * 0.95, 0.038, 0.015),
        (-0.112, neck_half_w * 0.90, 0.036, 0.012),
        (-0.095, neck_half_w * 1.62, 0.048, -0.008),
        (-0.055, neck_half_w * 1.72, 0.052, -0.012),
        (-0.012, neck_half_w * 1.32, 0.045, -0.004),
        (0.024, neck_half_w * 0.92, 0.040, 0.008),
        (0.068, neck_half_w * 0.82, 0.038, 0.016),
        (0.084, neck_half_w * 0.78, 0.036, 0.018),
    ]
    sections: list[tuple[float, float, float, float]] = []
    for idx in range(len(ctrl) - 1):
        p0 = ctrl[max(0, idx - 1)]
        p1 = ctrl[idx]
        p2 = ctrl[idx + 1]
        p3 = ctrl[min(len(ctrl) - 1, idx + 2)]
        sub_steps = 4 if idx >= 1 else 2
        for s in range(sub_steps):
            t = s / sub_steps
            t2, t3 = t * t, t * t * t
            vals = []
            for k in range(4):
                v = 0.5 * (
                    (2 * p1[k])
                    + (-p0[k] + p2[k]) * t
                    + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3
                )
                vals.append(v)
            sections.append((vals[0], vals[1], vals[2], vals[3]))
    sections.append(ctrl[-1])

    anchor = collar_center - plane_n * 0.022 + slope_up * 0.008
    rings: list[list[bmesh.types.BMVert]] = []
    for z_off, rx, ry, y_shift in sections:
        ring = []
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / n_seg
            px = rx * math.cos(ang)
            py = ry * math.sin(ang) + y_shift
            # Blend slight chest angle so necklace drapes against front bust face
            p_world = anchor + Vector((px, py - z_off * 0.28, z_off))
            ring.append(bm.verts.new(p_world))
        rings.append(ring)

    for r_i in range(len(rings) - 1):
        ra, rb = rings[r_i], rings[r_i + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            f = bm.faces.new((ra[i], ra[inext], rb[inext], rb[i]))
            f.smooth = True

    # Cap top and bottom cleanly
    top_c = bm.verts.new(anchor + Vector((0.0, sections[-1][3] - sections[-1][0] * 0.28, sections[-1][0] + 0.002)))
    bot_c = bm.verts.new(anchor + Vector((0.0, sections[0][3] - sections[0][0] * 0.28, sections[0][0])))
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        f_top = bm.faces.new((rings[-1][i], rings[-1][inext], top_c))
        f_top.smooth = True
        bm.faces.new((bot_c, rings[0][inext], rings[0][i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Ornix_Bust_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new("Ornix_Bust_Velvet")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.012, 0.013, 0.017, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.96
    bsdf.inputs["Specular IOR Level"].default_value = 0.05
    bsdf.inputs["Sheen Weight"].default_value = 0.06
    bsdf.inputs["Sheen Roughness"].default_value = 0.75
    bsdf.inputs["Sheen Tint"].default_value = (0.08, 0.08, 0.10, 1.0)

    obj = bpy.data.objects.new("Ornix_Bust_Stand", mesh)
    obj.data.materials.append(mat)
    collection.objects.link(obj)
    return obj
