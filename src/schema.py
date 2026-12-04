"""Structured jewellery specifications, closed-vocabulary validation, and config loader."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_PATH = ROOT_DIR / "data" / "jewellery_knowledge.json"
PIPELINE_CONFIG_PATH = ROOT_DIR / "config" / "pipeline.json"

VALID_CATEGORIES = ("pendant", "ring", "earring", "bracelet", "brooch")
VALID_STYLES = ("minimalist", "ornate", "vintage", "realistic", "stylized")
VALID_COMPLEXITIES = ("simple", "moderate", "intricate")
VALID_ROUTES = ("parametric", "open_ended")


def load_knowledge() -> dict[str, Any]:
    """Load physical, optical, and dimensional jewellery domain data."""
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_pipeline_config() -> dict[str, Any]:
    """Load hardware, model, category template, and path settings."""
    with PIPELINE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


@dataclass
class MetalSpec:
    alloy: str = "18k_yellow_gold"
    finish: str = "high_polish"


@dataclass
class ChainSpec:
    style: str = "cable"
    length_mm: float = 450.0
    link_width_mm: float = 2.0
    wire_thickness_mm: float = 0.55
    clasp: str = "lobster"


@dataclass
class GemstoneSpec:
    species: str = "emerald"
    cut: str = "emerald_step"
    length_mm: float = 12.0
    width_mm: float = 9.0
    depth_mm: float = 5.6


@dataclass
class SettingSpec:
    style: str = "four_prong"
    prong_thickness_mm: float = 0.95
    wall_thickness_mm: float = 0.75
    halo_stone_diameter_mm: float = 1.5


@dataclass
class BailSpec:
    style: str = "teardrop"
    inner_clearance_mm: float = 2.8


@dataclass
class MotifInfo:
    name: str = ""
    is_known_parametric: bool = True
    shape_prompt: str = ""


@dataclass
class ImagePromptSpec:
    positive: str = ""
    negative: str = ""
    category_template: str = "pendant"
    seed: int = 42


@dataclass
class GemRegionSpec:
    species: str = "emerald"
    cut: str = "oval"
    norm_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.2])
    diameter_mm: float = 6.0


@dataclass
class PendantSpec:
    enabled: bool = True
    design: str = "solitaire"
    accent_species: str = "diamond"
    gemstone: GemstoneSpec = field(default_factory=GemstoneSpec)
    setting: SettingSpec = field(default_factory=SettingSpec)
    bail: BailSpec = field(default_factory=BailSpec)
    custom_shape: dict[str, Any] | None = None


@dataclass
class NecklaceSpec:
    title: str = "Gold Emerald Pendant Necklace"
    notes: str = ""
    category: str = "pendant"
    style: str = "realistic"
    complexity: str = "moderate"
    route: str = "parametric"
    motif: MotifInfo = field(default_factory=MotifInfo)
    image_prompt: ImagePromptSpec = field(default_factory=ImagePromptSpec)
    gem_regions: list[GemRegionSpec] = field(default_factory=list)
    metal: MetalSpec = field(default_factory=MetalSpec)
    chain: ChainSpec = field(default_factory=ChainSpec)
    pendant: PendantSpec = field(default_factory=PendantSpec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NecklaceSpec":
        """Parse and sanitize a raw dict into a physically valid NecklaceSpec."""
        kb = load_knowledge()
        metals = kb["metals"]
        finishes = kb["metal_finishes"]
        gems = kb["gemstones"]
        valid_cuts = set(kb["gemstone_cuts"].keys())
        valid_designs = set(kb["pendant_designs"].keys())
        valid_settings = set(kb["setting_styles"].keys())
        valid_bails = set(kb["bail_styles"].keys())
        chain_styles = kb["chain_standards"]["styles"]

        category = str(raw.get("category", "pendant")).lower()
        if category not in VALID_CATEGORIES:
            category = "pendant"
        style = str(raw.get("style", "realistic")).lower()
        if style not in VALID_STYLES:
            style = "realistic"
        complexity = str(raw.get("complexity", "moderate")).lower()
        if complexity not in VALID_COMPLEXITIES:
            complexity = "moderate"
        route = str(raw.get("route", "parametric")).lower()
        if route not in VALID_ROUTES:
            route = "parametric"

        motif_raw = raw.get("motif") or {}
        if isinstance(motif_raw, str):
            motif_raw = {"name": motif_raw, "is_known_parametric": True}
        motif_info = MotifInfo(
            name=str(motif_raw.get("name", "")).strip(),
            is_known_parametric=bool(motif_raw.get("is_known_parametric", route == "parametric")),
            shape_prompt=str(motif_raw.get("shape_prompt", "")).strip(),
        )

        img_raw = raw.get("image_prompt") or {}
        img_prompt = ImagePromptSpec(
            positive=str(img_raw.get("positive", "")).strip(),
            negative=str(img_raw.get("negative", "")).strip(),
            category_template=str(img_raw.get("category_template", category)).lower(),
            seed=int(img_raw.get("seed", 42) or 42),
        )

        gem_regions: list[GemRegionSpec] = []
        for gr in raw.get("gem_regions") or []:
            if not isinstance(gr, dict):
                continue
            sp = str(gr.get("species", "emerald")).lower()
            if sp not in gems:
                sp = "emerald"
            g_cut = str(gr.get("cut", "oval")).lower()
            if g_cut not in valid_cuts:
                g_cut = "oval"
            pos = gr.get("norm_pos") or [0.0, 0.0, 0.2]
            if not isinstance(pos, list) or len(pos) < 2:
                pos = [0.0, 0.0, 0.2]
            gem_regions.append(
                GemRegionSpec(
                    species=sp,
                    cut=g_cut,
                    norm_pos=[
                        round(_clamp(pos[0], -1.0, 1.0), 4),
                        round(_clamp(pos[1], -1.0, 1.0), 4),
                        round(_clamp(pos[2] if len(pos) > 2 else 0.2, -1.0, 1.0), 4),
                    ],
                    diameter_mm=round(_clamp(gr.get("diameter_mm", 6.0), 1.5, 22.0), 2),
                )
            )

        metal_raw = raw.get("metal") or {}
        alloy = str(metal_raw.get("alloy", "18k_yellow_gold")).lower()
        if alloy not in metals:
            alloy = "18k_yellow_gold"
        finish = str(metal_raw.get("finish", "high_polish")).lower()
        if finish not in finishes:
            finish = "high_polish"

        chain_raw = raw.get("chain") or {}
        c_style = str(chain_raw.get("style", "cable")).lower()
        if c_style not in chain_styles:
            c_style = "cable"
        length_mm = _clamp(chain_raw.get("length_mm", 450.0), 340.0, 750.0)
        link_width_mm = _clamp(chain_raw.get("link_width_mm", 2.0), 1.2, 6.5)
        wire_thickness_mm = _clamp(
            chain_raw.get("wire_thickness_mm", link_width_mm * 0.28),
            0.35,
            min(2.2, link_width_mm * 0.42),
        )
        clasp = str(chain_raw.get("clasp", "lobster")).lower()
        if clasp not in ("lobster", "spring_ring"):
            clasp = "lobster"

        pend_raw = raw.get("pendant") or {}
        enabled = bool(pend_raw.get("enabled", True))
        design = str(pend_raw.get("design", "solitaire")).lower()
        if design not in valid_designs:
            design = "solitaire"

        accent_species = str(pend_raw.get("accent_species", "diamond")).lower()
        if accent_species not in gems:
            accent_species = "diamond"

        gem_raw = pend_raw.get("gemstone") or {}
        species = str(gem_raw.get("species", "emerald")).lower()
        if species not in gems:
            species = "emerald"

        cut = str(gem_raw.get("cut") or gems[species]["default_cut"]).lower()
        if cut not in valid_cuts:
            cut = gems[species]["default_cut"]

        equal_cuts = {"round_brilliant", "princess", "asscher"}
        g_len = _clamp(gem_raw.get("length_mm", 12.0), 4.0, 28.0)
        default_w = g_len if cut in equal_cuts else round(g_len * 0.76, 2)
        g_wid = _clamp(gem_raw.get("width_mm", default_w), 4.0, 26.0)
        if cut in equal_cuts:
            g_wid = g_len
        default_depth_ratio = 0.42 if cut == "cabochon" else 0.62
        g_dep = _clamp(
            gem_raw.get("depth_mm", round(min(g_len, g_wid) * default_depth_ratio, 2)),
            min(g_len, g_wid) * 0.30,
            min(g_len, g_wid) * 0.85,
        )

        set_raw = pend_raw.get("setting") or {}
        s_style = str(set_raw.get("style", "bezel" if cut == "cabochon" else "four_prong")).lower()
        if s_style not in valid_settings:
            s_style = "four_prong"
        prong_t = _clamp(set_raw.get("prong_thickness_mm", 0.95), 0.65, 1.8)
        wall_t = _clamp(set_raw.get("wall_thickness_mm", 0.75), 0.50, 1.8)
        halo_d = _clamp(set_raw.get("halo_stone_diameter_mm", 1.5), 1.0, 2.5)

        bail_raw = pend_raw.get("bail") or {}
        b_style = str(bail_raw.get("style", "teardrop")).lower()
        if b_style not in valid_bails:
            b_style = "teardrop"
        min_clearance = max(2.2, link_width_mm * 1.35)
        b_clear = _clamp(bail_raw.get("inner_clearance_mm", min_clearance), min_clearance, 7.0)

        custom_shape = _sanitize_custom_shape(pend_raw.get("custom_shape")) if design == "custom" else None

        return cls(
            title=str(raw.get("title") or f"{metals[alloy]['label']} Necklace").strip(),
            notes=str(raw.get("notes") or "").strip(),
            category=category,
            style=style,
            complexity=complexity,
            route=route,
            motif=motif_info,
            image_prompt=img_prompt,
            gem_regions=gem_regions,
            metal=MetalSpec(alloy=alloy, finish=finish),
            chain=ChainSpec(
                style=c_style,
                length_mm=round(length_mm, 2),
                link_width_mm=round(link_width_mm, 2),
                wire_thickness_mm=round(wire_thickness_mm, 2),
                clasp=clasp,
            ),
            pendant=PendantSpec(
                enabled=enabled,
                design=design,
                accent_species=accent_species,
                gemstone=GemstoneSpec(
                    species=species,
                    cut=cut,
                    length_mm=round(g_len, 2),
                    width_mm=round(g_wid, 2),
                    depth_mm=round(g_dep, 2),
                ),
                setting=SettingSpec(
                    style=s_style,
                    prong_thickness_mm=round(prong_t, 2),
                    wall_thickness_mm=round(wall_t, 2),
                    halo_stone_diameter_mm=round(halo_d, 2),
                ),
                bail=BailSpec(
                    style=b_style,
                    inner_clearance_mm=round(b_clear, 2),
                ),
                custom_shape=custom_shape,
            ),
        )


def validate_raw_spec_dict(raw: Any) -> list[str]:
    """Strictly validate closed-vocabulary LLM router output; returns error messages."""
    if not isinstance(raw, dict):
        return ["Root output must be a JSON object."]

    kb = load_knowledge()
    errors: list[str] = []

    if "category" in raw and str(raw["category"]).lower() not in VALID_CATEGORIES:
        errors.append(f"Invalid category '{raw['category']}'. Must be one of {VALID_CATEGORIES}.")
    if "style" in raw and str(raw["style"]).lower() not in VALID_STYLES:
        errors.append(f"Invalid style '{raw['style']}'. Must be one of {VALID_STYLES}.")
    if "complexity" in raw and str(raw["complexity"]).lower() not in VALID_COMPLEXITIES:
        errors.append(f"Invalid complexity '{raw['complexity']}'. Must be one of {VALID_COMPLEXITIES}.")
    if "route" in raw and str(raw["route"]).lower() not in VALID_ROUTES:
        errors.append(f"Invalid route '{raw['route']}'. Must be one of {VALID_ROUTES}.")

    metal = raw.get("metal")
    if not isinstance(metal, dict):
        errors.append("Missing required 'metal' object.")
    else:
        if metal.get("alloy") not in kb["metals"]:
            errors.append(f"Invalid metal.alloy '{metal.get('alloy')}'.")
        if metal.get("finish") not in kb["metal_finishes"]:
            errors.append(f"Invalid metal.finish '{metal.get('finish')}'.")

    chain = raw.get("chain")
    if not isinstance(chain, dict):
        errors.append("Missing required 'chain' object.")
    else:
        if chain.get("style") not in kb["chain_standards"]["styles"]:
            errors.append(f"Invalid chain.style '{chain.get('style')}'.")

    pend = raw.get("pendant")
    if not isinstance(pend, dict):
        errors.append("Missing required 'pendant' object.")
    else:
        if pend.get("design") not in kb["pendant_designs"]:
            errors.append(f"Invalid pendant.design '{pend.get('design')}'.")
        gem = pend.get("gemstone")
        if isinstance(gem, dict):
            if gem.get("species") not in kb["gemstones"]:
                errors.append(f"Invalid pendant.gemstone.species '{gem.get('species')}'.")
            if gem.get("cut") not in kb["gemstone_cuts"]:
                errors.append(f"Invalid pendant.gemstone.cut '{gem.get('cut')}'.")
        setting = pend.get("setting")
        if isinstance(setting, dict) and setting.get("style") not in kb["setting_styles"]:
            errors.append(f"Invalid pendant.setting.style '{setting.get('style')}'.")
        bail = pend.get("bail")
        if isinstance(bail, dict) and bail.get("style") not in kb["bail_styles"]:
            errors.append(f"Invalid pendant.bail.style '{bail.get('style')}'.")

    return errors


def _sanitize_custom_shape(raw: Any) -> dict[str, Any] | None:
    """Validate and clamp a procedural custom_shape DSL dict to safe mm bounds."""
    if not isinstance(raw, dict):
        return None

    height_mm = _clamp(raw.get("height_mm", 22.0), 10.0, 45.0)
    width_mm = _clamp(raw.get("width_mm", 18.0), 8.0, 40.0)
    include_main_gem = bool(raw.get("include_main_gem", False))
    gem_offset = raw.get("gem_offset_norm") or [0.0, 0.0, 0.0]
    if not isinstance(gem_offset, list) or len(gem_offset) < 2:
        gem_offset = [0.0, 0.0, 0.0]
    gem_offset = [
        _clamp(gem_offset[0], -0.8, 0.8),
        _clamp(gem_offset[1], -0.8, 0.8),
        _clamp(gem_offset[2] if len(gem_offset) > 2 else 0.0, -0.5, 0.5),
    ]

    tubes: list[dict[str, Any]] = []
    for t in (raw.get("tubes") or [])[:16]:
        if not isinstance(t, dict):
            continue
        pts = t.get("points") or []
        clean_pts = []
        for p in pts[:32]:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                x = _clamp(p[0], -1.2, 1.2)
                y = _clamp(p[1], -1.2, 1.2)
                z = _clamp(p[2] if len(p) > 2 else 0.0, -0.8, 0.8)
                clean_pts.append([round(x, 4), round(y, 4), round(z, 4)])
        if len(clean_pts) >= 2:
            tubes.append(
                {
                    "points": clean_pts,
                    "r_start_mm": round(_clamp(t.get("r_start_mm", 0.7), 0.25, 2.5), 3),
                    "r_mid_mm": round(_clamp(t.get("r_mid_mm", 1.1), 0.25, 2.8), 3),
                    "r_end_mm": round(_clamp(t.get("r_end_mm", 0.45), 0.20, 2.5), 3),
                    "closed": bool(t.get("closed", False)),
                }
            )

    plates: list[dict[str, Any]] = []
    for pl in (raw.get("plates") or [])[:10]:
        if not isinstance(pl, dict):
            continue
        pts = pl.get("points") or []
        clean_pts = []
        for p in pts[:40]:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                clean_pts.append([round(_clamp(p[0], -1.2, 1.2), 4), round(_clamp(p[1], -1.2, 1.2), 4)])
        if len(clean_pts) >= 3:
            plates.append(
                {
                    "points": clean_pts,
                    "thickness_mm": round(_clamp(pl.get("thickness_mm", 1.6), 0.6, 4.5), 3),
                    "z_offset_mm": round(_clamp(pl.get("z_offset_mm", 0.0), -2.5, 2.5), 3),
                    "smooth": bool(pl.get("smooth", True)),
                }
            )

    accents: list[dict[str, Any]] = []
    for ac in (raw.get("accents") or [])[:16]:
        if not isinstance(ac, dict):
            continue
        pos = ac.get("pos") or [0.0, 0.0, 0.0]
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            accents.append(
                {
                    "pos": [
                        round(_clamp(pos[0], -1.2, 1.2), 4),
                        round(_clamp(pos[1], -1.2, 1.2), 4),
                        round(_clamp(pos[2] if len(pos) > 2 else 0.2, -0.8, 0.8), 4),
                    ],
                    "diameter_mm": round(_clamp(ac.get("diameter_mm", 1.6), 0.8, 6.0), 3),
                    "kind": "gem" if str(ac.get("kind", "gem")) == "gem" else "metal_bead",
                }
            )

    return {
        "name": str(raw.get("name", "Custom Motif")).strip()[:64],
        "motif_file": str(raw["motif_file"]).strip() if raw.get("motif_file") else None,
        "height_mm": round(height_mm, 2),
        "width_mm": round(width_mm, 2),
        "include_main_gem": include_main_gem,
        "gem_offset_norm": gem_offset,
        "tubes": tubes,
        "plates": plates,
        "accents": accents,
    }
