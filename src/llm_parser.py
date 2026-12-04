"""Qwen3 Spec Extractor, Closed-Vocabulary Router (with retry), Prompt Engineer, and Edit Classifier."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from typing import Any

import requests

from src.schema import (
    VALID_CATEGORIES,
    VALID_COMPLEXITIES,
    VALID_STYLES,
    ImagePromptSpec,
    NecklaceSpec,
    load_knowledge,
    load_pipeline_config,
    validate_raw_spec_dict,
)

DEFAULT_MODEL = os.environ.get("ORNIX_MODEL", "qwen3:8b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

KNOWN_PARAMETRIC_MOTIFS = (
    ("dragon", "Sculpted Winged Dragon", 28.0, 24.0, True),
    ("butterfly", "Four-Winged Butterfly", 20.0, 22.0, True),
    ("crescent", "Celestial Crescent Moon", 22.0, 16.0, False),
    ("moon", "Celestial Crescent Moon", 22.0, 16.0, False),
    ("lotus", "Sculpted Lotus Flower", 20.0, 20.0, True),
    ("flower", "Sculpted Lotus Flower", 20.0, 20.0, True),
    ("infinity", "Braided Infinity Motif", 22.0, 14.0, True),
    ("snake", "Coiled Serpent Pendant", 24.0, 14.0, False),
    ("serpent", "Coiled Serpent Pendant", 24.0, 14.0, False),
    ("cross", "Sculpted Jeweller Cross", 24.0, 16.0, True),
    ("crown", "Royal Crown Pendant", 18.0, 19.0, False),
    ("star", "Sculpted Star Pendant", 20.0, 20.0, True),
    ("leaf", "Botanical Leaf Pendant", 22.0, 12.0, False),
    ("feather", "Sculpted Feather Pendant", 22.0, 12.0, False),
)


def _match_known_motif(text: str) -> tuple[str, str, float, float, bool] | None:
    lower = text.lower()
    for kw, title, h_mm, w_mm, default_gem in KNOWN_PARAMETRIC_MOTIFS:
        if kw in lower:
            return kw, title, h_mm, w_mm, default_gem
    return None


def _build_system_prompt(
    previous_spec: NecklaceSpec | None = None,
    scoped_feature: str | None = None,
) -> str:
    kb = load_knowledge()
    metals = ", ".join(kb["metals"].keys())
    finishes = ", ".join(kb["metal_finishes"].keys())
    gems = ", ".join(kb["gemstones"].keys())
    cuts = ", ".join(kb["gemstone_cuts"].keys())
    designs = ", ".join(kb["pendant_designs"].keys())
    settings = ", ".join(kb["setting_styles"].keys())
    bails = ", ".join(kb["bail_styles"].keys())
    chain_styles = ", ".join(kb["chain_standards"]["styles"].keys())
    known_motifs = ", ".join(sorted({m[0] for m in KNOWN_PARAMETRIC_MOTIFS}))

    prompt = f"""You are a master bench jeweller and CAD specification router.
Extract a strict closed-vocabulary JSON specification from the user's jewellery request.

CLOSED VOCABULARY (use exact keys only):
- category: {", ".join(VALID_CATEGORIES)}
- style: {", ".join(VALID_STYLES)}
- complexity: {", ".join(VALID_COMPLEXITIES)}
- route: parametric, open_ended
- metal.alloy: {metals}
- metal.finish: {finishes}
- chain.style: {chain_styles}
- chain.clasp: lobster, spring_ring
- pendant.design: {designs}
- pendant.gemstone.species: {gems}
- pendant.accent_species: {gems}
- pendant.gemstone.cut: {cuts}
- pendant.setting.style: {settings}
- pendant.bail.style: {bails}

ROUTING & DOMAIN RULES:
- Known parametric motifs: {known_motifs} (plus standard solitaire, three_stone, drop_dangle, cluster, teardrop_frame, medallion).
- If the request is a standard pendant/chain OR matches a known parametric motif, set route="parametric" and motif.is_known_parametric=true.
- If the request asks for any OTHER figurative/custom shape not in the known list (e.g. octopus, lion, phoenix, guitar, skull, angel, gargoyle), set route="open_ended", pendant.design="custom", motif.is_known_parametric=false, and fill motif.name + motif.shape_prompt.
- Standard chain lengths (mm): collar=350, choker=400, princess=450 (default), matinee=520, opera=700.
- If a shape/cut is named (heart, marquise, pear, cushion, princess, asscher, trillion, oval, emerald_step, round_brilliant, cabochon), use that exact cut.

FEW-SHOT EXAMPLES:
1) "gold necklace, whole green gemstone pendant"
-> category="pendant", route="parametric", style="minimalist", pendant.design="solitaire", gemstone={{"species":"emerald","cut":"cabochon"}}, setting={{"style":"bezel"}}, metal={{"alloy":"18k_yellow_gold","finish":"high_polish"}}
2) "vintage silver gothic phoenix pendant with ruby"
-> category="pendant", route="open_ended", style="vintage", complexity="intricate", motif={{"name":"gothic phoenix","is_known_parametric":false,"shape_prompt":"gothic phoenix with spread wings"}}, pendant.design="custom", gemstone={{"species":"ruby","cut":"oval"}}, metal={{"alloy":"sterling_silver","finish":"antique_oxidized"}}
3) "platinum signet ring with emerald"
-> category="ring", route="parametric", style="minimalist", metal={{"alloy":"platinum","finish":"high_polish"}}, pendant.design="solitaire", gemstone={{"species":"emerald","cut":"emerald_step"}}

Return ONLY valid JSON matching:
{{
  "title": "short descriptive name",
  "notes": "brief jeweller notes",
  "category": "pendant",
  "style": "realistic",
  "complexity": "moderate",
  "route": "parametric",
  "motif": {{"name": "", "is_known_parametric": true, "shape_prompt": ""}},
  "metal": {{"alloy": "...", "finish": "..."}},
  "chain": {{"style": "...", "length_mm": 450.0, "link_width_mm": 2.0, "wire_thickness_mm": 0.55, "clasp": "lobster"}},
  "pendant": {{
    "enabled": true,
    "design": "solitaire",
    "accent_species": "diamond",
    "gemstone": {{"species": "...", "cut": "...", "length_mm": 12.0, "width_mm": 9.0, "depth_mm": 5.6}},
    "setting": {{"style": "...", "prong_thickness_mm": 0.95, "wall_thickness_mm": 0.75, "halo_stone_diameter_mm": 1.5}},
    "bail": {{"style": "...", "inner_clearance_mm": 2.8}}
  }}
}}"""

    if previous_spec is not None:
        prompt += "\n\nCURRENT DESIGN SPEC:\n" + json.dumps(previous_spec.to_dict(), indent=2)
    if scoped_feature:
        prompt += (
            f"\n\nSTRICT SCOPE RULE: The user ONLY wants to customize '{scoped_feature}'. "
            "Modify ONLY the field(s) relevant to that feature and keep all other fields unchanged."
        )
    return prompt


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = _ANSI_RE.sub("", text)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned, strict=False)


def _call_ollama_http(system_prompt: str, user_prompt: str, model: str, think: bool = False) -> str:
    payload = {
        "model": model,
        "stream": False,
        "think": think,
        "format": "json",
        "keep_alive": "15s",
        "options": {"temperature": 0.15},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(
        OLLAMA_URL,
        proxies={"http": None, "https": None},
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _call_ollama_cli(system_prompt: str, user_prompt: str, model: str, think: bool = False) -> str:
    combined = f"{system_prompt}\n\nUSER PROMPT:\n{user_prompt}"
    proc = subprocess.run(
        [
            "ollama",
            "run",
            model,
            "--format",
            "json",
            f"--think={'true' if think else 'false'}",
            "--hidethinking",
            "--keepalive",
            "5s",
            "--nowordwrap",
            combined,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return proc.stdout


def _run_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    backend: str,
    think: bool = False,
) -> dict[str, Any]:
    raw_text = ""
    if backend in ("auto", "http"):
        try:
            raw_text = _call_ollama_http(system_prompt, user_prompt, model, think=think)
        except Exception:
            if backend == "http":
                raise
    if not raw_text and backend in ("auto", "cli"):
        raw_text = _call_ollama_cli(system_prompt, user_prompt, model, think=think)
    return _extract_json(raw_text)


def _run_llm_validated(
    system_prompt: str,
    user_prompt: str,
    model: str,
    backend: str,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Call LLM with schema validation and automatic error-feedback retries."""
    prompt_attempt = user_prompt
    last_parsed: dict[str, Any] = {}
    for attempt in range(max_retries + 1):
        try:
            last_parsed = _run_llm(system_prompt, prompt_attempt, model, backend, think=False)
            errors = validate_raw_spec_dict(last_parsed)
            if not errors:
                return last_parsed
            err_msg = "; ".join(errors)
        except Exception as exc:
            err_msg = f"JSON parse error: {exc}"

        if attempt < max_retries:
            prompt_attempt = (
                f"{user_prompt}\n\nPREVIOUS OUTPUT HAD VALIDATION ERRORS: {err_msg}. "
                "Fix ONLY those keys using exact allowed enum values and return valid JSON."
            )
    return last_parsed


def _generate_custom_shape_dsl(motif_prompt: str) -> dict[str, Any]:
    """Build motif directive for known parametric archetypes or open-ended target bounds."""
    lower_m = motif_prompt.lower()
    no_gem = any(k in lower_m for k in ("no gem", "without gem", "no stone", "plain metal", "only metal"))
    matched = _match_known_motif(lower_m)
    if matched:
        _, title, h_mm, w_mm, default_gem = matched
        want_gem = default_gem or any(g in lower_m for g in ("gem", "emerald", "ruby", "sapphire", "diamond", "stone"))
        return {
            "name": title,
            "height_mm": h_mm,
            "width_mm": w_mm,
            "include_main_gem": False if no_gem else want_gem,
            "gem_offset_norm": [0.0, 0.0, 0.15],
            "tubes": [],
            "plates": [],
            "accents": [],
        }

    return {
        "name": motif_prompt.strip()[:48] or "Open-Ended Custom Motif",
        "height_mm": 24.0,
        "width_mm": 20.0,
        "include_main_gem": not no_gem,
        "gem_offset_norm": [0.0, 0.0, 0.15],
        "tubes": [],
        "plates": [],
        "accents": [],
    }


def engineer_image_prompt(
    spec: NecklaceSpec,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    backend: str = "auto",
) -> ImagePromptSpec:
    """Rewrite a user jewellery request into a bold, clean SDXL prompt using category templates."""
    cfg = load_pipeline_config()
    cat = spec.category if spec.category in cfg["category_templates"] else "pendant"
    tmpl = cfg["category_templates"][cat]
    neg = cfg["negative_prompt"]

    sys_prompt = f"""You are a jewellery photography prompt engineer for SDXL.
Rewrite the client's idea into a clean, bold, single-object product prompt optimized for 3D reconstruction.
Rules:
- Category view: {tmpl['view']}
- Metal: {spec.metal.alloy.replace('_', ' ')} ({spec.metal.finish.replace('_', ' ')})
- Style: {spec.style}
- Simplify ultra-tiny filigree/faces/text into bold, sculptural, castable jewellery relief.
- Must depict ONE single centered piece on a plain uncluttered background with crisp silhouette.
Return ONLY JSON: {{"positive": "..."}}"""

    try:
        res = _run_llm(sys_prompt, user_prompt, model, backend, think=False)
        core = str(res.get("positive") or user_prompt).strip()
    except Exception:
        core = f"{spec.style} {spec.metal.alloy.replace('_', ' ')} {spec.motif.name or user_prompt}"

    positive = f"{core}, {tmpl['view']}, {tmpl['positive_suffix']}"
    return ImagePromptSpec(
        positive=positive,
        negative=neg,
        category_template=cat,
        seed=spec.image_prompt.seed or 42,
    )


def analyze_prompt_questions(
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Ask Qwen3 whether key jewellery details are missing and generate 1-4 clarifying questions."""
    sys_prompt = """You are a bespoke bench jeweller consulting a client before building their 3D jewellery.
Analyze the user's prompt. If important design details are missing or ambiguous, generate 2 to 4 short, helpful clarifying questions with realistic options.
Only ask about details the user did NOT already specify!
Possible missing details to check:
- Metal & Finish (e.g., 18K Yellow Gold High Polish vs Antique Oxidized Sterling Silver vs Rose Gold)
- Chain Style & Length (e.g., 400mm Choker, 450mm Princess Cable, 500mm Rope/Curb)
- Gemstone Species & Cut (if not specified, e.g., Cabochon vs Faceted Emerald-Cut vs Oval)
- Setting / Motif Style (e.g., Four-Prong vs Bezel vs Halo; or motif style/pose)

If the prompt is already specific, return {"questions": []}.
Return ONLY valid JSON:
{"questions": [{"id": "metal_finish", "question": "...", "options": ["...", "..."]}]}"""
    data = _run_llm(sys_prompt, user_prompt, model, backend, think=False)
    cleaned: list[dict[str, Any]] = []
    for q in (data.get("questions") or [])[:4]:
        if not isinstance(q, dict) or not q.get("question"):
            continue
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()][:5]
        if opts:
            cleaned.append(
                {
                    "id": str(q.get("id") or f"q_{len(cleaned)}"),
                    "question": str(q["question"]).strip(),
                    "options": opts,
                }
            )
    return cleaned


def parse_necklace_prompt(
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    previous_spec: NecklaceSpec | None = None,
    backend: str = "auto",
    force_route: str | None = None,
) -> NecklaceSpec:
    """Extract spec, determine parametric vs open-ended route, and engineer SDXL prompt if needed."""
    system_prompt = _build_system_prompt(previous_spec)
    parsed = _run_llm_validated(system_prompt, user_prompt, model, backend, max_retries=2)

    motif_text = (
        str((parsed.get("motif") or {}).get("name", ""))
        + " "
        + str((parsed.get("motif") or {}).get("shape_prompt", ""))
        + " "
        + user_prompt
    )
    known = _match_known_motif(motif_text)
    design = str((parsed.get("pendant") or {}).get("design", "solitaire")).lower()

    if force_route in ("parametric", "open_ended"):
        route = force_route
    elif known is not None or design != "custom":
        route = "parametric"
    else:
        route = "open_ended"

    parsed["route"] = route
    motif_dict = parsed.setdefault("motif", {})
    if isinstance(motif_dict, str):
        motif_dict = {"name": motif_dict}
        parsed["motif"] = motif_dict
    motif_dict["is_known_parametric"] = bool(known is not None or design != "custom")
    if not motif_dict.get("name"):
        motif_dict["name"] = known[1] if known else (design if design != "custom" else user_prompt[:40])

    if design == "custom" or route == "open_ended":
        parsed.setdefault("pendant", {})["design"] = "custom"
        parsed["pendant"]["custom_shape"] = _generate_custom_shape_dsl(
            motif_dict.get("shape_prompt") or motif_dict.get("name") or user_prompt
        )

    spec = NecklaceSpec.from_dict(parsed)
    if spec.route == "open_ended":
        spec.image_prompt = engineer_image_prompt(spec, user_prompt, model=model, backend=backend)
    return spec


def classify_edit_cost(old_spec: NecklaceSpec, new_spec: NecklaceSpec) -> str:
    """Classify an edit as 'cheap' (Blender only), 'medium' (gem swap), or 'expensive' (re-generate shape)."""
    if (
        old_spec.route != new_spec.route
        or old_spec.category != new_spec.category
        or old_spec.pendant.enabled != new_spec.pendant.enabled
        or old_spec.pendant.design != new_spec.pendant.design
        or old_spec.motif.name != new_spec.motif.name
        or old_spec.pendant.custom_shape != new_spec.pendant.custom_shape
    ):
        return "expensive"

    if (
        old_spec.pendant.gemstone != new_spec.pendant.gemstone
        or old_spec.pendant.setting != new_spec.pendant.setting
        or old_spec.pendant.accent_species != new_spec.pendant.accent_species
        or old_spec.gem_regions != new_spec.gem_regions
    ):
        return "medium"

    return "cheap"


def _merge_scoped_feature(base: dict[str, Any], candidate: dict[str, Any], feature: str) -> dict[str, Any]:
    """Copy only the targeted feature path from candidate onto base."""
    out = copy.deepcopy(base)
    if feature == "metal.alloy":
        out["metal"]["alloy"] = candidate.get("metal", {}).get("alloy", out["metal"]["alloy"])
    elif feature == "metal.finish":
        out["metal"]["finish"] = candidate.get("metal", {}).get("finish", out["metal"]["finish"])
    elif feature == "chain.style":
        out["chain"]["style"] = candidate.get("chain", {}).get("style", out["chain"]["style"])
        if "link_width_mm" in candidate.get("chain", {}):
            out["chain"]["link_width_mm"] = candidate["chain"]["link_width_mm"]
        if "wire_thickness_mm" in candidate.get("chain", {}):
            out["chain"]["wire_thickness_mm"] = candidate["chain"]["wire_thickness_mm"]
    elif feature == "chain.length_mm":
        out["chain"]["length_mm"] = candidate.get("chain", {}).get("length_mm", out["chain"]["length_mm"])
    elif feature == "pendant.design":
        pend_c = candidate.get("pendant", {})
        out["pendant"]["enabled"] = pend_c.get("enabled", out["pendant"]["enabled"])
        out["pendant"]["design"] = pend_c.get("design", out["pendant"]["design"])
        if "accent_species" in pend_c:
            out["pendant"]["accent_species"] = pend_c["accent_species"]
        if "custom_shape" in pend_c:
            out["pendant"]["custom_shape"] = pend_c["custom_shape"]
        if "motif" in candidate:
            out["motif"] = candidate["motif"]
        if "route" in candidate:
            out["route"] = candidate["route"]
    elif feature == "pendant.gemstone.species":
        gem_c = candidate.get("pendant", {}).get("gemstone", {})
        out["pendant"]["gemstone"]["species"] = gem_c.get("species", out["pendant"]["gemstone"]["species"])
    elif feature == "pendant.gemstone.cut":
        gem_c = candidate.get("pendant", {}).get("gemstone", {})
        new_cut = gem_c.get("cut", out["pendant"]["gemstone"]["cut"])
        out["pendant"]["gemstone"]["cut"] = new_cut
        if new_cut in ("round_brilliant", "princess", "asscher"):
            out["pendant"]["gemstone"]["width_mm"] = out["pendant"]["gemstone"]["length_mm"]
        elif "width_mm" in gem_c:
            out["pendant"]["gemstone"]["width_mm"] = gem_c["width_mm"]
        if "length_mm" in gem_c:
            out["pendant"]["gemstone"]["length_mm"] = gem_c["length_mm"]
    elif feature == "pendant.setting.style":
        set_c = candidate.get("pendant", {}).get("setting", {})
        out["pendant"]["setting"]["style"] = set_c.get("style", out["pendant"]["setting"]["style"])
    elif feature == "pendant.bail.style":
        bail_c = candidate.get("pendant", {}).get("bail", {})
        out["pendant"]["bail"]["style"] = bail_c.get("style", out["pendant"]["bail"]["style"])
    return out


def edit_feature_with_prompt(
    current_spec: NecklaceSpec,
    feature: str,
    custom_prompt: str,
    model: str = DEFAULT_MODEL,
    backend: str = "auto",
) -> NecklaceSpec:
    """Use Qwen3 to modify ONLY the specified feature while preserving the rest of the spec."""
    system_prompt = _build_system_prompt(previous_spec=current_spec, scoped_feature=feature)
    candidate = _run_llm_validated(system_prompt, custom_prompt, model, backend, max_retries=1)
    if feature == "pendant.design" and str(candidate.get("pendant", {}).get("design", "")).lower() == "custom":
        known = _match_known_motif(custom_prompt)
        candidate["route"] = "parametric" if known else "open_ended"
        candidate["motif"] = {
            "name": known[1] if known else custom_prompt[:40],
            "is_known_parametric": known is not None,
            "shape_prompt": custom_prompt,
        }
        candidate.setdefault("pendant", {})["custom_shape"] = _generate_custom_shape_dsl(custom_prompt)
    merged = _merge_scoped_feature(current_spec.to_dict(), candidate, feature)
    return NecklaceSpec.from_dict(merged)
