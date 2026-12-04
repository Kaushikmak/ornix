"""Open-ended AI stage runners: SDXL T2I, VLM Selector (ornix-vlm), and Hunyuan3D-2mini."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import requests

from src.schema import ROOT_DIR, ImagePromptSpec, load_pipeline_config
from src.stages.base import GPU_VRAM_GUARD, StageUnavailableError, run_subprocess_json

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _resolve_ai_python(cfg: dict[str, Any]) -> Path:
    rel = cfg.get("paths", {}).get("ai_python", ".venv_ai/bin/python")
    # Keep venv symlink intact (do not .resolve()) so pyvenv.cfg site-packages load
    p = ROOT_DIR.resolve() / rel
    if not p.exists():
        raise StageUnavailableError(
            f"AI Python environment not found at {p}. Create .venv_ai with PyTorch cu128 first."
        )
    return p


def _unload_ollama_models() -> None:
    """Release any resident Ollama models from VRAM/RAM before heavy GPU stages."""
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        for line in ps.stdout.splitlines()[1:]:
            parts = line.split()
            if parts:
                subprocess.run(["ollama", "stop", parts[0]], capture_output=True, timeout=10)
    except Exception:
        pass


def _ollama_has_model(model_name: str) -> bool:
    try:
        proc = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
        return model_name in proc.stdout or model_name.split(":")[0] in proc.stdout
    except Exception:
        return False


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = _ANSI_RE.sub("", text)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"VLM output contained no JSON: {cleaned[:300]}")
    return json.loads(m.group(0), strict=False)


def _make_vlm_thumb(image_path: Path) -> Path:
    """Create a 384x384 thumbnail so Qwen2.5-VL processes 6x fewer vision tokens."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384))
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            im.save(tmp.name, format="JPEG", quality=88)
            return Path(tmp.name)
    except Exception:
        return image_path


def _query_vlm(model_name: str, image_path: Path, prompt: str, ollama_url: str) -> dict[str, Any]:
    """Query Ollama VLM on a single resized image (HTTP first, falling back to CLI)."""
    thumb = _make_vlm_thumb(image_path)
    raw_out = ""
    try:
        try:
            encoded = base64.b64encode(thumb.read_bytes()).decode("ascii")
            resp = requests.post(
                ollama_url,
                proxies={"http": None, "https": None},
                json={
                    "model": model_name,
                    "stream": False,
                    "format": "json",
                    "keep_alive": "120s",
                    "options": {"temperature": 0.1, "num_ctx": 1024, "num_predict": 128},
                    "messages": [{"role": "user", "content": prompt, "images": [encoded]}],
                },
                timeout=180,
            )
            resp.raise_for_status()
            raw_out = resp.json()["message"]["content"]
        except Exception:
            cli_prompt = f"{thumb.resolve()} {prompt}"
            proc = subprocess.run(
                [
                    "ollama",
                    "run",
                    model_name,
                    "--format",
                    "json",
                    "--keepalive",
                    "120s",
                    "--nowordwrap",
                    cli_prompt,
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            raw_out = proc.stdout
    finally:
        if thumb != image_path:
            thumb.unlink(missing_ok=True)
    return _extract_json(raw_out)


def run_t2i_candidates(
    image_prompt: ImagePromptSpec,
    candidates_dir: Path,
    num_candidates: int | None = None,
) -> list[Path]:
    """Generate 3-4 candidate product images in an isolated SDXL subprocess."""
    cfg = load_pipeline_config()
    sdxl_cfg = cfg["models"]["t2i_sdxl"]
    vram_mb = int(sdxl_cfg["expected_vram_mb"])
    ai_py = _resolve_ai_python(cfg)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    with GPU_VRAM_GUARD.acquire("t2i_sdxl", vram_mb):
        _unload_ollama_models()
        res = run_subprocess_json(
            [str(ai_py), "-m", "src.stages.workers.sdxl_worker"],
            {
                "model_id": sdxl_cfg["model_id"],
                "lora_path": sdxl_cfg.get("lora_path"),
                "positive": image_prompt.positive,
                "negative": image_prompt.negative,
                "num_candidates": num_candidates or int(sdxl_cfg.get("num_candidates", 4)),
                "steps": int(sdxl_cfg.get("steps", 28)),
                "seed": int(image_prompt.seed),
                "candidates_dir": str(candidates_dir.resolve()),
            },
            cwd=ROOT_DIR,
            timeout=600,
        )
    return [Path(p) for p in res["candidates"]]


def run_vlm_selector(
    candidate_paths: list[Path],
    motif_prompt: str,
) -> dict[str, Any]:
    """Score each candidate image individually via VLM and detect gemstone regions on the winner."""
    cfg = load_pipeline_config()
    vlm_cfg = cfg["models"]["vlm_selector"]
    model_name = str(vlm_cfg["name"])
    vram_mb = int(vlm_cfg["expected_vram_mb"])
    rubric = cfg["vlm_rubric"]
    ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")

    with GPU_VRAM_GUARD.acquire("vlm_selector", vram_mb):
        _unload_ollama_models()
        if not _ollama_has_model(model_name):
            raise StageUnavailableError(
                f"VLM selector '{model_name}' not installed. Run `ollama create {model_name} -f config/Modelfile.vlm`."
            )

        rubric_text = "; ".join(rubric)
        scores: list[float] = []
        reasons: list[str] = []
        for img_path in candidate_paths:
            score_prompt = (
                f"Evaluate this jewellery concept image for '{motif_prompt}' on: {rubric_text}. "
                'Return ONLY JSON: {"score": 8, "valid": true, "reason": "short note"}'
            )
            res = _query_vlm(model_name, img_path, score_prompt, ollama_url)
            sc = float(res.get("score", 0))
            if res.get("valid") is False:
                sc = min(sc, 3.0)
            scores.append(sc)
            reasons.append(str(res.get("reason", "")))

        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best_score = scores[best_idx]
        passed = best_score >= 5.0

        gem_regions: list[dict[str, Any]] = []
        if passed:
            gem_prompt = (
                "Inspect this jewellery piece. List up to 3 prominent gemstones visible for CAD replacement. "
                "If none, return empty list. "
                'Return ONLY JSON: {"gem_regions": [{"species": "emerald", "cut": "oval", "norm_pos": [0.0, 0.0, 0.3], "diameter_mm": 6.0}]}'
            )
            try:
                gem_res = _query_vlm(model_name, candidate_paths[best_idx], gem_prompt, ollama_url)
                gem_regions = gem_res.get("gem_regions") or []
            except Exception:
                gem_regions = []

        _unload_ollama_models()
        return {
            "passed": passed,
            "best_index": best_idx,
            "scores": scores,
            "reason": reasons[best_idx],
            "gem_regions": gem_regions,
        }


def run_img2mesh(
    chosen_image: Path,
    raw_mesh_path: Path,
    multiview_paths: list[Path] | None = None,
) -> Path:
    """Reconstruct raw 3D geometry (shape-only) in an isolated Hunyuan3D-2mini subprocess."""
    cfg = load_pipeline_config()
    primary = cfg["models"]["img2mesh_primary"]
    ai_py = _resolve_ai_python(cfg)
    third_party = (ROOT_DIR / "third_party" / "Hunyuan3D-2").resolve()
    if not third_party.exists():
        raise StageUnavailableError(f"Hunyuan3D-2 repo not found at {third_party}")

    with GPU_VRAM_GUARD.acquire("img2mesh_primary", int(primary["expected_vram_mb"])):
        _unload_ollama_models()
        res = run_subprocess_json(
            [str(ai_py), "-m", "src.stages.workers.img2mesh_worker"],
            {
                "chosen_image": str(chosen_image.resolve()),
                "raw_mesh_path": str(raw_mesh_path.resolve()),
                "model_id": primary["model_id"],
                "third_party_dir": str(third_party),
                "steps": 25,
                "octree_resolution": 256,
            },
            cwd=ROOT_DIR,
            timeout=600,
        )
    return Path(res["raw_mesh"])
