"""Sequential job queue, spec-keyed cache, artifact store, failure logger, and pipeline orchestrator."""

from __future__ import annotations

import hashlib
import json
import queue
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.llm_parser import (
    DEFAULT_MODEL,
    classify_edit_cost,
    edit_feature_with_prompt,
    parse_necklace_prompt,
)
from src.schema import ROOT_DIR, NecklaceSpec, load_pipeline_config
from src.stages.base import GPU_VRAM_GUARD, run_subprocess_json
from src.stages.open_ended import run_img2mesh, run_t2i_candidates, run_vlm_selector


@dataclass
class JobRecord:
    job_id: str
    prompt: str
    status: str = "queued"
    stage: str = "queued"
    progress: int = 0
    route: str = "parametric"
    edit_cost: str = "full"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    job_dir: str = ""
    cache_hit: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)
    error: str = ""
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_dict(data: Any) -> str:
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class OrnixOrchestrator:
    """Owns the sequential GPU job queue, artifact store, spec cache, and failure dataset."""

    def __init__(self, root_dir: Path = ROOT_DIR) -> None:
        self.root_dir = root_dir.resolve()
        cfg = load_pipeline_config()
        paths = cfg["paths"]
        self.jobs_dir = (self.root_dir / paths["jobs_dir"]).resolve()
        self.cache_dir = (self.root_dir / paths["cache_dir"]).resolve()
        self.failures_dir = (self.root_dir / paths["failures_dir"]).resolve()
        for d in (self.jobs_dir, self.cache_dir, self.failures_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._jobs: dict[str, JobRecord] = {}
        self._queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)]

    def submit_prompt(
        self,
        prompt: str,
        model: str = DEFAULT_MODEL,
        backend: str = "auto",
        render_png: bool = True,
        samples: int = 64,
        resolution: int = 1024,
        background: str = "obsidian",
        lighting: str = "jeweller_softbox",
        show_bust: bool = False,
        transparent_bg: bool = False,
        turntable_frames: int = 0,
        motif_file: Path | None = None,
        force_route: str | None = None,
    ) -> JobRecord:
        """Enqueue a new text-to-3D job on the sequential GPU worker."""
        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        rec = JobRecord(job_id=job_id, prompt=prompt, job_dir=str(job_dir))
        with self._lock:
            self._jobs[job_id] = rec
        self._queue.put(
            (
                job_id,
                {
                    "mode": "create",
                    "prompt": prompt,
                    "model": model,
                    "backend": backend,
                    "render_png": render_png,
                    "samples": samples,
                    "resolution": resolution,
                    "background": background,
                    "lighting": lighting,
                    "show_bust": show_bust,
                    "transparent_bg": transparent_bg,
                    "turntable_frames": turntable_frames,
                    "motif_file": str(motif_file.resolve()) if motif_file else None,
                    "force_route": force_route,
                },
            )
        )
        return rec

    def submit_spec(
        self,
        spec: NecklaceSpec,
        edit_cost: str = "cheap",
        render_png: bool = True,
        samples: int = 64,
        resolution: int = 1024,
        background: str = "obsidian",
        lighting: str = "jeweller_softbox",
        show_bust: bool = False,
        transparent_bg: bool = False,
        turntable_frames: int = 0,
        out_dir: Path | None = None,
    ) -> JobRecord:
        """Enqueue a direct spec build/render job (e.g., cheap/medium edit)."""
        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = (out_dir or (self.jobs_dir / job_id)).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        rec = JobRecord(
            job_id=job_id,
            prompt=spec.title,
            route=spec.route,
            edit_cost=edit_cost,
            job_dir=str(job_dir),
        )
        with self._lock:
            self._jobs[job_id] = rec
        self._queue.put(
            (
                job_id,
                {
                    "mode": "spec",
                    "spec": spec.to_dict(),
                    "render_png": render_png,
                    "samples": samples,
                    "resolution": resolution,
                    "background": background,
                    "lighting": lighting,
                    "show_bust": show_bust,
                    "transparent_bg": transparent_bg,
                    "turntable_frames": turntable_frames,
                },
            )
        )
        return rec

    def run_sync(self, rec: JobRecord, timeout: int = 360) -> JobRecord:
        """Wait for an enqueued job to finish (used by CLI)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if rec.status in ("completed", "failed"):
                return rec
            time.sleep(0.15)
        raise TimeoutError(f"Job {rec.job_id} did not finish within {timeout}s")

    def _log(self, rec: JobRecord, stage: str, progress: int, msg: str) -> None:
        with self._lock:
            rec.stage = stage
            rec.status = "running"
            rec.progress = progress
            rec.updated_at = time.time()
            rec.logs.append(f"[{stage}] {msg}")

    def _save_failure(self, rec: JobRecord, payload: dict[str, Any], err: str) -> None:
        fail_dir = self.failures_dir / rec.job_id
        fail_dir.mkdir(parents=True, exist_ok=True)
        job_dir = Path(rec.job_dir)
        for fname in ("spec.json", "prompts.json"):
            src = job_dir / fname
            if src.exists():
                shutil.copy2(src, fail_dir / fname)
        (fail_dir / "failure.json").write_text(
            json.dumps(
                {
                    "job_id": rec.job_id,
                    "prompt": rec.prompt,
                    "stage": rec.stage,
                    "error": err,
                    "payload": payload,
                    "logs": rec.logs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _worker_loop(self) -> None:
        while True:
            job_id, payload = self._queue.get()
            rec = self._jobs[job_id]
            try:
                self._execute_job(rec, payload)
                with self._lock:
                    rec.status = "completed"
                    rec.stage = "done"
                    rec.progress = 100
                    rec.updated_at = time.time()
            except Exception as exc:
                err_msg = f"{exc}\n{traceback.format_exc(limit=4)}"
                with self._lock:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.updated_at = time.time()
                    rec.logs.append(f"[failed] {exc}")
                self._save_failure(rec, payload, err_msg)
            finally:
                self._queue.task_done()

    def _execute_job(self, rec: JobRecord, payload: dict[str, Any]) -> None:
        job_dir = Path(rec.job_dir)
        cfg = load_pipeline_config()

        if payload["mode"] == "spec":
            spec = NecklaceSpec.from_dict(payload["spec"])
        else:
            self._log(rec, "routing", 10, f"Extracting spec & routing with {payload['model']}...")
            spec = parse_necklace_prompt(
                payload["prompt"],
                model=payload["model"],
                backend=payload["backend"],
                force_route=payload.get("force_route"),
            )
            if payload.get("motif_file"):
                mf = Path(payload["motif_file"])
                spec.pendant.enabled = True
                spec.pendant.design = "custom"
                spec.route = "parametric"
                spec.motif.name = mf.stem
                spec.motif.is_known_parametric = True
                spec.pendant.custom_shape = {
                    "name": mf.stem,
                    "motif_file": str(mf),
                    "height_mm": 24.0,
                    "width_mm": 20.0,
                    "include_main_gem": False,
                    "tubes": [],
                    "plates": [],
                    "accents": [],
                }

        rec.route = spec.route
        spec_path = job_dir / "spec.json"
        spec_path.write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")
        if spec.image_prompt.positive:
            (job_dir / "prompts.json").write_text(
                json.dumps(asdict(spec.image_prompt), indent=2), encoding="utf-8"
            )

        # Open-ended AI pipeline path (cached by shape key)
        if spec.route == "open_ended" and not (spec.pendant.custom_shape or {}).get("motif_file"):
            shape_key = _hash_dict(
                {
                    "category": spec.category,
                    "style": spec.style,
                    "motif": spec.motif.name,
                    "image_prompt": spec.image_prompt.positive,
                    "seed": spec.image_prompt.seed,
                }
            )
            cached_mesh = self.cache_dir / f"shape_{shape_key}" / "raw_mesh.glb"
            if cached_mesh.exists():
                self._log(rec, "cache", 65, f"Reusing cached open-ended mesh ({shape_key})")
                rec.cache_hit = True
            else:
                vlm_res: dict[str, Any] = {}
                candidates: list[Path] = []
                for reroll in range(2):
                    if reroll > 0:
                        spec.image_prompt.seed += 100
                        spec.image_prompt.positive += ", simplified bold silhouette"
                        self._log(rec, "t2i_reroll", 32, "VLM rejected batch; re-rolling with new seed...")
                    else:
                        self._log(rec, "t2i", 28, "Generating SDXL candidate images...")
                    candidates = run_t2i_candidates(
                        spec.image_prompt, job_dir / (f"candidates_r{reroll}" if reroll else "candidates")
                    )
                    self._log(rec, "vlm_select", 45, "Scoring candidates & locating gem regions via VLM...")
                    vlm_res = run_vlm_selector(candidates, spec.motif.shape_prompt or rec.prompt)
                    if vlm_res.get("passed", True):
                        break

                if not vlm_res.get("passed", True):
                    raise RuntimeError(f"VLM rejected candidate batch after reroll: {vlm_res.get('reason', 'low quality')}")
                best_idx = int(vlm_res.get("best_index", 0))
                chosen = candidates[max(0, min(len(candidates) - 1, best_idx))]
                shutil.copy2(chosen, job_dir / "chosen.png")
                if vlm_res.get("gem_regions"):
                    raw_d = spec.to_dict()
                    raw_d["gem_regions"] = vlm_res["gem_regions"]
                    spec = NecklaceSpec.from_dict(raw_d)
                    spec_path.write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")

                self._log(rec, "img2mesh", 62, "Running Image-to-3D reconstruction...")
                raw_mesh = job_dir / "raw_mesh.glb"
                run_img2mesh(job_dir / "chosen.png", raw_mesh)
                cached_mesh.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(raw_mesh, cached_mesh)

            spec.pendant.design = "custom"
            cs = spec.pendant.custom_shape or {}
            cs["motif_file"] = str(cached_mesh)
            spec.pendant.custom_shape = cs
            spec_path.write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")

        # Final Blender worker stage (spec + render options cache check)
        final_key = _hash_dict(
            {
                "spec": spec.to_dict(),
                "render_png": payload["render_png"],
                "samples": payload["samples"],
                "resolution": payload["resolution"],
                "background": payload["background"],
                "lighting": payload["lighting"],
                "show_bust": payload["show_bust"],
                "transparent_bg": payload.get("transparent_bg", False),
                "turntable_frames": payload.get("turntable_frames", 0),
            }
        )
        cache_out = self.cache_dir / f"final_{final_key}"
        if (cache_out / "necklace.glb").exists() and (not payload["render_png"] or (cache_out / "necklace.png").exists()):
            self._log(rec, "cache", 90, f"Reusing cached Blender artifacts ({final_key})")
            rec.cache_hit = True
            for f in cache_out.iterdir():
                if f.is_file():
                    dst = job_dir / f.name
                    shutil.copy2(f, dst)
                    if f.suffix == ".glb" and f.name == "necklace.glb":
                        rec.artifacts["glb"] = str(dst)
                    elif f.suffix == ".glb" and f.name == "bust.glb":
                        rec.artifacts["bust_glb"] = str(dst)
                    elif f.suffix == ".blend":
                        rec.artifacts["blend"] = str(dst)
                    elif f.name == "necklace.png":
                        rec.artifacts["png"] = str(dst)
                    elif f.name == "necklace_pendant.png":
                        rec.artifacts["pendant_png"] = str(dst)
        else:
            self._log(rec, "blender_worker", 80, "Running Blender geometry, materials & Cycles render...")
            blender_vram = int(cfg["models"]["blender_worker"]["expected_vram_mb"])
            import sys

            with GPU_VRAM_GUARD.acquire("blender_worker", blender_vram):
                res = run_subprocess_json(
                    [sys.executable, "-m", "src.render_worker"],
                    {
                        "spec": spec.to_dict(),
                        "output_dir": str(job_dir),
                        "basename": "necklace",
                        "render_png": payload["render_png"],
                        "export_glb": True,
                        "save_blend": True,
                        "samples": payload["samples"],
                        "resolution": payload["resolution"],
                        "background": payload["background"],
                        "lighting": payload["lighting"],
                        "show_bust": payload["show_bust"],
                        "transparent_bg": payload.get("transparent_bg", False),
                        "turntable_frames": payload.get("turntable_frames", 0),
                    },
                    cwd=self.root_dir,
                    timeout=360,
                )
            rec.artifacts = res["artifacts"]
            cache_out.mkdir(parents=True, exist_ok=True)
            for p_str in rec.artifacts.values():
                p = Path(p_str)
                if p.is_file():
                    shutil.copy2(p, cache_out / p.name)

        rec.artifacts["spec"] = str(spec_path)
        manifest_path = job_dir / "manifest.json"
        manifest_path.write_text(json.dumps(rec.to_dict(), indent=2), encoding="utf-8")
        rec.artifacts["manifest"] = str(manifest_path)
