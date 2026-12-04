"""Local HTTP server + JSON APIs for the Three.js studio UI and Cycles ray-tracing."""

from __future__ import annotations

import base64
import functools
import json
import mimetypes
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.llm_parser import (
    DEFAULT_MODEL,
    analyze_prompt_questions,
    classify_edit_cost,
    edit_feature_with_prompt,
    parse_necklace_prompt,
)
from src.orchestrator import OrnixOrchestrator
from src.schema import NecklaceSpec, load_knowledge

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")

# Serialize Blender worker invocations so output files are never overwritten concurrently
_BLENDER_LOCK = threading.Lock()


def _run_blender_job(root_dir: Path, job_payload: dict[str, Any]) -> dict[str, str]:
    """Run bpy in a fresh subprocess so Blender always executes on a main thread."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(job_payload, tmp)
        job_path = Path(tmp.name)

    try:
        with _BLENDER_LOCK:
            proc = subprocess.run(
                [sys.executable, "-m", "src.render_worker", "--job", str(job_path)],
                cwd=str(root_dir),
                capture_output=True,
                text=True,
                timeout=300,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"Blender worker failed (exit {proc.returncode}): {proc.stderr[-600:]}")
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and '"artifacts"' in line:
                return json.loads(line)["artifacts"]
        raise RuntimeError(f"Blender worker returned no artifact manifest: {proc.stdout[-400:]}")
    finally:
        job_path.unlink(missing_ok=True)


class _OrnixHandler(SimpleHTTPRequestHandler):
    root_dir: Path
    model_name: str = DEFAULT_MODEL
    llm_backend: str = "auto"
    orchestrator: OrnixOrchestrator | None = None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def _safe_out_dir(self, rel_dir: str) -> Path:
        candidate = (self.root_dir / rel_dir.lstrip("/")).resolve()
        if not str(candidate).startswith(str(self.root_dir)):
            raise ValueError("Invalid output directory path")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/knowledge":
            self._send_json(200, load_knowledge())
            return

        if parsed.path == "/api/jobs" and self.orchestrator is not None:
            self._send_json(200, {"jobs": self.orchestrator.list_jobs()})
            return

        if parsed.path.startswith("/api/jobs/") and self.orchestrator is not None:
            job_id = parsed.path.split("/api/jobs/", 1)[1]
            rec = self.orchestrator.get_job(job_id)
            self._send_json(200 if rec else 404, rec.to_dict() if rec else {"error": "Job not found"})
            return

        if parsed.path == "/api/photos":
            qs = urllib.parse.parse_qs(parsed.query)
            rel_dir = qs.get("dir", [""])[0]
            try:
                out_dir = self._safe_out_dir(rel_dir)
                photos: list[dict[str, str]] = []
                for p in sorted(list(out_dir.glob("*.png")) + list((out_dir / "photos").glob("*.png")), key=lambda x: x.stat().st_mtime, reverse=True):
                    rel = "/" + p.resolve().relative_to(self.root_dir).as_posix()
                    photos.append({"name": p.name, "url": f"{rel}?t={int(p.stat().st_mtime * 1000)}"})
                self._send_json(200, {"photos": photos})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body()
            if parsed.path == "/api/clarify":
                prompt = str(body.get("prompt") or "").strip()
                questions = analyze_prompt_questions(
                    prompt, model=self.model_name, backend=self.llm_backend
                )
                self._send_json(200, {"questions": questions})
            elif parsed.path == "/api/update-spec":
                self._handle_update_spec(body)
            elif parsed.path == "/api/edit-smart":
                self._handle_edit_smart(body)
            elif parsed.path == "/api/raytrace-photo":
                self._handle_raytrace_photo(body)
            elif parsed.path == "/api/save-snapshot":
                self._handle_save_snapshot(body)
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _handle_update_spec(self, body: dict[str, Any]) -> None:
        out_dir = self._safe_out_dir(str(body["out_dir"]))
        raw_spec = body.get("spec") or {}
        full_prompt = (body.get("full_prompt") or "").strip()
        scoped_feature = (body.get("scoped_feature") or "").strip()
        custom_prompt = (body.get("custom_prompt") or "").strip()

        if full_prompt:
            spec = parse_necklace_prompt(full_prompt, model=self.model_name, backend=self.llm_backend)
        elif scoped_feature and custom_prompt:
            current = NecklaceSpec.from_dict(raw_spec)
            spec = edit_feature_with_prompt(
                current,
                feature=scoped_feature,
                custom_prompt=custom_prompt,
                model=self.model_name,
                backend=self.llm_backend,
            )
        else:
            spec = NecklaceSpec.from_dict(raw_spec)

        spec_path = out_dir / "spec.json"
        with spec_path.open("w", encoding="utf-8") as f:
            json.dump(spec.to_dict(), f, indent=2)

        artifacts = _run_blender_job(
            self.root_dir,
            {
                "spec": spec.to_dict(),
                "output_dir": str(out_dir),
                "basename": "necklace",
                "render_png": False,
                "export_glb": True,
                "save_blend": True,
            },
        )

        ts = int(time.time() * 1000)
        rel_glb = "/" + Path(artifacts["glb"]).relative_to(self.root_dir).as_posix()
        rel_bust = "/" + Path(artifacts["bust_glb"]).relative_to(self.root_dir).as_posix()
        rel_spec = "/" + spec_path.resolve().relative_to(self.root_dir).as_posix()
        self._send_json(
            200,
            {
                "spec": spec.to_dict(),
                "glb_url": f"{rel_glb}?t={ts}",
                "bust_glb_url": f"{rel_bust}?t={ts}",
                "spec_url": f"{rel_spec}?t={ts}",
            },
        )

    def _handle_edit_smart(self, body: dict[str, Any]) -> None:
        out_dir = self._safe_out_dir(str(body["out_dir"]))
        old_spec = NecklaceSpec.from_dict(body["spec"])
        edit_prompt = str(body.get("edit_prompt") or "").strip()
        new_spec = parse_necklace_prompt(
            edit_prompt,
            model=self.model_name,
            previous_spec=old_spec,
            backend=self.llm_backend,
        )
        cost = classify_edit_cost(old_spec, new_spec)

        spec_path = out_dir / "spec.json"
        spec_path.write_text(json.dumps(new_spec.to_dict(), indent=2), encoding="utf-8")

        artifacts = _run_blender_job(
            self.root_dir,
            {
                "spec": new_spec.to_dict(),
                "output_dir": str(out_dir),
                "basename": "necklace",
                "render_png": False,
                "export_glb": True,
                "save_blend": True,
            },
        )
        ts = int(time.time() * 1000)
        rel_glb = "/" + Path(artifacts["glb"]).relative_to(self.root_dir).as_posix()
        rel_bust = "/" + Path(artifacts["bust_glb"]).relative_to(self.root_dir).as_posix()
        rel_spec = "/" + spec_path.resolve().relative_to(self.root_dir).as_posix()
        self._send_json(
            200,
            {
                "edit_cost": cost,
                "spec": new_spec.to_dict(),
                "glb_url": f"{rel_glb}?t={ts}",
                "bust_glb_url": f"{rel_bust}?t={ts}",
                "spec_url": f"{rel_spec}?t={ts}",
            },
        )

    def _handle_raytrace_photo(self, body: dict[str, Any]) -> None:
        out_dir = self._safe_out_dir(str(body["out_dir"]))
        spec = NecklaceSpec.from_dict(body["spec"])
        ts = int(time.time() * 1000)
        photo_rel_name = f"photos/raytrace_{ts}.png"
        (out_dir / "photos").mkdir(parents=True, exist_ok=True)

        samples = max(16, min(256, int(body.get("samples", 64))))
        res = max(512, min(2048, int(body.get("resolution", 1024))))
        background = str(body.get("background", "obsidian"))
        lighting = str(body.get("lighting", "jeweller_softbox"))
        show_bust = bool(body.get("show_bust", False))
        raytrace_quality = str(body.get("raytrace_quality", "standard"))
        camera = body.get("camera")

        artifacts = _run_blender_job(
            self.root_dir,
            {
                "spec": spec.to_dict(),
                "output_dir": str(out_dir),
                "basename": "necklace",
                "render_png": True,
                "export_glb": False,
                "save_blend": False,
                "samples": samples,
                "resolution": res,
                "background": background,
                "lighting": lighting,
                "show_bust": show_bust,
                "raytrace_quality": raytrace_quality,
                "camera": camera,
                "photo_filename": photo_rel_name,
            },
        )

        png_path = Path(artifacts["png"])
        rel_png = "/" + png_path.relative_to(self.root_dir).as_posix()
        self._send_json(200, {"photo": {"name": png_path.name, "url": f"{rel_png}?t={ts}"}})

    def _handle_save_snapshot(self, body: dict[str, Any]) -> None:
        out_dir = self._safe_out_dir(str(body["out_dir"]))
        data_url = str(body["image_data_url"])
        if "," not in data_url:
            raise ValueError("Invalid image data URL")
        _, encoded = data_url.split(",", 1)
        png_bytes = base64.b64decode(encoded)
        photos_dir = out_dir / "photos"
        photos_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        snap_path = photos_dir / f"snapshot_{ts}.png"
        snap_path.write_bytes(png_bytes)
        rel = "/" + snap_path.resolve().relative_to(self.root_dir).as_posix()
        self._send_json(200, {"photo": {"name": snap_path.name, "url": f"{rel}?t={ts}"}})


def serve_and_open_viewer(
    root_dir: Path,
    glb_path: Path,
    spec_path: Path | None = None,
    port: int = 0,
    open_browser: bool = True,
    model_name: str = DEFAULT_MODEL,
    llm_backend: str = "auto",
) -> None:
    """Serve root_dir over localhost and open the Three.js studio viewer."""
    root_resolved = root_dir.resolve()
    rel_glb = "/" + glb_path.resolve().relative_to(root_resolved).as_posix()
    rel_dir = "/" + glb_path.resolve().parent.relative_to(root_resolved).as_posix()
    bust_path = glb_path.resolve().parent / "bust.glb"
    query: dict[str, str] = {"model": rel_glb, "dir": rel_dir}
    if bust_path.exists():
        query["bust"] = "/" + bust_path.relative_to(root_resolved).as_posix()
    if spec_path and spec_path.exists():
        query["spec"] = "/" + spec_path.resolve().relative_to(root_resolved).as_posix()

    class BoundHandler(_OrnixHandler):
        pass

    BoundHandler.root_dir = root_resolved
    BoundHandler.model_name = model_name
    BoundHandler.llm_backend = llm_backend
    BoundHandler.orchestrator = OrnixOrchestrator(root_resolved)

    handler = functools.partial(BoundHandler, directory=str(root_resolved))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/web/viewer.html?{urllib.parse.urlencode(query)}"

    print(f"[Ornix] 3D Studio Viewer -> {url}")
    print("[Ornix] Press Ctrl+C to stop the viewer server.")

    if open_browser:
        threading.Timer(0.25, webbrowser.open, args=(url,)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Ornix] Viewer server stopped.")
    finally:
        server.server_close()
