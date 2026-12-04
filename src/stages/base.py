"""VRAM budget guard and subprocess stage execution primitives."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.schema import load_pipeline_config


class StageUnavailableError(RuntimeError):
    """Raised when an optional Phase B AI model/runtime is not installed yet."""


class VRAMBudgetError(RuntimeError):
    """Raised when a stage's expected VRAM exceeds the configured GPU budget."""


class VRAMGuard:
    """Enforces sequential single-heavy-model execution within 8 GB VRAM bounds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_stage: str | None = None

    @contextmanager
    def acquire(self, stage_name: str, expected_vram_mb: int) -> Iterator[None]:
        cfg = load_pipeline_config()
        hw = cfg["hardware"]
        usable_mb = int(hw["max_vram_mb"]) - int(hw.get("safety_margin_mb", 400))
        if expected_vram_mb > usable_mb:
            raise VRAMBudgetError(
                f"Stage '{stage_name}' expects {expected_vram_mb} MB VRAM, exceeding usable budget {usable_mb} MB."
            )
        with self._lock:
            self.active_stage = stage_name
            try:
                yield
            finally:
                self.active_stage = None


GPU_VRAM_GUARD = VRAMGuard()


def run_subprocess_json(
    cmd: list[str],
    payload: dict[str, Any],
    cwd: Path,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run an isolated stage subprocess with a JSON job file and return its final JSON result."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(payload, tmp)
        job_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [*cmd, "--job", str(job_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Subprocess failed ({proc.returncode}): {proc.stderr[-600:]}")
        for line in reversed(proc.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{"):
                return json.loads(s)
        raise RuntimeError(f"Subprocess returned no JSON output: {proc.stdout[-400:]}")
    finally:
        job_path.unlink(missing_ok=True)
