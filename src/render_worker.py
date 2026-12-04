"""Subprocess CLI worker so bpy always executes on a clean main thread."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.engine.scene import build_and_export_necklace
from src.schema import NecklaceSpec


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a Blender build/render job from JSON.")
    parser.add_argument("--job", type=Path, required=True, help="Path to job payload JSON")
    args = parser.parse_args()

    with args.job.open("r", encoding="utf-8") as f:
        job = json.load(f)

    spec = NecklaceSpec.from_dict(job["spec"])
    artifacts = build_and_export_necklace(
        spec=spec,
        output_dir=Path(job["output_dir"]),
        basename=job.get("basename", "necklace"),
        render_png=bool(job.get("render_png", False)),
        export_glb=bool(job.get("export_glb", True)),
        save_blend=bool(job.get("save_blend", True)),
        samples=int(job.get("samples", 64)),
        resolution=(int(job.get("resolution", 1024)), int(job.get("resolution", 1024))),
        background=str(job.get("background", "obsidian")),
        lighting=str(job.get("lighting", "jeweller_softbox")),
        show_bust=bool(job.get("show_bust", False)),
        raytrace_quality=str(job.get("raytrace_quality", "standard")),
        custom_camera=job.get("camera"),
        photo_filename=job.get("photo_filename"),
        transparent_bg=bool(job.get("transparent_bg", False)),
        turntable_frames=int(job.get("turntable_frames", 0)),
    )
    print(json.dumps({"artifacts": artifacts}))


if __name__ == "__main__":
    main()
