"""Isolated SDXL (+ optional LoRA) Text-to-Image worker for 8 GB VRAM."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()

    job = json.loads(args.job.read_text(encoding="utf-8"))
    model_id = str(job.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0"))
    lora_path = job.get("lora_path")
    positive = str(job["positive"])
    negative = str(job.get("negative", ""))
    num_candidates = int(job.get("num_candidates", 4))
    steps = int(job.get("steps", 28))
    base_seed = int(job.get("seed", 42))
    width = int(job.get("width", 1024))
    height = int(job.get("height", 1024))
    out_dir = Path(job["candidates_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    if lora_path:
        pipe.load_lora_weights(str(lora_path))

    # 8 GB VRAM optimization for RTX 5060
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    elif hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    candidates: list[str] = []
    for i in range(num_candidates):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + i)
        img = pipe(
            prompt=positive,
            negative_prompt=negative,
            num_inference_steps=steps,
            guidance_scale=7.0,
            width=width,
            height=height,
            generator=gen,
        ).images[0]
        out_path = (out_dir / f"candidate_{i:02d}.png").resolve()
        img.save(out_path)
        candidates.append(str(out_path))

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(json.dumps({"candidates": candidates}))


if __name__ == "__main__":
    main()
