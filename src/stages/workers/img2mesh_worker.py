"""Isolated Hunyuan3D-2mini Image-to-3D worker (shape-only) for 8 GB VRAM."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from PIL import Image


def _install_dinov2_compat_shim() -> None:
    """Remap transformers-4.x Dinov2 state_dict keys to transformers-5.x module names."""
    from hy3dgen.shapegen.models.conditioner import SingleImageEncoder

    orig_load = SingleImageEncoder.load_state_dict

    def _compat_load_state_dict(self, state_dict, strict=True, assign=False):
        remapped = {}
        for k, v in state_dict.items():
            if "mlp.weights_in." in k:
                g_k = k.replace("mlp.weights_in.", "mlp.gate_proj.")
                u_k = k.replace("mlp.weights_in.", "mlp.up_proj.")
                v_gate, v_up = v.chunk(2, dim=0)
                remapped[g_k] = v_gate
                remapped[u_k] = v_up
                continue
            nk = (
                k.replace("attention.attention.query.", "attention.q_proj.")
                .replace("attention.attention.key.", "attention.k_proj.")
                .replace("attention.attention.value.", "attention.v_proj.")
                .replace("attention.output.dense.", "attention.o_proj.")
                .replace("mlp.weights_out.", "mlp.down_proj.")
            )
            remapped[nk] = v
        return orig_load(self, remapped, strict=strict, assign=assign)

    SingleImageEncoder.load_state_dict = _compat_load_state_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()

    job = json.loads(args.job.read_text(encoding="utf-8"))
    chosen_image = Path(job["chosen_image"])
    raw_mesh_path = Path(job["raw_mesh_path"])
    raw_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    model_id = str(job.get("model_id", "tencent/Hunyuan3D-2mini"))
    third_party_dir = Path(job["third_party_dir"])

    sys.path.insert(0, str(third_party_dir))
    _install_dinov2_compat_shim()
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    img = Image.open(chosen_image).convert("RGBA")
    if img.mode == "RGB" or min(img.getextrema()[3]) == 255:
        rembg = BackgroundRemover()
        img = rembg(img.convert("RGB"))
        del rembg
        gc.collect()

    subfolder = "hunyuan3d-dit-v2-mini" if "mini" in model_id.lower() else "hunyuan3d-dit-v2-0"
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_id,
        subfolder=subfolder,
        variant="fp16",
        use_safetensors=True,
        device="cuda",
        dtype=torch.float16,
    )
    pipe.enable_flashvdm(mc_algo="mc")

    meshes = pipe(
        image=img,
        num_inference_steps=int(job.get("steps", 25)),
        octree_resolution=int(job.get("octree_resolution", 256)),
        num_chunks=8000,
        mc_algo="mc",
        generator=torch.manual_seed(int(job.get("seed", 42))),
    )
    mesh = meshes[0]
    mesh.export(str(raw_mesh_path))

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "raw_mesh": str(raw_mesh_path.resolve()),
                "vertices": int(len(mesh.vertices)),
                "faces": int(len(mesh.faces)),
            }
        )
    )


if __name__ == "__main__":
    main()
