#!/usr/bin/env python3
"""Kaggle wrapper for the Paper 1 serving follow-up.

NOT RUN. No Kaggle job was started.

Saves under /kaggle/working/moe-serving-followup so the output stays in Kaggle Output.
Requires at least 2 CUDA GPUs. Records the GPU count it actually sees.
Does not change the paper or earlier MoE results.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/kaggle/working/moe-serving-followup")


def main() -> int:
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    info = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": count,
        "cuda_device_names": names,
        "note": "Expert-parallel serving needs at least 2 GPUs.",
    }
    (OUT / "kaggle_gpu_inventory.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    if count < 2:
        print("Fewer than 2 GPUs. Real expert-parallel run not started.", flush=True)
        return 2
    env = os.environ.copy()
    env["MOE_SERVE_OUT_DIR"] = str(OUT)
    setup = HERE
    if not (setup / "model_source" / "kameshr" / "config.yaml").is_file():
        found = None
        root = Path("/kaggle/input")
        if root.is_dir():
            for cfg in root.rglob("config.yaml"):
                if cfg.parent.name == "kameshr" and cfg.parent.parent.name == "model_source":
                    found = cfg.parent.parent.parent
                    break
        if found is None:
            print("Model source not found. Real run not started.", flush=True)
            return 1
        setup = found
    env["MOE_SETUP_DIR"] = str(setup)
    weights = Path("/kaggle/working/moe-serving-weights/checkpoint.pt")
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(
            repo_id="Kameshr/looped-moe-gpt2-reasoning",
            filename="checkpoint.pt",
            local_dir=str(weights.parent),
        )
        weights = Path(got)
        print("downloaded", weights, flush=True)
    env["MOE_WEIGHTS"] = str(weights)
    cmd = [
        sys.executable, str(HERE / "run_serving_followup.py"),
        "--mode", "real", "--device", "cuda", "--world-size", "2",
        "--weights", str(weights),
        "--max-new-tokens", "8", "--max-slots", "4", "--repeats", "2",
        "--out", str(OUT),
    ]
    proc = subprocess.run(cmd, env=env)
    runs = sorted(p for p in OUT.iterdir() if p.is_dir())
    if not runs:
        print("No run folder saved.", flush=True)
        return 1
    run = runs[-1]
    zip_path = Path("/kaggle/working") / (run.name + ".zip")
    if zip_path.exists():
        print("Zip already exists, not overwritten: " + str(zip_path), flush=True)
    else:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in run.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(run.parent))
        print("SAVED_ZIP=" + str(zip_path), flush=True)
    print("SAVED_RUN=" + str(run), flush=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
