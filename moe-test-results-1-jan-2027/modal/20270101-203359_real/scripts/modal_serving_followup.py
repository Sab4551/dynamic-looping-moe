#!/usr/bin/env python3
"""Modal wrapper for the Paper 1 serving follow-up.

NOT RUN. No Modal job was started. No Modal credit was spent.

Requests 2 T4 GPUs in one container: gpu="T4:2".
Mounts volume moe-raw-data at /data and writes a new folder under /data/serving-followup.
Does not overwrite the earlier run at the volume root.
create_if_missing is False.

Download later, after a run, from the box:
    modal volume get moe-raw-data /serving-followup ./serving_followup_from_modal
    Files are stored at the volume root under serving-followup/. The container path /data is the mount.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("paper1-moe-serving-followup")
HERE = Path(__file__).resolve().parent
SETUP = Path("/workspace/moe-test-setup")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch", "transformers", "numpy", "matplotlib", "pyyaml", "huggingface_hub")
    .add_local_dir(str(HERE), remote_path="/root/moe-serving-followup", ignore=["practice_runs", "practice_runs/*", "__pycache__", "**/__pycache__"])
    .add_local_dir(
        str(SETUP / "model_source"),
        remote_path="/root/moe-test-setup/model_source",
        ignore=["**/__pycache__"],
    )
)


@app.function(image=image, gpu="T4:2", timeout=60 * 60)
def run_on_modal(volume_name: str = "moe-raw-data") -> dict:
    import torch
    if not os.path.ismount("/data"):
        raise RuntimeError("/data is not a mounted volume. Refusing to write raw data on the container disk.")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if count < 2:
        raise RuntimeError("Need 2 GPUs, found " + str(count) + ": " + str(names))
    out = Path("/data/serving-followup")
    out.mkdir(parents=True, exist_ok=True)
    weights = Path("/root/moe-test-setup/weights/checkpoint.pt")
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.is_file():
        from huggingface_hub import hf_hub_download
        src = hf_hub_download("Kameshr/looped-moe-gpt2-reasoning", "checkpoint.pt")
        weights.write_bytes(Path(src).read_bytes())
    env = os.environ.copy()
    env["MOE_SETUP_DIR"] = "/root/moe-test-setup"
    env["MOE_WEIGHTS"] = str(weights)
    env["MOE_SERVE_OUT_DIR"] = str(out)
    cmd = [
        sys.executable, "/root/moe-serving-followup/run_serving_followup.py",
        "--mode", "real", "--device", "cuda", "--world-size", "2",
        "--weights", str(weights),
        "--max-new-tokens", "8", "--max-slots", "4", "--repeats", "2",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, env=env)
    import zipfile
    runs = sorted(p for p in out.iterdir() if p.is_dir())
    zip_path = None
    if runs:
        run = runs[-1]
        zip_path = out / (run.name + ".zip")
        if not zip_path.exists():
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for f in run.rglob("*"):
                    if f.is_file():
                        z.write(f, f.relative_to(run.parent))
    modal.Volume.from_name(volume_name, create_if_missing=False).commit()
    return {
        "returncode": proc.returncode,
        "gpu_count": count,
        "gpu_names": names,
        "out": str(out),
        "zip": str(zip_path) if zip_path else None,
    }


@app.local_entrypoint()
def main(volume_name: str = "moe-raw-data"):
    vol = modal.Volume.from_name(volume_name, create_if_missing=False)
    result = run_on_modal.with_options(volumes={"/data": vol}).remote(volume_name)
    # The container commits the mounted volume itself. A commit here runs outside
    # the container and fails even when the run files were saved.
    print(result)
