"""Modal 1xB200 runner for the PolicyGate Day-1 Halo Smoke Gate."""

from pathlib import Path
import modal

import os

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTES_ROOT = Path(os.environ.get("POLICYGATE_NOTES_ROOT", "/tmp/policygate_notes"))

app = modal.App("policygate-day1-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "policygate"), remote_path="/workspace/policygate")
    .add_local_dir(str(NOTES_ROOT / "wave3/p2_policygate/v2/code"), remote_path="/mnt/v2_code")
    .add_local_dir(str(NOTES_ROOT / "smoke_data"), remote_path="/mnt/smoke_data")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def run_smoke() -> dict:
    import json
    import os
    import subprocess
    from pathlib import Path

    for sub in ("hf", "hf/datasets", "tmp", "smoke_day1"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    res = subprocess.run(["python3", "/workspace/policygate/smoke_check.py"], check=False)
    volume.commit()
    report_path = Path("/mnt/halo/smoke_day1/smoke_report.json")
    if res.returncode != 0:
        raise RuntimeError(f"smoke_check.py exited with {res.returncode}")
    return json.loads(report_path.read_text())


@app.local_entrypoint()
def main() -> None:
    import json
    report = run_smoke.remote()
    out = NOTES_ROOT / "smoke_data" / "smoke_report.json"
    out.write_text(json.dumps(report, indent=2))
    print("Saved smoke report to", out)
