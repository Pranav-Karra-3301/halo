"""Make completed stock Halo checkpoints auditable, without altering the training loop."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "band-complete.json"
ACK = "volume-commit.json"
STEPS = 160
TOTAL = 1024
REQUIRED = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(4194304):
            h.update(chunk)
        return h.hexdigest()


def atomic(path, value):
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_suffix(".json.pending")
    with pending.open("x") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2) + "\n")
        f.flush()
    os.replace(pending, path)


def identity():
    return {
        name: sha(HERE / name)
        for name in ("settings.json", "train.py", "checkpoints.py", "data.py", "digests.json")
    }


def material(path):
    data = {
        p.relative_to(path).as_posix(): sha(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and p.name not in (MARKER, ACK)
    }
    for name in REQUIRED:
        if name not in data or not (path / name).stat().st_size:
            raise ValueError(f"Required state missing: {name}")
    return data


def describe(path):
    state = json.loads((path / "trainer_state.json").read_text())
    step = state["global_step"]
    if state["max_steps"] != TOTAL or not 0 < step <= TOTAL or (step % STEPS and step != TOTAL):
        raise ValueError("Unexpected checkpoint step")
    if path.name != f"checkpoint-{step}":
        raise ValueError("Mismatched checkpoint name")
    return {"global_step": step, "max_steps": TOTAL, "recipe": identity(), "files": material(path)}


def verify(path, *, require_ack=False):
    marker = path / MARKER
    data = json.loads(marker.read_text())
    if data != describe(path):
        raise ValueError("Incomplete, changed, or incompatible checkpoint")
    if require_ack and json.loads((path / ACK).read_text()) != {"marker_sha256": sha(marker)}:
        raise ValueError("Checkpoint has no committed receipt")
    return data["global_step"]


def callback(wait_for_commit):
    from transformers import TrainerCallback

    class Completed(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            manifest = describe(path)
            atomic(path / MARKER, manifest)
            print(f"Verified checkpoint {state.global_step}", flush=True)
            if wait_for_commit:
                deadline = time.monotonic() + 100
                while not (path / ACK).is_file():
                    if time.monotonic() > deadline:
                        raise TimeoutError("No durable checkpoint receipt")
                    time.sleep(0.5)
                if json.loads((path / ACK).read_text()) != {"marker_sha256": sha(path / MARKER)}:
                    raise ValueError("Invalid checkpoint receipt")
            return control

    return Completed()
