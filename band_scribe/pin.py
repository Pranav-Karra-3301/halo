"""Write immutable anonymous release pointers from a completed training receipt and public commit IDs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from public import CFG, HERE, sha


def pin(adapter, adapter_revision, dataset, dataset_revision, trained):
    for rev in (adapter_revision, dataset_revision):
        if not re.fullmatch("[a-f0-9]{40}", rev):
            raise ValueError("Use the immutable full 40-character Hub commit")
    for name in (adapter, dataset):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
            raise ValueError("Expected a public owner/repository ID")
    receipt = json.loads((trained / "training.json").read_text())
    checks = {
        "pilot": False,
        "base": CFG["model"],
        "revision": CFG["revision"],
        "seed": CFG["sft"]["seed"],
        "actual_steps": CFG["sft"]["max_steps"],
        "target_steps": CFG["sft"]["max_steps"],
    }
    if not all(receipt[k] == v for k, v in checks.items()):
        raise ValueError("Receipt is not a full run of the frozen recipe")
    hashes = {
        name: sha(trained / "adapter" / name) for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    if not all(h == receipt["adapter_hashes"][name] for name, h in hashes.items()):
        raise ValueError("Saved adapter differs from its training receipt")
    result = {
        "source_inventory": sha(HERE / "source.json"),
        "adapter": {"repo": adapter, "revision": adapter_revision, "files": hashes},
        "dataset": {"repo": dataset, "revision": dataset_revision},
    }
    with (HERE / "release.json").open("x") as f:
        f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("Wrote local release pins. Run the anonymous fetch check before using them.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-revision", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dataset-revision", required=True)
    ap.add_argument("--trained", type=Path, required=True)
    pin(**vars(ap.parse_args()))
