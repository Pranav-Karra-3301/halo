"""Replay the supplementary 1,293-system ScoreLens evaluation on two stock Halo images.

Run from the Halo repository with Python 3.10+ on a Linux Docker host. The host
imports only the standard library. No network credentials or package installs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROVENANCE = HERE / "replay_provenance.json"
WORK = Path("/artifacts")
TEMPLATE = REPO / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
IMAGES = {
    "prepare":"public.ecr.aws/whitecircle/halo:blackwell-1.3.1",
    "decode":"public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1",
}
SEEDS = [42,43,44]
SIDES = ("base","tuned")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def helper_parts(path):
    """Read exact source bytes without importing or executing the historical builder."""
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    found = {}
    imports = {}

    def include(n, name):
        found[name] = ([n.lineno,n.end_lineno], b"".join(lines[n.lineno-1:n.end_lineno]))
        for sub in n.body if isinstance(n,ast.FunctionDef) else []:
            if isinstance(sub,ast.FunctionDef):
                include(sub, name+"."+sub.name)

    for node in ast.parse(data).body:
        if isinstance(node,ast.FunctionDef):
            include(node, node.name)
        elif isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            include(node,node.targets[0].id)
        elif isinstance(node,(ast.Import,ast.ImportFrom)):
            for alias in node.names:
                imports[alias.asname or alias.name] = (getattr(node,"module",None),alias.name)
    return found,imports


def verify_helpers(spec, subset, measured=None):
    binding = spec["dataset_helper_subset"]
    assert binding["measured_sha256"] == spec["files"]["sightread/build_dataset.py"]
    assert sha(subset) == binding["subset_sha256"], "Unexpected dataset helper subset"
    actual,imports = helper_parts(subset)
    definitions = binding["definitions"]
    assert len(actual) == 9 and actual.keys() == definitions.keys()
    for name, (where, block) in actual.items():
        assert where == definitions[name]["subset_lines"], name
        assert hashlib.sha256(block).hexdigest() == definitions[name]["sha256"], name
    if measured is not None:
        assert sha(measured) == binding["measured_sha256"], "Unexpected full measured builder"
        original,old_imports = helper_parts(measured)
        for label,source in imports.items():
            assert source == old_imports[label], label
        for name, (_, block) in actual.items():
            old_lines,old_block = original[name]
            assert old_lines == definitions[name]["measured_lines"] and block == old_block, name
        print("Verified all 9 retained definition blocks and all imported bindings against the measured builder.")
    return True


def validate(measured=None):
    """Fail closed on any drift in the exact code, IDs or immutable Hub revisions."""
    if not __debug__:
        raise RuntimeError("Replays must use Python without -O.")
    spec = read(PROVENANCE)
    assert spec["schema"] == "scorelens_blind_replay_1"
    assert spec["images"] == IMAGES and spec["evaluation_seeds"] == SEEDS
    assert spec["base"]["repo"] == "meta-models/Muse-Glimmer-30B"
    assert spec["base"]["revision"] == "1297fd7dfeac4598948a5d15886968435c81c2b7"
    assert spec["source"]["repo"] == "zzsi/olimpic"
    assert spec["source"]["revision"] == "f267af6c946503e1562fe7ef4110a407038504dc"
    assert spec["checkpoint"] and re.fullmatch(r"[0-9a-f]{40}",spec["checkpoint"]["revision"])
    assert re.fullmatch(r"pranavkarra/[A-Za-z0-9_.-]+",spec["checkpoint"]["repo"])
    assert set(spec["checkpoint"]["sha256"]) == {"adapter_model.safetensors","adapter_config.json"}
    assert spec["training"]["rows"] == {"train":7500,"test":160}
    assert spec["training"]["seed"] == 42
    for relpath, expected in spec["files"].items():
        path = (REPO / relpath).resolve()
        assert path.is_relative_to(REPO) and path.is_file(), relpath
        if relpath == "sightread/build_dataset.py":
            verify_helpers(spec,path,measured)
        else:
            assert sha(path) == expected, relpath
    ids = read(HERE / "blind_1293_ids.json")
    assert len(ids["samples"]) == 1293 and len({s["score_id"] for s in ids["samples"]}) == 100
    assert len({(s["score_id"],s["page_system"]) for s in ids["samples"]}) == 1293
    return spec


def prepare():
    """Stage only anonymous public snapshots, then perform the measured BF16 merge."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from peft import PeftModel
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from sightread.blind_extra import pack

    spec = validate()
    ds = spec["source"]
    for filename, expected in ds["sha256"].items():
        p = Path(hf_hub_download(ds["repo"], "data/"+filename, revision=ds["revision"],
                                 repo_type="dataset", token=False))
        assert sha(p) == expected, filename
    pack(WORK / "olimpic.zip")
    adapter = spec["checkpoint"]
    adapter_path = Path(snapshot_download(adapter["repo"], revision=adapter["revision"], token=False,
                                          allow_patterns=list(adapter["sha256"])))
    for filename, expected in adapter["sha256"].items():
        assert sha(adapter_path / filename) == expected, filename
    cfg = read(adapter_path / "adapter_config.json")
    assert cfg["base_model_name_or_path"] == spec["base"]["repo"]
    assert cfg.get("revision") == spec["base"]["revision"]
    base = spec["base"]
    origin = Path(snapshot_download(base["repo"],revision=base["revision"],token=False,
                                    allow_patterns=["*.safetensors","*.json","*.model","*.jinja","*.txt","*.tiktoken"]))
    assert origin.name == base["revision"] and (origin/"config.json").is_file()
    proc = AutoProcessor.from_pretrained(str(origin),local_files_only=True)
    proc.chat_template = TEMPLATE.read_text()
    model = AutoModelForImageTextToText.from_pretrained(
        str(origin), dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    peft = PeftModel.from_pretrained(model, str(adapter_path))
    assert len([n for n,_ in peft.named_parameters() if "lora_" in n]) == 734
    merged = peft.merge_and_unload(safe_merge=True)
    merged.eval()
    with torch.inference_mode():
        logits = merged(input_ids=torch.tensor([[1,2,3,4]],device="cuda")).logits
        assert torch.isfinite(logits).all().item()
    dest = WORK / "merged"
    dest.mkdir(exist_ok=False)
    merged.save_pretrained(str(dest),safe_serialization=True,max_shard_size="5GB")
    proc.save_pretrained(str(dest))
    shards = set(read(dest/"model.safetensors.index.json")["weight_map"].values())
    assert sum((dest / fn).stat().st_size for fn in shards) > 50_000_000_000
    write(WORK/"input.json", {"base":str(origin), "tuned":str(dest), "sha256":sha(WORK/"olimpic.zip")})


def summarize(results, spec):
    from sightread.verifier import aggregate_scores, bootstrap_score_clustered_ci, paired_bootstrap_score_clustered_ci

    expected = read(HERE/"blind_1293_ids.json")["samples"]
    historical = set(read(HERE/"reproduce_32_ids.json")["excluded_motif_flagged_scores"])
    current = set(spec["inputs"]["motif_flags_synthetic_only"])
    assert len(historical) == 10 and len(current) == 3 and current <= historical
    seen, measurements, digests = set(), {}, {}
    for seed in SEEDS:
        selected = {}
        for side in SIDES:
            d = results / str(seed) / side
            meta = read(d / "summary.json")
            path = d / "predictions.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            assert len(rows) == meta["n_evaluated"] == 1293
            assert meta["backend"] == "vllm" and meta["decoding"]["seed"] == seed
            assert meta["prompt_mode"] == ("fewshot_3_image_lmx" if side == "base" else "zero_shot_lmx")
            assert meta["force_user_channel"] and meta["decoding"]["temperature"] == 0.0
            assert not meta["decoding"]["do_sample"] and meta["decoding"]["max_new_tokens"] == 1536
            assert meta["fingerprint"] not in seen
            seen.add(meta["fingerprint"])
            assert all(r["idx"] == i and r["fingerprint"] == meta["fingerprint"] for i,r in enumerate(rows))
            assert all(all(r[k] == item[k] for k in ("score_id","page_system","sample_id"))
                       for r,item in zip(rows,expected,strict=True))
            gold = [(r["score_id"],r["page_system"],r["gt_lmx"]) for r in rows]
            assert hashlib.sha256(json.dumps(gold,separators=(",",":")).encode()).hexdigest() == spec["inputs"]["reference_sha256"]
            assert aggregate_scores([r["metrics"] for r in rows]) == meta["metrics"]
            selected[side] = rows
            digests[f"{seed}/{side}"] = {"file_sha256":sha(path),"packages":meta["packages"],
                "output_sha256":hashlib.sha256(json.dumps([r["pred_text"] for r in rows]).encode()).hexdigest()}
        per_seed = {}
        for name,excluded in (("full",set()),("unflagged_1125",historical),("excluding_three_flagged_scores",current)):
            slots = {s:[r for r in selected[s] if r["score_id"] not in excluded] for s in SIDES}
            count = len(slots["base"])
            if name == "unflagged_1125":
                assert count == 1125
            summary = {"systems":count,"distinct_scores":len({r["score_id"] for r in slots["base"]})}
            for side, rows in slots.items():
                summary[side] = {
                    "aggregates":aggregate_scores([r["metrics"] for r in rows]),
                    "note_event_f1":statistics.fmean(r["metrics"]["note_event_f1"] for r in rows),
                    "note_event_f1_ci95":bootstrap_score_clustered_ci(rows,"note_event_f1",seed=seed),
                    "empty_outputs":sum(not r["pred_text"].strip() for r in rows),
                    "length_capped":sum(r["truncated"] for r in rows)}
            summary["note_event_f1_delta_ci95"] = paired_bootstrap_score_clustered_ci(
                slots["base"],slots["tuned"],"note_event_f1",seed=seed)
            per_seed[name] = summary
        measurements[str(seed)] = per_seed
    means = {}
    for name in measurements["42"]:
        score = {s:statistics.fmean(v[name][s]["note_event_f1"] for v in measurements.values()) for s in SIDES}
        means[name] = {"note_event_f1":score,"gain_percentage_points":100*(score["tuned"]-score["base"])}
    return {"evaluation_seeds":SEEDS, "measurements":measurements, "note_event_f1_means":means,
            "results":digests, "provenance":spec,
            "interpretation":"Three greedy decodes per side on the same fixed test systems. Identical outputs are possible."}


def decode():
    """Six independent fresh processes in the same single-GPU container."""
    spec = validate()
    paths = read(WORK / "input.json")
    pack = WORK / "olimpic.zip"
    assert sha(pack) == paths["sha256"]
    out = WORK / "results"
    out.mkdir(exist_ok=False)
    for seed in SEEDS:
        for side in SIDES:
            cmd = [sys.executable,"-m","sightread.blind_extra","score",str(pack),
                   "--side",side,"--model",paths[side],"--seed",str(seed),"--out",str(out / str(seed) / side)]
            print("New replay",seed,side,flush=True)
            subprocess.run(cmd,cwd=REPO,check=True)
    write(WORK / "report.json",summarize(out,spec))


def command(stage, gpu, scratch, source):
    env = {"PYTHONDONTWRITEBYTECODE":"1","TOKENIZERS_PARALLELISM":"false",
           "HF_HOME":str(WORK/"hf"),"HF_HUB_DISABLE_IMPLICIT_TOKEN":"1","HOME":str(WORK/"home"),"USER":"scorelens","LOGNAME":"scorelens"}
    args = ["docker","run","--rm","--gpus",f"device={gpu}","--shm-size","16g",
            "--user",f"{os.getuid()}:{os.getgid()}","--workdir","/scorelens",
            "--mount",f"type=bind,src={scratch},dst={WORK}",
            "--mount",f"type=bind,src={source},dst=/scorelens,readonly"]
    if stage == "decode":
        args += ["--network","none"]
        env.update(HF_HUB_OFFLINE="1",VLLM_SERVER_DEV_MODE="0",VLLM_HOST_IP="127.0.0.1",OMP_NUM_THREADS="4",TORCHINDUCTOR_COMPILE_THREADS="4")
    else:
        env.update(CUDA_DEVICE_MAX_CONNECTIONS="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for key,value in env.items():
        args += ["--env",f"{key}={value}"]
    return args + ["--entrypoint","python3",IMAGES[stage],"-m","sightread.replay_blind","_"+stage]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("scorelens-blind-report.json"))
    parser.add_argument("--scratch-parent",type=Path,default=Path.cwd())
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--check",action="store_true",help="Verify source hashes and pins locally, without Docker.")
    parser.add_argument("--compare-builder",type=Path,help="Compare every retained definition and import to the archived full source.")
    args = parser.parse_args()
    spec = validate(args.compare_builder)
    if args.check:
        print("Validated 12 unchanged files, the 9-block source subset and checkpoint",spec["checkpoint"]["revision"])
        return
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out requires a new filename in an existing directory")
    if args.gpu < 0 or not args.scratch_parent.is_dir() or "," in str(args.scratch_parent.resolve()):
        parser.error("Choose an existing scratch directory without commas and a nonnegative GPU index")
    if shutil.which("docker") is None:
        parser.error("Docker with NVIDIA GPU support is required")
    t = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="scorelens-",dir=args.scratch_parent.resolve()) as tmp:
        scratch = Path(tmp)/"private"
        source = Path(tmp)/"source"
        (scratch/"home").mkdir(parents=True,mode=0o700)
        # Only the measured sources, launch wrapper and metadata enter either image.
        for fn in (*spec["files"],"sightread/replay_blind.py","sightread/replay_provenance.json"):
            dst = source / fn
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / fn,dst)
        for stage in ("prepare","decode"):
            print("Launching",IMAGES[stage],flush=True)
            subprocess.run(command(stage,args.gpu,scratch,source),check=True)
        report = read(scratch/"report.json")
        report["replay_wall_seconds"] = round(time.monotonic()-t,2)
        write(args.out,report)
        print(json.dumps(report["note_event_f1_means"],indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["_prepare"]:
        prepare()
    elif sys.argv[1:] == ["_decode"]:
        decode()
    else:
        main()
