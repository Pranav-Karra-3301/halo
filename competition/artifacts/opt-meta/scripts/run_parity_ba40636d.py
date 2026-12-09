"""Modal B200 FP32 ground-truth + 5-step multi-step adapter-update parity proof on locked opt-meta ba40636d.

Runs inside official `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, reusing cached
`meta-models/Muse-Glimmer-30B` on Modal Volume v2 `halo-opt-meta-cache`.
Zero modifications to `halo/` or `scripts/`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-opt-meta-parity-audit"
VOLUME_NAME = "halo-opt-meta-cache"
BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
HEAD_COMMIT = "ba40636d00221263f76f45721177019201f5b433"
ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

# Published Modal pricing (2026-12-07)
B200_USD_PER_SEC = 0.002081
CPU_USD_PER_SEC = 0.0000131
MEM_USD_PER_SEC = 0.00000222

_COMMON_IMAGE_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "TRITON_CACHE_DIR": "/tmp/triton-cache",
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
}

_LEGACY_BUILDER_FIX = (
    "python -c \"import aiohttp, typing_extensions; assert hasattr(aiohttp, 'SocketFactoryType')\" "
    "|| pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"
)

IMAGE = (
    modal.Image.from_registry(BLACKWELL_IMAGE_TAG, add_python=None)
    .entrypoint([])
    .run_commands(_LEGACY_BUILDER_FIX)
    .env(_COMMON_IMAGE_ENV)
)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)

VOL_ROOT = Path("/vol")
VOL_HALO_MIRROR = VOL_ROOT / "git" / "halo-competition"
VOL_HF_CACHE = VOL_ROOT / "hf_cache"
VOL_REF_DATA = VOL_ROOT / "ref_root" / "data"
VOL_RUNS = VOL_ROOT / "runs"


_PARITY_WORKER_SRC = r'''#!/usr/bin/env python
"""Inner subprocess parity worker: runs exact scripts/training/sft.py via runpy, intercepting run_trainer."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

import torch
from datasets import DatasetDict

REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _set_attn_impl(model, impl: str) -> None:
    seen = set()
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and id(cfg) not in seen:
            seen.add(id(cfg))
            cfg._attn_implementation = impl
            tc = getattr(cfg, "text_config", None)
            if tc is not None and id(tc) not in seen:
                seen.add(id(tc))
                tc._attn_implementation = impl
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg._attn_implementation = impl
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            tc._attn_implementation = impl


def _trainable_lora_params(model) -> list[tuple[str, torch.nn.Parameter]]:
    return sorted(
        [(n, p) for n, p in model.named_parameters() if p.requires_grad],
        key=lambda kv: kv[0],
    )


def _compute_grad_norms(named_params: list[tuple[str, torch.nn.Parameter]]) -> tuple[float, float, int, int]:
    grads = [p.grad for _, p in named_params if p.grad is not None]
    if not grads:
        return 0.0, 0.0, 0, 0
    norms_foreach = torch._foreach_norm(grads, 2.0)
    foreach_norm = float(torch.linalg.vector_norm(torch.stack(norms_foreach), 2.0).item())
    sq_sum = 0.0
    nonzero_count = 0
    for g in grads:
        gf = g.detach().float()
        n2 = float(torch.dot(gf.reshape(-1), gf.reshape(-1)).item())
        if n2 > 0.0:
            nonzero_count += 1
        sq_sum += n2
    return math.sqrt(sq_sum), foreach_norm, len(grads), nonzero_count


def _save_nonzero_grads(named_params: list[tuple[str, torch.nn.Parameter]], path: Path) -> int:
    payload = {}
    for name, p in named_params:
        if p.grad is not None:
            gf = p.grad.detach().float()
            if float(gf.abs().max().item()) > 0.0:
                payload[name] = gf.cpu()
    torch.save(payload, path)
    return len(payload)


def _save_lora_weights(named_params: list[tuple[str, torch.nn.Parameter]], path: Path) -> int:
    payload = {name: p.detach().float().cpu() for name, p in named_params}
    torch.save(payload, path)
    return len(payload)


def _attach_head_batch_meta_if_present(cpu_batch: dict, cuda_batch: dict) -> None:
    try:
        from halo.trainers import sft as sft_mod
        extract_fn = getattr(sft_mod, "_extract_cpu_batch_meta", None)
        attach_fn = getattr(sft_mod, "_attach_cuda_batch_meta", None)
        if extract_fn is not None and attach_fn is not None:
            all_attended, valid_idx_cpu, shifted_len = extract_fn(cpu_batch)
            attach_fn(cuda_batch, all_attended, valid_idx_cpu, shifted_len)
    except Exception as exc:
        print(f"[worker] meta attach skipped: {exc}", flush=True)


def _move_batch_to_cuda(batch: dict) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to("cuda:0", non_blocking=False)
        else:
            out[k] = v
    return out


def _clear_mask_memos(batch: dict) -> None:
    mask = batch.get("attention_mask")
    if isinstance(mask, torch.Tensor):
        for attr in ("_halo_unpad_data", "_halo_all_attended", "_flex_sliding_block_masks", "_flex_sliding_documents"):
            if hasattr(mask, attr):
                delattr(mask, attr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ref-data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--probe-shapes", default="1024x1,4096x1,8192x1,2048x16")
    parser.add_argument("--attn-impls", default="flash_attention_4")
    parser.add_argument("--run-multistep", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--save-init-lora", default="")
    parser.add_argument("--verify-init-lora", default="")
    parser.add_argument("--load-init-lora", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_data_root = Path(args.ref_data_root)
    probe_shapes = [s.strip() for s in args.probe_shapes.split(",") if s.strip()]
    attn_impls = [s.strip() for s in args.attn_impls.split(",") if s.strip()]

    # For FP32, stream shards directly to GPU 0 so 120 GB FP32 weights never sit in CPU RAM.
    if args.fp32:
        import halo.model_loading.parallel.whole_model as wm
        orig_fpv = wm.from_pretrained_verified

        def direct_gpu_fpv(model_class, model_name_or_path, **kwargs):
            kwargs["device_map"] = {"": 0}
            kwargs["low_cpu_mem_usage"] = True
            return orig_fpv(model_class, model_name_or_path, **kwargs)

        wm.from_pretrained_verified = direct_gpu_fpv

    import halo.entrypoints.script as script_runner
    from scripts.benchmarks.reference.recording import batch_digest as ref_batch_digest
    from halo.trainers.distributed_trainer import DistributedTrainerMixin

    orig_run_trainer = script_runner.run_trainer
    summary: dict = {
        "tag": args.tag,
        "git_head": os.popen("git rev-parse HEAD").read().strip(),
        "fp32": bool(args.fp32),
        "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "probes": {},
        "multistep": None,
        "init_lora_check": None,
    }

    def intercepted_run_trainer(trainer, context, *, method_name, extra_start_log=None):
        model = trainer.model
        named_params = _trainable_lora_params(model)
        summary["num_trainable_lora_tensors"] = len(named_params)
        summary["num_trainable_lora_params"] = sum(p.numel() for _, p in named_params)
        summary["param_dtypes"] = sorted({str(p.dtype) for _, p in named_params})
        summary["base_param_dtypes"] = sorted({str(p.dtype) for _, p in model.named_parameters() if not p.requires_grad})
        summary["fp32_matmul_precision"] = torch.get_float32_matmul_precision()
        summary["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        summary["model_accepts_loss_kwargs"] = bool(getattr(trainer, "model_accepts_loss_kwargs", False))
        orig_attn_impl = getattr(model.config, "_attn_implementation", None)
        summary["loaded_attn_impl"] = str(orig_attn_impl)

        # Save, verify, or load initial LoRA state so every comparison shares exact lora_A init.
        if args.save_init_lora:
            _save_lora_weights(named_params, Path(args.save_init_lora))
            summary["init_lora_check"] = {"action": "saved", "tensors": len(named_params)}
        elif args.verify_init_lora:
            ref_init = torch.load(args.verify_init_lora, map_location="cpu", weights_only=True)
            max_diff = 0.0
            for name, p in named_params:
                diff = float((p.detach().float().cpu() - ref_init[name]).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
            summary["init_lora_check"] = {
                "action": "verified_natural_init",
                "tensors": len(named_params),
                "max_abs_diff_vs_base": max_diff,
                "exact_match": max_diff == 0.0,
            }
            print(f"[{args.tag}] init_lora verify max_abs_diff={max_diff}", flush=True)
        elif args.load_init_lora:
            ref_init = torch.load(args.load_init_lora, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, p in named_params:
                    p.copy_(ref_init[name].to(device=p.device, dtype=p.dtype))
            summary["init_lora_check"] = {"action": "loaded_from_base_bf16_init", "tensors": len(named_params)}
            print(f"[{args.tag}] loaded exact base init_lora into {len(named_params)} tensors", flush=True)

        # Phase 1: Step-1 exact probes across shapes and attention backends.
        model.train()
        for shape_str in probe_shapes:
            seq_s, batch_s = shape_str.split("x")
            seq_len, batch_sz = int(seq_s), int(batch_s)
            ds_path = ref_data_root / f"s{seq_len}" / "halo"
            ds = DatasetDict.load_from_disk(str(ds_path))["train"]
            rows = [ds[i] for i in range(batch_sz)]
            cpu_batch = trainer.data_collator(rows)
            b_digest = ref_batch_digest(cpu_batch)
            total_valid = int((cpu_batch["labels"][..., 1:] != -100).sum().item())

            for impl in attn_impls:
                key = f"{shape_str}__{impl}"
                _set_attn_impl(model, impl)
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t_probe = time.perf_counter()
                try:
                    if args.fp32 and batch_sz > 4:
                        # Exact-sum FP32 micro-batching (4 rows/chunk) for 2048x16: mathematically exact full-batch loss & grad.
                        chunk_sz = 4
                        total_loss = 0.0
                        chunks_run = 0
                        for start in range(0, batch_sz, chunk_sz):
                            sub_rows = rows[start : start + chunk_sz]
                            sub_cpu = trainer.data_collator(sub_rows)
                            sub_valid = int((sub_cpu["labels"][..., 1:] != -100).sum().item())
                            sub_cuda = _move_batch_to_cuda(sub_cpu)
                            _clear_mask_memos(sub_cuda)
                            # Compute exact mean loss on chunk, weight by sub_valid / total_valid -> sum_CE / total_valid.
                            sub_loss = trainer.compute_loss(model, sub_cuda, num_items_in_batch=None)
                            weighted = sub_loss * (float(sub_valid) / float(total_valid))
                            weighted.backward()
                            total_loss += float(weighted.detach().cpu().item())
                            chunks_run += 1
                            del sub_cuda, sub_loss, weighted
                        loss_val = total_loss
                        exec_mode = f"fp32_exact_microbatch_x{chunks_run}"
                    else:
                        cuda_batch = _move_batch_to_cuda(cpu_batch)
                        _clear_mask_memos(cuda_batch)
                        if not args.fp32 and impl.startswith("flash_attention"):
                            _attach_head_batch_meta_if_present(cpu_batch, cuda_batch)
                        num_items = torch.tensor(total_valid, device="cuda:0")
                        loss = trainer.compute_loss(model, cuda_batch, num_items_in_batch=num_items)
                        loss.backward()
                        loss_val = float(loss.detach().cpu().item())
                        exec_mode = "single_pass"
                        del cuda_batch, loss

                    torch.cuda.synchronize()
                    elapsed = round(time.perf_counter() - t_probe, 2)
                    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                    gnorm_fp32, gnorm_foreach, n_grads, n_nonzero = _compute_grad_norms(named_params)
                    grad_file = out_dir / f"{args.tag}__{key}__step1_grads.pt"
                    saved_n = _save_nonzero_grads(named_params, grad_file)
                    summary["probes"][key] = {
                        "shape": shape_str,
                        "attn_impl": impl,
                        "batch_digest": b_digest,
                        "valid_tokens": total_valid,
                        "exec_mode": exec_mode,
                        "loss": loss_val,
                        "grad_norm_fp32": gnorm_fp32,
                        "grad_norm_foreach": gnorm_foreach,
                        "n_grads": n_grads,
                        "n_nonzero_grads": n_nonzero,
                        "saved_nonzero_grads": saved_n,
                        "grad_file": str(grad_file),
                        "peak_allocated_gib": peak_gib,
                        "seconds": elapsed,
                        "oom": False,
                    }
                    print(
                        f"[{args.tag}] PROBE {key}: loss={loss_val:.6f} gnorm_fp32={gnorm_fp32:.6f} "
                        f"gnorm_foreach={gnorm_foreach:.6f} nonzero={n_nonzero}/{n_grads} "
                        f"peak={peak_gib:.1f}GiB ({elapsed:.1f}s) mode={exec_mode}",
                        flush=True,
                    )
                except torch.OutOfMemoryError as exc:
                    summary["probes"][key] = {
                        "shape": shape_str,
                        "attn_impl": impl,
                        "batch_digest": b_digest,
                        "oom": True,
                        "error": str(exc)[:300],
                    }
                    print(f"[{args.tag}] PROBE {key}: OOM ({exc})", flush=True)
                finally:
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()

        # Phase 2: Real 5-step multi-step trainer.train() parity on 4096x1.
        if args.run_multistep:
            _set_attn_impl(model, str(orig_attn_impl or "flash_attention_4"))
            model.zero_grad(set_to_none=True)
            # Reset trainer metrics accumulated during Phase 1 probes.
            if hasattr(trainer, "_loss_metrics") and isinstance(trainer._loss_metrics, dict):
                wm_cls = type(trainer._loss_metrics["train"])
                trainer._loss_metrics = {"train": wm_cls(), "eval": wm_cls()}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)

            step_records: list[dict] = []
            step_counter = [0]
            orig_training_step = DistributedTrainerMixin.training_step

            def hooked_training_step(self, m, inputs, num_items_in_batch=None):
                step_counter[0] += 1
                s_idx = step_counter[0]
                b_dig = ref_batch_digest(inputs)
                loss_t = orig_training_step(self, m, inputs, num_items_in_batch)
                gn_fp32, gn_fe, ng, nnz = _compute_grad_norms(named_params)
                # Count nonzero lora_A and lora_B separately
                nnz_a = sum(1 for n, p in named_params if "lora_A" in n and p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
                nnz_b = sum(1 for n, p in named_params if "lora_B" in n and p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
                agc = getattr(self, "_adaptive_gc_callback", None)
                ckpt_layers = getattr(agc, "checkpointed_layers", None) if agc is not None else None
                rec = {
                    "step": s_idx,
                    "batch_digest": b_dig,
                    "training_step_loss": float(loss_t.detach().cpu().item()),
                    "pre_clip_grad_norm_fp32": gn_fp32,
                    "pre_clip_grad_norm_foreach": gn_fe,
                    "clipped_at_1_0": gn_fe > 1.0,
                    "n_grads": ng,
                    "n_nonzero_grads": nnz,
                    "n_nonzero_lora_A": nnz_a,
                    "n_nonzero_lora_B": nnz_b,
                    "adaptive_gc_checkpointed_layers_during_step": ckpt_layers,
                }
                if s_idx == 1:
                    gpath = out_dir / f"{args.tag}__multistep_step1_grads.pt"
                    _save_nonzero_grads(named_params, gpath)
                    rec["grad_file"] = str(gpath)
                elif s_idx == 2:
                    gpath = out_dir / f"{args.tag}__multistep_step2_grads.pt"
                    _save_nonzero_grads(named_params, gpath)
                    rec["grad_file"] = str(gpath)
                step_records.append(rec)
                print(
                    f"[{args.tag}] STEP {s_idx}: loss={rec['training_step_loss']:.6f} "
                    f"gnorm={gn_fe:.6f} nnz={nnz} (A={nnz_a}, B={nnz_b}) ckpt_layers={ckpt_layers}",
                    flush=True,
                )
                return loss_t

            DistributedTrainerMixin.training_step = hooked_training_step
            try:
                orig_run_trainer(trainer, context, method_name=method_name, extra_start_log=extra_start_log)
            finally:
                DistributedTrainerMixin.training_step = orig_training_step

            w5_path = out_dir / f"{args.tag}__multistep_step5_weights.pt"
            _save_lora_weights(named_params, w5_path)
            agc = getattr(trainer, "_adaptive_gc_callback", None)
            logged_steps = [
                {
                    "step": int(h["step"]),
                    "loss": float(h["loss"]),
                    "grad_norm": float(h["grad_norm"]) if h.get("grad_norm") is not None else None,
                    "mean_token_accuracy": float(h["mean_token_accuracy"]) if h.get("mean_token_accuracy") is not None else None,
                    "entropy": float(h["entropy"]) if h.get("entropy") is not None else None,
                }
                for h in trainer.state.log_history
                if "loss" in h and "step" in h
            ]
            summary["multistep"] = {
                "shape": "4096x1",
                "max_steps": 5,
                "adaptive_gc_final_checkpointed_layers": getattr(agc, "checkpointed_layers", None) if agc is not None else None,
                "steps": step_records,
                "logged_history": logged_steps,
                "step5_weights_file": str(w5_path),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            }

        (out_dir / f"{args.tag}__summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    script_runner.run_trainer = intercepted_run_trainer

    sft_argv = [str(REPO_ROOT / "scripts/training/sft.py"), args.config]
    if args.fp32:
        sft_argv.extend(["--bf16=false", "--fp16=false", "--attn_implementation=sdpa"])
    sys.argv = sft_argv
    runpy.run_path(sft_argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
'''


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    _log(f"+ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
        if len(tail) > 120:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n--- tail ---\n{''.join(tail[-60:])}")


def _stage_checkouts(bundle_bytes: bytes) -> tuple[Path, Path]:
    base_dir = Path("/tmp/halo-base")
    head_dir = Path("/tmp/halo-head")
    for d in (base_dir, head_dir):
        if d.exists():
            shutil.rmtree(d)
    assert (VOL_HALO_MIRROR / ".git").exists(), f"Missing git mirror at {VOL_HALO_MIRROR}"
    shutil.copytree(VOL_HALO_MIRROR, base_dir, symlinks=True)
    _run(["git", "checkout", "--force", BASE_COMMIT], cwd=base_dir)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base_dir, text=True).strip()
    assert base_sha == BASE_COMMIT, f"Expected base {BASE_COMMIT}, got {base_sha}"

    shutil.copytree(base_dir, head_dir, symlinks=True)
    bundle_path = Path("/tmp/opt_meta.bundle")
    bundle_path.write_bytes(bundle_bytes)
    heads_out = subprocess.check_output(["git", "bundle", "list-heads", str(bundle_path)], text=True).strip()
    bundle_ref = heads_out.splitlines()[0].split()[1]
    _run(["git", "fetch", str(bundle_path), bundle_ref], cwd=head_dir)
    _run(["git", "checkout", "--force", HEAD_COMMIT], cwd=head_dir)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=head_dir, text=True).strip()
    assert head_sha == HEAD_COMMIT, f"Expected head {HEAD_COMMIT}, got {head_sha}"
    return base_dir, head_dir


def _compare_tensor_dicts(ref: dict[str, Any], cand: dict[str, Any], *, filter_substr: str = "") -> dict[str, Any]:
    import torch  # noqa: PLC0415  (Modal remote GPU image only)

    keys = sorted(k for k in (set(ref.keys()) | set(cand.keys())) if (not filter_substr or filter_substr in k))
    if not keys:
        return {"count": 0}
    cosines: list[tuple[float, str]] = []
    dot_total = 0.0
    ref_sq_total = 0.0
    cand_sq_total = 0.0
    diff_sq_total = 0.0
    max_abs_diff = 0.0
    for k in keys:
        r = ref[k].float().reshape(-1) if k in ref else torch.zeros_like(cand[k].float().reshape(-1))
        c = cand[k].float().reshape(-1) if k in cand else torch.zeros_like(ref[k].float().reshape(-1))
        diff = c - r
        mad = float(diff.abs().max().item())
        if mad > max_abs_diff:
            max_abs_diff = mad
        rn2 = float(torch.dot(r, r).item())
        cn2 = float(torch.dot(c, c).item())
        dn2 = float(torch.dot(diff, diff).item())
        dt = float(torch.dot(r, c).item())
        dot_total += dt
        ref_sq_total += rn2
        cand_sq_total += cn2
        diff_sq_total += dn2
        denom = math.sqrt(rn2 * cn2)
        cos = dt / denom if denom > 0.0 else (1.0 if (rn2 == 0.0 and cn2 == 0.0) else 0.0)
        cosines.append((cos, k))

    cos_vals = sorted(c for c, _ in cosines)
    n = len(cos_vals)
    p5_idx = max(0, int(math.floor(0.05 * (n - 1))))
    med_idx = n // 2
    worst_cos, worst_name = min(cosines, key=lambda x: x[0])
    global_denom = math.sqrt(ref_sq_total * cand_sq_total)
    global_cos = dot_total / global_denom if global_denom > 0.0 else 0.0
    rel_l2 = math.sqrt(diff_sq_total) / math.sqrt(ref_sq_total) if ref_sq_total > 0.0 else 0.0
    return {
        "count": n,
        "global_cosine": round(global_cos, 6),
        "global_rel_l2_diff": round(rel_l2, 6),
        "max_abs_diff": round(max_abs_diff, 8),
        "ref_l2_norm": round(math.sqrt(ref_sq_total), 6),
        "cand_l2_norm": round(math.sqrt(cand_sq_total), 6),
        "per_tensor_cosine": {
            "min": round(worst_cos, 6),
            "p5": round(cos_vals[p5_idx], 6),
            "median": round(cos_vals[med_idx], 6),
            "mean": round(sum(cos_vals) / n, 6),
        },
        "worst_tensor": worst_name,
    }


@app.function(
    image=IMAGE,
    gpu=None,
    cpu=4.0,
    memory=32768,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=20 * 60,
)
def prepare_ref_data_cpu(seqs: list[int]) -> dict[str, Any]:
    t0 = time.monotonic()
    base_dir = Path("/tmp/halo-base-data")
    if base_dir.exists():
        shutil.rmtree(base_dir)
    shutil.copytree(VOL_HALO_MIRROR, base_dir, symlinks=True)
    _run(["git", "checkout", "--force", BASE_COMMIT], cwd=base_dir)

    local_ref_root = Path("/tmp/ref_root")
    if local_ref_root.exists():
        shutil.rmtree(local_ref_root)
    vol_row_dir = VOL_REF_DATA / ROW_ID
    local_row_dir = local_ref_root / "data" / ROW_ID
    if vol_row_dir.exists():
        shutil.copytree(vol_row_dir, local_row_dir, dirs_exist_ok=True)
    else:
        local_row_dir.mkdir(parents=True, exist_ok=True)

    missing = [s for s in seqs if not (local_row_dir / f"s{s}" / "halo").exists()]
    built: list[int] = []
    if missing:
        env = os.environ.copy()
        env["HF_HOME"] = str(VOL_HF_CACHE)
        env["HF_HUB_CACHE"] = str(VOL_HF_CACHE / "hub")
        env["HF_DATASETS_CACHE"] = str(VOL_HF_CACHE / "datasets")
        env["PYTHONPATH"] = str(base_dir)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            "python",
            "scripts/benchmarks/reference/data.py",
            ROW_ID,
            f"--root={local_ref_root}",
            *(f"--seq={s}" for s in missing),
        ]
        _run(cmd, cwd=base_dir, env=env)
        built = list(missing)
        vol_row_dir.mkdir(parents=True, exist_ok=True)
        for s in missing:
            shutil.copytree(local_row_dir / f"s{s}", vol_row_dir / f"s{s}", dirs_exist_ok=True)
        cache_volume.commit()

    wall = round(time.monotonic() - t0, 1)
    est_usd = round(wall * (4.0 * CPU_USD_PER_SEC + 32.0 * MEM_USD_PER_SEC), 4)
    return {
        "seqs_requested": seqs,
        "seqs_built": built,
        "present": sorted(p.name for p in vol_row_dir.iterdir() if p.is_dir()),
        "wall_seconds": wall,
        "estimated_usd": est_usd,
    }


@app.function(
    image=IMAGE,
    gpu="B200",
    cpu=(8.0, 16.0),
    memory=196608,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=30 * 60,
)
def run_parity_b200(bundle_bytes: bytes) -> dict[str, Any]:
    import torch  # noqa: PLC0415  (Modal remote GPU image only)

    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpu_parts = [p.strip() for p in gpu_info.splitlines()[0].split(",")]
    gpu_name, gpu_uuid, gpu_mem, driver_ver = (gpu_parts + ["unknown"] * 4)[:4]

    base_dir, head_dir = _stage_checkouts(bundle_bytes)
    worker_path = Path("/tmp/parity_worker.py")
    worker_path.write_text(_PARITY_WORKER_SRC, encoding="utf-8")

    # Render canonical 4096x1 5-step config from base_commit's unmodified template.
    ref_data_root = VOL_REF_DATA / ROW_ID
    tmpl = (base_dir / "scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml").read_text(
        encoding="utf-8"
    )
    rendered_cfg = (
        tmpl.replace("${REF_SEQ}", "4096")
        .replace("${REF_BATCH}", "1")
        .replace("${REF_STEPS}", "5")
        .replace("${REF_DATA}", str(ref_data_root / "s4096" / "halo"))
        .replace("${REF_OUTPUT_DIR}", "/tmp/parity_sft_out")
    )
    cfg_path = Path("/tmp/parity_4096x1_5step.yaml")
    cfg_path.write_text(rendered_cfg, encoding="utf-8")

    out_dir = Path("/tmp/parity_out")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    init_lora_path = out_dir / "init_lora.pt"

    base_env_common = os.environ.copy()
    base_env_common.update(
        {
            "HF_HOME": str(VOL_HF_CACHE),
            "HF_HUB_CACHE": str(VOL_HF_CACHE / "hub"),
            "HF_DATASETS_CACHE": str(VOL_HF_CACHE / "datasets"),
            "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    # 1. Base BF16 (4a6c0a60): probes on FA4, FA2, SDPA across 1024x1, 4096x1, 8192x1, 2048x16 + 5-step 4096x1
    env1 = dict(base_env_common)
    env1["PYTHONPATH"] = str(base_dir)
    env1["HALO_FLEX_SLIDING"] = "0"
    _run(
        [
            "python",
            str(worker_path),
            "--tag=base_bf16",
            f"--config={cfg_path}",
            f"--ref-data-root={ref_data_root}",
            f"--out-dir={out_dir}",
            "--probe-shapes=1024x1,4096x1,8192x1,2048x16",
            "--attn-impls=flash_attention_4,flash_attention_2,sdpa",
            "--run-multistep",
            f"--save-init-lora={init_lora_path}",
        ],
        cwd=base_dir,
        env=env1,
    )

    # 2. Locked Head BF16 (ba40636d, HALO_ADAPTIVE_SINGLE_GPU_GC=1): probes on FA4 + 5-step 4096x1
    env2 = dict(base_env_common)
    env2["PYTHONPATH"] = str(head_dir)
    env2["HALO_ADAPTIVE_SINGLE_GPU_GC"] = "1"
    _run(
        [
            "python",
            str(worker_path),
            "--tag=head_bf16",
            f"--config={cfg_path}",
            f"--ref-data-root={ref_data_root}",
            f"--out-dir={out_dir}",
            "--probe-shapes=1024x1,4096x1,8192x1,2048x16",
            "--attn-impls=flash_attention_4",
            "--run-multistep",
            f"--verify-init-lora={init_lora_path}",
        ],
        cwd=head_dir,
        env=env2,
    )

    # 3. Unmodified Base PURE IEEE FP32 (4a6c0a60, sdpa, HALO_FP32_MATMUL_PRECISION=highest): ground truth!
    env3 = dict(base_env_common)
    env3["PYTHONPATH"] = str(base_dir)
    env3["HALO_FLEX_SLIDING"] = "0"
    env3["HALO_FP32_MATMUL_PRECISION"] = "highest"
    _run(
        [
            "python",
            str(worker_path),
            "--tag=base_fp32",
            f"--config={cfg_path}",
            f"--ref-data-root={ref_data_root}",
            f"--out-dir={out_dir}",
            "--probe-shapes=1024x1,4096x1,8192x1,2048x16",
            "--attn-impls=sdpa",
            "--fp32",
            f"--load-init-lora={init_lora_path}",
        ],
        cwd=base_dir,
        env=env3,
    )

    # Aggregate comparisons on CPU
    s_base = json.loads((out_dir / "base_bf16__summary.json").read_text(encoding="utf-8"))
    s_head = json.loads((out_dir / "head_bf16__summary.json").read_text(encoding="utf-8"))
    s_fp32 = json.loads((out_dir / "base_fp32__summary.json").read_text(encoding="utf-8"))

    fp32_ground_truth: dict[str, Any] = {}
    for shape in ("1024x1", "4096x1", "8192x1", "2048x16"):
        fp32_key = f"{shape}__sdpa"
        fp32_rec = s_fp32["probes"].get(fp32_key, {})
        base_fa4_rec = s_base["probes"].get(f"{shape}__flash_attention_4", {})
        base_fa2_rec = s_base["probes"].get(f"{shape}__flash_attention_2", {})
        base_sdpa_rec = s_base["probes"].get(f"{shape}__sdpa", {})
        head_fa4_rec = s_head["probes"].get(f"{shape}__flash_attention_4", {})

        shape_entry: dict[str, Any] = {
            "batch_digests_match": len(
                {
                    r.get("batch_digest")
                    for r in (fp32_rec, base_fa4_rec, base_fa2_rec, base_sdpa_rec, head_fa4_rec)
                    if r.get("batch_digest")
                }
            )
            == 1,
            "batch_digest": base_fa4_rec.get("batch_digest"),
            "valid_tokens": base_fa4_rec.get("valid_tokens"),
            "runs": {},
            "vs_fp32": {},
            "head_vs_base_fa4": None,
        }
        for label, rec in (
            ("base_fp32_sdpa", fp32_rec),
            ("base_bf16_fa4", base_fa4_rec),
            ("base_bf16_fa2", base_fa2_rec),
            ("base_bf16_sdpa", base_sdpa_rec),
            ("head_ba40636d_bf16_fa4", head_fa4_rec),
        ):
            if not rec or rec.get("oom"):
                shape_entry["runs"][label] = {"oom": True, "error": rec.get("error")}
            else:
                shape_entry["runs"][label] = {
                    "loss": round(rec["loss"], 6),
                    "grad_norm_fp32": round(rec["grad_norm_fp32"], 6),
                    "grad_norm_foreach": round(rec["grad_norm_foreach"], 6),
                    "n_nonzero_grads": rec["n_nonzero_grads"],
                    "peak_allocated_gib": rec["peak_allocated_gib"],
                    "exec_mode": rec["exec_mode"],
                }

        if not fp32_rec.get("oom") and fp32_rec.get("grad_file"):
            g_fp32 = torch.load(fp32_rec["grad_file"], map_location="cpu", weights_only=True)
            for label, rec in (
                ("base_bf16_fa4", base_fa4_rec),
                ("base_bf16_fa2", base_fa2_rec),
                ("base_bf16_sdpa", base_sdpa_rec),
                ("head_ba40636d_bf16_fa4", head_fa4_rec),
            ):
                if rec and not rec.get("oom") and rec.get("grad_file"):
                    g_c = torch.load(rec["grad_file"], map_location="cpu", weights_only=True)
                    cmp = _compare_tensor_dicts(g_fp32, g_c)
                    cmp["loss_abs_diff_vs_fp32"] = round(abs(rec["loss"] - fp32_rec["loss"]), 6)
                    cmp["grad_norm_ratio_vs_fp32"] = round(rec["grad_norm_fp32"] / fp32_rec["grad_norm_fp32"], 4)
                    cmp["grad_norm_abs_err_vs_fp32"] = round(abs(rec["grad_norm_fp32"] - fp32_rec["grad_norm_fp32"]), 6)
                    shape_entry["vs_fp32"][label] = cmp
                    del g_c
            del g_fp32

        if (
            base_fa4_rec
            and not base_fa4_rec.get("oom")
            and head_fa4_rec
            and not head_fa4_rec.get("oom")
        ):
            g_b = torch.load(base_fa4_rec["grad_file"], map_location="cpu", weights_only=True)
            g_h = torch.load(head_fa4_rec["grad_file"], map_location="cpu", weights_only=True)
            cmp_bh = _compare_tensor_dicts(g_b, g_h)
            cmp_bh["loss_abs_diff"] = round(abs(head_fa4_rec["loss"] - base_fa4_rec["loss"]), 6)
            cmp_bh["grad_norm_ratio"] = round(head_fa4_rec["grad_norm_fp32"] / base_fa4_rec["grad_norm_fp32"], 4)
            shape_entry["head_vs_base_fa4"] = cmp_bh
            del g_b, g_h

        fp32_ground_truth[shape] = shape_entry

    # 5-step multi-step adapter-update parity comparison
    ms_base = s_base["multistep"]
    ms_head = s_head["multistep"]
    init_w = torch.load(init_lora_path, map_location="cpu", weights_only=True)
    w5_base = torch.load(ms_base["step5_weights_file"], map_location="cpu", weights_only=True)
    w5_head = torch.load(ms_head["step5_weights_file"], map_location="cpu", weights_only=True)

    delta_base = {k: w5_base[k] - init_w[k] for k in init_w}
    delta_head = {k: w5_head[k] - init_w[k] for k in init_w}

    g1_base = torch.load(ms_base["steps"][0]["grad_file"], map_location="cpu", weights_only=True)
    g1_head = torch.load(ms_head["steps"][0]["grad_file"], map_location="cpu", weights_only=True)
    g2_base = torch.load(ms_base["steps"][1]["grad_file"], map_location="cpu", weights_only=True)
    g2_head = torch.load(ms_head["steps"][1]["grad_file"], map_location="cpu", weights_only=True)

    lb_by_step = {h["step"]: h for h in ms_base["logged_history"]}
    lh_by_step = {h["step"]: h for h in ms_head["logged_history"]}
    per_step_table = []
    for sb, sh in zip(ms_base["steps"], ms_head["steps"], strict=True):
        s_idx = sb["step"]
        lb = lb_by_step.get(s_idx, {})
        lh = lh_by_step.get(s_idx, {})
        base_loss = lb.get("loss", sb["training_step_loss"])
        head_loss = lh.get("loss", sh["training_step_loss"])
        base_gn = lb.get("grad_norm", sb["pre_clip_grad_norm_foreach"])
        head_gn = lh.get("grad_norm", sh["pre_clip_grad_norm_foreach"])
        per_step_table.append(
            {
                "step": s_idx,
                "batch_digest_match": sb["batch_digest"] == sh["batch_digest"],
                "batch_digest": sb["batch_digest"],
                "base_loss": round(base_loss, 6),
                "head_loss": round(head_loss, 6),
                "loss_abs_diff": round(abs(head_loss - base_loss), 6),
                "base_grad_norm": round(base_gn, 6) if base_gn is not None else None,
                "head_grad_norm": round(head_gn, 6) if head_gn is not None else None,
                "base_clipped": sb["clipped_at_1_0"],
                "head_clipped": sh["clipped_at_1_0"],
                "base_nonzero_grads": {"total": sb["n_nonzero_grads"], "lora_A": sb["n_nonzero_lora_A"], "lora_B": sb["n_nonzero_lora_B"]},
                "head_nonzero_grads": {"total": sh["n_nonzero_grads"], "lora_A": sh["n_nonzero_lora_A"], "lora_B": sh["n_nonzero_lora_B"]},
                "head_adaptive_gc_checkpointed_layers": sh["adaptive_gc_checkpointed_layers_during_step"],
            }
        )

    multistep_report = {
        "shape": "4096x1",
        "max_steps": 5,
        "head_extra_env": "HALO_ADAPTIVE_SINGLE_GPU_GC=1",
        "head_adaptive_gc_final_checkpointed_layers": ms_head["adaptive_gc_final_checkpointed_layers"],
        "init_lora_exact_match": s_head["init_lora_check"],
        "all_5_batch_digests_match": all(r["batch_digest_match"] for r in per_step_table),
        "max_step_loss_abs_diff": max(r["loss_abs_diff"] for r in per_step_table),
        "per_step": per_step_table,
        "step1_grad_parity_lora_B": _compare_tensor_dicts(g1_base, g1_head),
        "step2_nonzero_lora_B_grad_parity": {
            "all_728": _compare_tensor_dicts(g2_base, g2_head),
            "lora_A_364": _compare_tensor_dicts(g2_base, g2_head, filter_substr="lora_A"),
            "lora_B_364": _compare_tensor_dicts(g2_base, g2_head, filter_substr="lora_B"),
        },
        "step5_final_weights_parity": {
            "all_728": _compare_tensor_dicts(w5_base, w5_head),
            "lora_A_364": _compare_tensor_dicts(w5_base, w5_head, filter_substr="lora_A"),
            "lora_B_364": _compare_tensor_dicts(w5_base, w5_head, filter_substr="lora_B"),
        },
        "step5_weight_update_delta_parity": {
            "note": "Compares actual 5-step AdamW parameter updates delta_W = W_5 - W_0 across all 728 LoRA tensors.",
            "all_728": _compare_tensor_dicts(delta_base, delta_head),
            "lora_A_364": _compare_tensor_dicts(delta_base, delta_head, filter_substr="lora_A"),
            "lora_B_364": _compare_tensor_dicts(delta_base, delta_head, filter_substr="lora_B"),
        },
    }

    wall_s = round(time.monotonic() - t0, 1)
    est_gpu_usd = round(wall_s * B200_USD_PER_SEC, 4)
    est_total_usd = round(wall_s * (B200_USD_PER_SEC + 8.0 * CPU_USD_PER_SEC + 192.0 * MEM_USD_PER_SEC), 4)

    result = {
        "schema_version": 1,
        "experiment": "fp32_ground_truth_and_5step_adapter_parity",
        "model": MODEL_ID,
        "model_revision": MODEL_REV,
        "row": ROW_ID,
        "base_commit": BASE_COMMIT,
        "locked_head_commit": HEAD_COMMIT,
        "verified_base_git_head": s_base["git_head"],
        "verified_head_git_head": s_head["git_head"],
        "verified_fp32_git_head": s_fp32["git_head"],
        "fp32_config": {
            "dtype": "float32",
            "attn_implementation": "sdpa",
            "HALO_FLEX_SLIDING": "0",
            "HALO_FP32_MATMUL_PRECISION": s_fp32["fp32_matmul_precision"],
            "cudnn_allow_tf32": s_fp32["cudnn_allow_tf32"],
            "base_param_dtypes": s_fp32["base_param_dtypes"],
            "trainable_param_dtypes": s_fp32["param_dtypes"],
        },
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_uuid": gpu_uuid,
            "gpu_memory": gpu_mem,
            "driver_version": driver_ver,
            "hostname": socket.gethostname(),
            "image": BLACKWELL_IMAGE_TAG,
        },
        "timing_and_cost": {
            "started_at_utc": started_at,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "container_wall_seconds": wall_s,
            "estimated_gpu_usd": est_gpu_usd,
            "estimated_container_usd": est_total_usd,
        },
        "fp32_ground_truth_step1": fp32_ground_truth,
        "multistep_5step_parity_4096x1": multistep_report,
    }

    vol_out = VOL_RUNS / "audit_parity_ba40636d"
    vol_out.mkdir(parents=True, exist_ok=True)
    (vol_out / "fp32_and_multistep_parity_ba40636d.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    cache_volume.commit()
    return result


def _load_or_build_bundle(bundle: str) -> bytes:
    """Read an existing git bundle or create one from the current checkout for HEAD_COMMIT."""
    if bundle:
        return Path(bundle).read_bytes()
    with tempfile.NamedTemporaryFile(suffix=".bundle", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        subprocess.run(
            ["git", "bundle", "create", str(tmp_path), f"^{BASE_COMMIT}", "HEAD"],
            check=True,
        )
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


@app.local_entrypoint()
def main(
    bundle: str = "",
    out: str = "competition/artifacts/opt-meta/fp32_and_multistep_parity_ba40636d.json",
) -> None:
    _log("=== Step 1: Preparing reference sequence datasets on CPU container ===")
    prep = prepare_ref_data_cpu.remote([1024, 2048, 4096, 8192, 16384])
    _log(json.dumps(prep, indent=2))

    _log("=== Step 2: Running FP32 ground-truth + 5-step adapter parity on B200 ===")
    bundle_bytes = _load_or_build_bundle(bundle)
    result = run_parity_b200.remote(bundle_bytes)
    result["cpu_data_prep"] = prep

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _log(f"=== Saved receipt to {out_path} ===")
    _log(json.dumps(result["timing_and_cost"], indent=2))
