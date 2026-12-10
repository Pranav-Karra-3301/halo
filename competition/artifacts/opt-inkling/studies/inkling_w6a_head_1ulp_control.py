"""Reproducible Step-1 1-ULP noise control and fused-vs-eager router check for Inkling-2-Mini.

Evaluates Step-1 loss, gradient norm, routing flip fraction, and 240-parameter LoRA gradient
cosine similarity under 0.2% (~1 BF16 ULP) Gaussian perturbations to Layer 0 self_attn output
(while keeping natural MoE routing active, including the head's fused_sigmoid_topk_router),
plus an eager-router toggle on the head to isolate fused_sigmoid_topk_router.

Usage (inside the Halo Blackwell container, from a repo checkout):
  python competition/artifacts/opt-inkling/studies/inkling_w6a_head_1ulp_control.py \\
      --label head --seq 4096 --batch 7 --seeds 2026,2027,2028 --check-eager-router
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_cfg(seq: int, batch: int, label: str, data_root: str) -> str:
    dpath = os.path.join(data_root, f"s{seq}", "halo")
    cfg_raw = open("scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml").read()
    cfg_txt = (
        cfg_raw.replace("${REF_SEQ}", str(seq))
        .replace("${REF_BATCH}", str(batch))
        .replace("${REF_STEPS}", "1")
        .replace("${REF_DATA}", dpath)
        .replace("${REF_OUTPUT_DIR}", f"/tmp/ulp_ctrl_{label}_{seq}x{batch}")
    )
    cfg_path = f"/tmp/ulp_ctrl_{label}_{seq}x{batch}.yaml"
    open(cfg_path, "w").write(cfg_txt)
    return cfg_path


def run_control(
    label: str,
    seq: int,
    batch: int,
    seeds: list[int],
    noise_rel: float,
    check_eager_router: bool,
    check_flex_attn: bool,
    data_root: str,
) -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cfg_path = _build_cfg(seq, batch, label, data_root)

    from halo.trainers.sft import DistributedSFTTrainer
    import scripts.training.sft as sft_script

    orig_train = DistributedSFTTrainer.train

    def intercept_train(self, *args, **kwargs):
        dl = self.get_train_dataloader()
        batch_inputs = self._prepare_inputs(next(iter(dl)))
        model = self.model
        model.train()
        lm = model.base_model.model.model.language_model

        # Optional instrumentation to verify whether fused_sigmoid_topk_router actually executes.
        fused_router_mod = None
        orig_fused_router = None
        try:
            import halo.distributed.expert_parallel.families.inkling2 as ep_ink

            if hasattr(ep_ink, "fused_sigmoid_topk_router"):
                fused_router_mod = ep_ink
                orig_fused_router = ep_ink.fused_sigmoid_topk_router
        except Exception:
            pass

        def run_one(
            tag: str,
            *,
            seed: int | None = None,
            force_eager_router: bool = False,
            force_flex_attn: bool = False,
        ) -> dict:
            model.zero_grad(set_to_none=True)
            for layer in lm.layers:
                mlp = layer.mlp
                mlp._capture_routing = True
                mlp._captured_routing_chunks = []
                mlp._replay_flip_counts = None
                mlp._forced_cursor = 0
                mlp._forced_consumed_total = 0
                mlp._forced_topk_indices = None

            fused_calls = [0]
            if fused_router_mod is not None and orig_fused_router is not None:
                def _counted_fused(*r_args, **r_kwargs):
                    fused_calls[0] += 1
                    return orig_fused_router(*r_args, **r_kwargs)

                fused_router_mod.fused_sigmoid_topk_router = _counted_fused

            orig_route_method = None
            if force_eager_router and fused_router_mod is not None:
                from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import (
                    EPGroupLimitedMoELayerBase,
                )

                orig_route_method = fused_router_mod.EPInkling2MoELayer._route_hidden_states
                fused_router_mod.EPInkling2MoELayer._route_hidden_states = (
                    EPGroupLimitedMoELayerBase._route_hidden_states
                )

            hooks = []
            if seed is not None and noise_rel > 0.0:
                noise_cache: dict[str, torch.Tensor] = {}

                def l0_perturb(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if "n" not in noise_cache:
                        g = torch.Generator(device=t.device).manual_seed(seed)
                        raw = torch.randn(t.shape, device=t.device, dtype=torch.float32, generator=g)
                        rms = t.detach().float().pow(2).mean().sqrt().item()
                        noise_cache["n"] = (raw * (noise_rel * rms)).to(t.dtype)
                    t2 = t + noise_cache["n"]
                    return (t2, *out[1:]) if isinstance(out, tuple) else t2

                hooks.append(lm.layers[0].self_attn.register_forward_hook(l0_perturb))

            prev_fac_env = os.environ.get("HALO_FACTORIZED_REL_ATTN")
            if force_flex_attn:
                os.environ["HALO_FACTORIZED_REL_ATTN"] = "0"

            try:
                loss = self.compute_loss(model, dict(batch_inputs))
                captured = {}
                for idx, layer in enumerate(lm.layers):
                    captured[idx] = torch.cat(layer.mlp._captured_routing_chunks, dim=0).cpu()
                    layer.mlp._capture_routing = False
                loss.backward()
                grads = {
                    n: p.grad.detach().float().cpu()
                    for n, p in model.named_parameters()
                    if p.requires_grad and p.grad is not None
                }
                gn = sum(float(g.square().sum().item()) for g in grads.values()) ** 0.5
            finally:
                if force_flex_attn:
                    if prev_fac_env is None:
                        os.environ.pop("HALO_FACTORIZED_REL_ATTN", None)
                    else:
                        os.environ["HALO_FACTORIZED_REL_ATTN"] = prev_fac_env
                for h in hooks:
                    h.remove()
                if orig_route_method is not None and fused_router_mod is not None:
                    fused_router_mod.EPInkling2MoELayer._route_hidden_states = orig_route_method
                if fused_router_mod is not None and orig_fused_router is not None:
                    fused_router_mod.fused_sigmoid_topk_router = orig_fused_router
                for layer in lm.layers:
                    layer.mlp._capture_routing = False
                    layer.mlp._captured_routing_chunks = []

            return {
                "tag": tag,
                "loss": float(loss.item()),
                "gn": gn,
                "n_grads": len(grads),
                "grads": grads,
                "captured": captured,
                "fused_calls": fused_calls[0],
            }

        def compare_line(ref: dict, cand: dict) -> str:
            vr = torch.cat([ref["grads"][n].reshape(-1) for n in sorted(ref["grads"])])
            vc = torch.cat([cand["grads"][n].reshape(-1) for n in sorted(ref["grads"])])
            g_cos = F.cosine_similarity(vr.unsqueeze(0), vc.unsqueeze(0)).item()
            p_cos = []
            for n in sorted(ref["grads"]):
                gr, gc = ref["grads"][n], cand["grads"][n]
                if max(gr.norm().item(), gc.norm().item()) < 1e-12:
                    continue
                p_cos.append(F.cosine_similarity(gr.reshape(1, -1), gc.reshape(1, -1)).item())
            p_cos.sort()
            fl = sum(
                int((ref["captured"][i].sort(-1).values != cand["captured"][i].sort(-1).values).any(-1).sum().item())
                for i in ref["captured"]
            )
            tt = sum(int(ref["captured"][i].shape[0]) for i in ref["captured"])
            return (
                f"  {cand['tag']:<32s} | loss={cand['loss']:.6f} ({cand['loss']-ref['loss']:+.6f})"
                f" | gn={cand['gn']:.6f} ({cand['gn']/max(ref['gn'],1e-12):.4f}x)"
                f" | flips={fl}/{tt} ({100.0*fl/max(tt,1):.3f}%)"
                f" | g_cos={g_cos:+.5f} med={p_cos[len(p_cos)//2]:+.5f}"
                f" | fused_router_calls={cand['fused_calls']}"
            )

        print(
            f"\n================ 1-ULP CONTROL [{label} | sha={_git_sha()[:12]} | {seq}x{batch}"
            f" | gpu={torch.cuda.get_device_name(0)} | noise_rel={noise_rel}] ================",
            flush=True,
        )
        r_nat = run_one(f"{label}_natural")
        print(
            f"  {r_nat['tag']:<32s} | loss={r_nat['loss']:.6f} (ref      )"
            f" | gn={r_nat['gn']:.6f} (1.0000x)"
            f" | n_grads={r_nat['n_grads']}"
            f" | fused_router_calls={r_nat['fused_calls']}",
            flush=True,
        )

        if check_eager_router:
            r_eager = run_one(f"{label}_natural_eager_router", force_eager_router=True)
            print(compare_line(r_nat, r_eager), flush=True)

        if check_flex_attn:
            r_flex = run_one(f"{label}_natural_flex_attn", force_flex_attn=True)
            print(compare_line(r_nat, r_flex), flush=True)

        for s in seeds:
            r_pert = run_one(f"{label}_ulp_seed{s}", seed=s)
            print(compare_line(r_nat, r_pert), flush=True)

        raise SystemExit(0)

    DistributedSFTTrainer.train = intercept_train
    sys.argv = ["scripts/training/sft.py", cfg_path]
    try:
        sft_script.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        DistributedSFTTrainer.train = orig_train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seeds", default="2026,2027,2028")
    ap.add_argument("--noise-rel", type=float, default=0.002)
    ap.add_argument("--check-eager-router", action="store_true")
    ap.add_argument("--check-flex-attn", action="store_true")
    ap.add_argument(
        "--data-root",
        default="/mnt/halo/ref-data/4a6c0a604202/data/inkling2-mini-sft-lora-1gpu",
    )
    args = ap.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_control(
        label=args.label,
        seq=args.seq,
        batch=args.batch,
        seeds=seeds,
        noise_rel=args.noise_rel,
        check_eager_router=args.check_eager_router,
        check_flex_attn=args.check_flex_attn,
        data_root=args.data_root,
    )


if __name__ == "__main__":
    main()
