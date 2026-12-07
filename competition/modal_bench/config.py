"""Shared constants for the standalone opt-meta Modal runner, ledger, and FastAPI dashboard."""

from __future__ import annotations

APP_NAME = "halo-opt-meta-bench"
DASHBOARD_APP_NAME = "halo-opt-meta-dashboard"
VOLUME_NAME = "halo-opt-meta-cache"
RERUN_SECRET_NAME = "halo-rerun-auth"
HF_SECRET_NAME = "huggingface-secret"

DEFAULT_REPO_URL = "https://github.com/Pranav-Karra-3301/halo.git"
UPSTREAM_HALO_URL = "https://github.com/whitecircle/halo.git"
DEFAULT_BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
DEFAULT_REF = "opt-meta"
DEFAULT_ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
DEFAULT_EXTRA_ENV = "HALO_ADAPTIVE_SINGLE_GPU_GC=1"
DEFAULT_RERUN_POINT = "4096x1"

BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HOPPER_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

# The 11 unique shapes of muse-glimmer-30b-sft-lora-1gpu (32768x1 and 32768xmax share one point).
UNIQUE_ROW_POINTS: tuple[str, ...] = (
    "1024x1",
    "1024xmax",
    "2048x1",
    "2048xmax",
    "4096x1",
    "4096xmax",
    "8192x1",
    "8192xmax",
    "16384x1",
    "16384xmax",
    "32768x1",
)

# Published Modal on-demand per-second rates (https://modal.com/pricing, verified 2026-12-07).
MODAL_PRICING_SOURCE = "https://modal.com/pricing"
MODAL_PRICING_DATE = "2026-12-07"
GPU_USD_PER_SEC: dict[str, float] = {
    "B200": 0.002081,  # $7.4916 / hr
    "H200": 0.001386,  # $4.9896 / hr
    "H100": 0.001192,  # $4.2912 / hr
    "NONE": 0.0,
}
CPU_CORE_USD_PER_SEC = 0.0000131  # $0.04716 / core-hr
MEMORY_GIB_USD_PER_SEC = 0.00000222  # $0.007992 / GiB-hr
