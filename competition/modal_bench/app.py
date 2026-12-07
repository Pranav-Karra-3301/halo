"""Public CPU-only read-only FastAPI ASGI dashboard + auth-gated single-container rerun trigger.

Serves the interactive ``competition/demo/index.html`` dashboard and read-only JSON endpoints
(``/api/result``, ``/api/replication``, ``/api/parity``, ``/api/ledger``, ``/api/report``,
``/api/health``). An authenticated ``POST /api/rerun`` route spawns the deployed
``halo-opt-meta-bench::run_bench_blackwell`` function with ``max_containers=1`` for allowlisted
shapes against the pinned repository URL, and ``GET /api/rerun/{call_id}`` polls completion.

Local preview (no Modal credentials required):
    uvicorn competition.modal_bench.app:web_app --port 8080

Deploy to Modal (requires deploying bench.py first and creating the rerun token secret):
    modal secret create halo-rerun-auth HALO_RERUN_TOKEN=<secret>
    modal deploy competition/modal_bench/bench.py
    modal deploy competition/modal_bench/app.py
"""

from __future__ import annotations

import hmac
import json
import os
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

from competition.modal_bench.config import (
    ALLOWED_MEASURE_POINTS,
    APP_NAME,
    DASHBOARD_APP_NAME,
    DEFAULT_MEASURED_SHA,
    DEFAULT_REPO_URL,
    RERUN_SECRET_NAME,
)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

REPO_COMPETITION_DIR = Path(__file__).resolve().parent.parent
LOCAL_ARTIFACTS_DIR = REPO_COMPETITION_DIR / "artifacts" / "opt-meta"
LOCAL_DEMO_HTML = REPO_COMPETITION_DIR / "demo" / "index.html"
IMAGE_ARTIFACTS_DIR = Path("/root/competition/artifacts/opt-meta")
IMAGE_DEMO_HTML = Path("/root/competition/demo/index.html")
# Fixed-batch shapes accepted by `compare.py measure` (excludes `xmax` labels, which `compare.py measure` rejects).
ALLOWED_POINTS = frozenset(ALLOWED_MEASURE_POINTS)
_MAX_TRACKED_CALLS = 64
_SPAWNED_CALL_IDS: deque[str] = deque(maxlen=_MAX_TRACKED_CALLS)
_ACTIVE_CALL_ID: str | None = None


def _is_call_still_running(call_id: str) -> bool:
    if modal is None:
        return False
    try:
        call = modal.FunctionCall.from_id(call_id)
        call.get(timeout=0)
        return False
    except TimeoutError:
        return True
    except Exception:
        return False


def _resolve_artifact(filename: str) -> Path | None:
    for root in (IMAGE_ARTIFACTS_DIR, LOCAL_ARTIFACTS_DIR):
        candidate = root / filename
        if candidate.is_file():
            return candidate
    return None


def _resolve_demo_html() -> Path | None:
    for candidate in (IMAGE_DEMO_HTML, LOCAL_DEMO_HTML):
        if candidate.is_file():
            return candidate
    return None


def _load_json_artifact(filename: str) -> dict[str, Any]:
    path = _resolve_artifact(filename)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Artifact not found: {filename}")
    return json.loads(path.read_text(encoding="utf-8"))


def create_web_app() -> FastAPI:
    api = FastAPI(
        title="Halo opt-meta Benchmark & Modal Ledger Dashboard",
        version="2.0.0",
        docs_url="/api/docs",
    )

    @api.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        demo_path = _resolve_demo_html()
        if demo_path is None:
            raise HTTPException(status_code=404, detail="Interactive demo HTML not found")
        return HTMLResponse(demo_path.read_text(encoding="utf-8"))

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "track": "opt-meta",
            "row": "muse-glimmer-30b-sft-lora-1gpu",
            "artifacts": {
                name: _resolve_artifact(name) is not None
                for name in (
                    "result.json",
                    "report.txt",
                    "modal_ledger.json",
                    "replication_6pt_result.json",
                    "parity_30b_summary.json",
                    "wave3_preview5_result.json",
                )
            },
        }

    @api.get("/api/result")
    def get_result() -> dict[str, Any]:
        return _load_json_artifact("result.json")

    @api.get("/api/replication")
    def get_replication() -> dict[str, Any]:
        return _load_json_artifact("replication_6pt_result.json")

    @api.get("/api/parity")
    def get_parity() -> dict[str, Any]:
        return _load_json_artifact("parity_30b_summary.json")

    @api.get("/api/ledger")
    def get_ledger() -> dict[str, Any]:
        return _load_json_artifact("modal_ledger.json")

    @api.get("/api/wave3")
    def get_wave3() -> dict[str, Any]:
        return _load_json_artifact("wave3_preview5_result.json")

    @api.get("/api/report", response_class=PlainTextResponse)
    def get_report() -> PlainTextResponse:
        path = _resolve_artifact("report.txt")
        if path is None:
            raise HTTPException(status_code=404, detail="Artifact not found: report.txt")
        return PlainTextResponse(path.read_text(encoding="utf-8"))

    @api.post("/api/rerun")
    def trigger_rerun(
        authorization: str | None = Header(default=None),
        point: str = "4096x1",
    ) -> dict[str, Any]:
        """Auth-gated single-container B200 rerun for allowlisted fixed-batch shapes against the pinned commit SHA."""
        global _ACTIVE_CALL_ID
        expected_token = os.environ.get("HALO_RERUN_TOKEN", "")
        if not expected_token:
            raise HTTPException(status_code=503, detail="Rerun endpoint disabled: HALO_RERUN_TOKEN is not configured")
        provided = (authorization or "").removeprefix("Bearer ").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=401, detail="Unauthorized rerun token")
        if point not in ALLOWED_POINTS:
            raise HTTPException(
                status_code=400,
                detail=f"Point {point!r} is not in allowlisted fixed-batch measure shapes: {sorted(ALLOWED_POINTS)}",
            )
        if modal is None:
            raise HTTPException(status_code=503, detail="Modal SDK is not installed in this environment")
        if _ACTIVE_CALL_ID is not None and _is_call_still_running(_ACTIVE_CALL_ID):
            raise HTTPException(
                status_code=429,
                detail=f"A rerun job ({_ACTIVE_CALL_ID}) is already in progress; poll /api/rerun/{{call_id}} first.",
            )

        fn = modal.Function.from_name(APP_NAME, "run_bench_blackwell").with_options(
            gpu="B200",
            max_containers=1,
            timeout=60 * 60,
        )
        call = fn.spawn(
            mode="rerun",
            repo_url=DEFAULT_REPO_URL,
            ref=DEFAULT_MEASURED_SHA,
            rerun_point=point,
            rerun_pairs=2,
            run_name=f"api_rerun_{point}",
            resume=False,
        )
        _ACTIVE_CALL_ID = call.object_id
        _SPAWNED_CALL_IDS.append(call.object_id)
        return {
            "status": "spawned",
            "call_id": call.object_id,
            "point": point,
            "repo": DEFAULT_REPO_URL,
            "ref": DEFAULT_MEASURED_SHA,
            "max_containers": 1,
        }

    @api.get("/api/rerun/{call_id}")
    def poll_rerun(call_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Poll a previously spawned rerun FunctionCall belonging to this dashboard instance."""
        global _ACTIVE_CALL_ID
        expected_token = os.environ.get("HALO_RERUN_TOKEN", "")
        if not expected_token:
            raise HTTPException(status_code=503, detail="Rerun endpoint disabled: HALO_RERUN_TOKEN is not configured")
        provided = (authorization or "").removeprefix("Bearer ").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=401, detail="Unauthorized rerun token")
        if call_id not in _SPAWNED_CALL_IDS:
            raise HTTPException(status_code=404, detail=f"Unknown or unowned rerun call_id: {call_id}")
        if modal is None:
            raise HTTPException(status_code=503, detail="Modal SDK is not installed in this environment")
        try:
            call = modal.FunctionCall.from_id(call_id)
            result = call.get(timeout=0)
            if call_id == _ACTIVE_CALL_ID:
                _ACTIVE_CALL_ID = None
            return {"status": "completed", "call_id": call_id, "result": result}
        except TimeoutError:
            return {"status": "running", "call_id": call_id}
        except modal.exception.NotFoundError as exc:
            if call_id == _ACTIVE_CALL_ID:
                _ACTIVE_CALL_ID = None
            raise HTTPException(status_code=404, detail=f"Modal call not found: {call_id}") from exc
        except modal.exception.OutputExpiredError as exc:
            if call_id == _ACTIVE_CALL_ID:
                _ACTIVE_CALL_ID = None
            raise HTTPException(status_code=410, detail=f"Modal call output expired: {call_id}") from exc
        except Exception as exc:
            if call_id == _ACTIVE_CALL_ID:
                _ACTIVE_CALL_ID = None
            raise HTTPException(status_code=422, detail=f"Remote rerun failed: {exc}") from exc

    return api


web_app = create_web_app()

# Module-level Modal app and ASGI function (required by Modal SDK global-scope validation).
# IMPORTANT: `.env(...)` MUST precede `.add_local_*` so no build step runs after a deferred local mount.
if modal is not None:
    app = modal.App(DASHBOARD_APP_NAME)
    _PKG_DIR = Path(__file__).resolve().parent
    _DASH_IMAGE = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("fastapi>=0.115,<1.0")
        .env({"PYTHONPATH": "/root"})
        .add_local_dir(
            _PKG_DIR,
            remote_path="/root/competition/modal_bench",
            ignore=["__pycache__", "*.pyc"],
        )
        .add_local_dir(LOCAL_ARTIFACTS_DIR, remote_path=str(IMAGE_ARTIFACTS_DIR))
        .add_local_file(LOCAL_DEMO_HTML, remote_path=str(IMAGE_DEMO_HTML))
    )

    @app.function(
        image=_DASH_IMAGE,
        cpu=1.0,
        memory=512,
        max_containers=1,
        secrets=[modal.Secret.from_name(RERUN_SECRET_NAME, required_keys=["HALO_RERUN_TOKEN"])],
    )
    @modal.asgi_app()
    def dashboard():
        return create_web_app()
else:
    app = None
