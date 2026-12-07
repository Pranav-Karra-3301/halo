"""Public CPU-only read-only FastAPI ASGI dashboard + auth-gated single-container rerun endpoint.

Serves the interactive ``competition/demo/index.html`` visualization and JSON artifact endpoints
(``/api/result``, ``/api/replication``, ``/api/parity``, ``/api/ledger``, ``/api/report``,
``/api/health``). An authenticated ``POST /api/rerun`` route spawns the ``bench.py::rerun`` worker
with ``max_containers=1`` so anonymous visitors can never spend B200 credits.

Local preview (no Modal credentials required):
    uvicorn competition.modal.app:web_app --port 8080

Deploy to Modal (only when explicitly requested by the participant):
    modal deploy competition/modal/app.py
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

REPO_COMPETITION_DIR = Path(__file__).resolve().parent.parent
LOCAL_ARTIFACTS_DIR = REPO_COMPETITION_DIR / "artifacts" / "opt-meta"
LOCAL_DEMO_HTML = REPO_COMPETITION_DIR / "demo" / "index.html"
IMAGE_ARTIFACTS_DIR = Path("/root/competition/artifacts/opt-meta")
IMAGE_DEMO_HTML = Path("/root/competition/demo/index.html")
VOL_ARTIFACTS_DIR = Path("/vol/artifacts/opt-meta")


def _resolve_artifact(filename: str) -> Path | None:
    for root in (VOL_ARTIFACTS_DIR, IMAGE_ARTIFACTS_DIR, LOCAL_ARTIFACTS_DIR):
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
        version="1.0.0",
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
        repo: str = "https://github.com/Pranav-Karra-3301/halo.git",
        ref: str = "opt-meta",
    ) -> dict[str, Any]:
        """Auth-gated single-container B200 judge rerun trigger (capped at max_containers=1)."""
        expected_token = os.environ.get("HALO_RERUN_TOKEN", "")
        if not expected_token:
            raise HTTPException(status_code=503, detail="Rerun endpoint disabled: HALO_RERUN_TOKEN is not configured")
        provided = (authorization or "").removeprefix("Bearer ").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=401, detail="Unauthorized rerun token")

        if modal is None:
            raise HTTPException(status_code=503, detail="Modal client is not installed in this environment")
        fn = modal.Function.from_name("halo-opt-meta-bench", "run_bench").with_options(
            gpu="B200",
            max_containers=1,
            timeout=45 * 60,
        )
        call = fn.spawn(
            mode="rerun",
            repo_url=repo,
            ref=ref,
            rerun_point=point,
            rerun_pairs=2,
            run_name=f"api_rerun_{point}",
            resume=False,
        )
        return {"status": "spawned", "call_id": call.object_id, "point": point, "max_containers": 1}

    return api


web_app = create_web_app()


def _build_modal_app():
    if modal is None:
        return None

    dash_app = modal.App("halo-opt-meta-dashboard")
    vol = modal.Volume.from_name("halo-opt-meta-cache", create_if_missing=True, version=2)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("fastapi>=0.115,<1.0")
        .add_local_dir(LOCAL_ARTIFACTS_DIR, remote_path=str(IMAGE_ARTIFACTS_DIR))
        .add_local_file(LOCAL_DEMO_HTML, remote_path=str(IMAGE_DEMO_HTML))
    )

    @dash_app.function(
        image=image,
        cpu=1.0,
        memory=512,
        max_containers=2,
        volumes={"/vol": vol},
        secrets=[modal.Secret.from_name("halo-rerun-auth")],
    )
    @modal.asgi_app()
    def dashboard():
        return create_web_app()

    return dash_app


app = _build_modal_app()
