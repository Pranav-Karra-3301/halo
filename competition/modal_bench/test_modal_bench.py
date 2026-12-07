"""Local unit tests for ``competition.modal_bench`` (no Modal credentials or GPU required)."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from competition.modal_bench import app as modal_app_mod
from competition.modal_bench import config, ledger

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "competition" / "artifacts" / "opt-meta"
DEMO_HTML = REPO_ROOT / "competition" / "demo" / "index.html"


def _assert_no_build_step_after_deferred_mount(image_obj) -> None:
    """Walk a Modal Image's dependency chain and assert no build step wraps a deferred local ``_Mount`` layer.

    Modal 1.x raises ``InvalidError`` at load time if ``.env()`` or any other build step runs after
    ``add_local_dir(..., copy=False)`` / ``add_local_file(..., copy=False)``.
    """
    orig = next(
        (v for k, v in getattr(image_obj, "__dict__", {}).items() if k.startswith("_sync_original_")),
        image_obj,
    )
    visited: set[int] = set()

    def _walk(node, *, inside_build_step: bool) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        deps = tuple(node._deps()) if callable(getattr(node, "_deps", None)) else ()
        is_deferred_mount = any(type(d).__name__ == "_Mount" for d in deps) or bool(
            getattr(node, "_mount_layers", None)
        )
        if is_deferred_mount and inside_build_step:
            raise AssertionError(
                f"Modal Image {node!r} has a build step wrapping a deferred local mount "
                "(put .env() before .add_local_*())."
            )
        next_inside_build = inside_build_step or not is_deferred_mount
        for dep in deps:
            if hasattr(dep, "_mount_layers"):
                _walk(dep, inside_build_step=next_inside_build)

    _walk(orig, inside_build_step=False)


def test_config_points_and_pricing_constants() -> None:
    assert len(config.UNIQUE_ROW_POINTS) == 11
    assert len(config.ALLOWED_MEASURE_POINTS) == 11
    assert all("xmax" not in pt for pt in config.ALLOWED_MEASURE_POINTS)
    assert config.DEFAULT_RERUN_POINT in config.ALLOWED_MEASURE_POINTS
    assert len(config.DEFAULT_MEASURED_SHA) == 40
    assert abs(config.GPU_USD_PER_SEC["B200"] * 3600.0 - 7.4916) < 1e-6


def test_ledger_rebuilds_deterministically_and_matches_demo(tmp_path: Path) -> None:
    rebuilt = ledger.rebuild_committed_ledger(ARTIFACTS_DIR, write=False)
    committed = json.loads((ARTIFACTS_DIR / "modal_ledger.json").read_text(encoding="utf-8"))
    assert rebuilt == committed
    tot = rebuilt["totals_committed_artifacts"]
    assert tot["runs"] == 7
    assert tot["launches"] == 209
    assert abs(tot["estimated_gpu_usd_kit_wall"] - 53.75) < 0.05
    assert abs(tot["estimated_container_usd_kit_wall"] - 63.79) < 0.05
    live = rebuilt["live_modal_bench_verifications"]
    assert len(live["distinct_b200_gpu_uuids"]) == 2
    assert live["cold_measure_4096x1"]["cold_minutes_ceil"] == 7
    assert live["judge_rerun_4096x1"]["digests_match"] is True
    assert live["judge_rerun_4096x1"]["all_finite_loss"] is True

    embedded = ledger.extract_demo_embedded_data(DEMO_HTML)
    assert embedded["ledger"] == committed

    # Collision-free per-call record writer round-trip.
    sample = dataclasses.replace(
        ledger.entry_from_result_json(
            ARTIFACTS_DIR / "result.json",
            run_id="unit_call",
            category="test",
            modal_app=config.APP_NAME,
            function="bench.py::row",
        ),
        gpu_uuid="GPU-TEST-UUID",
        container_wall_seconds=123.4,
    )
    written = ledger.write_call_record(tmp_path, sample)
    assert written.is_file()
    loaded = ledger.load_call_records(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].gpu_uuid == "GPU-TEST-UUID"
    assert loaded[0].container_wall_seconds == 123.4

    # Missing wall_seconds must fail loudly (no silent 0.0 fallback).
    bad_result = tmp_path / "missing_wall.json"
    bad_result.write_text(json.dumps({"points": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="wall_seconds"):
        ledger.entry_from_result_json(
            bad_result,
            run_id="bad",
            category="test",
            modal_app="app",
            function="fn",
        )


def test_fastapi_routes_auth_and_point_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_RERUN_TOKEN", raising=False)
    client = TestClient(modal_app_mod.web_app)

    for route in (
        "/",
        "/api/health",
        "/api/result",
        "/api/replication",
        "/api/parity",
        "/api/ledger",
        "/api/wave3",
        "/api/report",
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} -> {resp.status_code}"

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert all(health["artifacts"].values())

    # Without HALO_RERUN_TOKEN, rerun endpoints return 503.
    assert client.post("/api/rerun", params={"point": "4096x1"}).status_code == 503
    assert client.get("/api/rerun/fc-unknown").status_code == 503

    # With token configured: verify 401 auth rejection, 400 on xmax/unknown point, 404 on unknown call_id.
    monkeypatch.setenv("HALO_RERUN_TOKEN", "unit-test-secret")
    assert client.post("/api/rerun", params={"point": "4096x1"}).status_code == 401
    assert (
        client.post(
            "/api/rerun",
            params={"point": "4096x1"},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )
    for bad_point in ("4096xmax", "99999x1"):
        r_bad = client.post(
            "/api/rerun",
            params={"point": bad_point},
            headers={"Authorization": "Bearer unit-test-secret"},
        )
        assert r_bad.status_code == 400, f"Expected 400 for {bad_point!r}, got {r_bad.status_code}"

    assert client.get("/api/rerun/fc-unknown").status_code == 401
    assert (
        client.get(
            "/api/rerun/fc-unknown",
            headers={"Authorization": "Bearer unit-test-secret"},
        ).status_code
        == 404
    )


def test_modal_sdk_images_and_module_scope_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    modal = pytest.importorskip("modal")
    monkeypatch.setenv("MODAL_TOKEN_ID", "")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "")
    modal_bench_mod = importlib.import_module("competition.modal_bench.bench")

    assert isinstance(modal_app_mod.app, modal.App)
    assert hasattr(modal_app_mod, "dashboard")
    assert isinstance(modal_bench_mod.app, modal.App)

    for fn_name in (
        "prepare_cache_cpu",
        "run_bench_blackwell",
        "run_bench_hopper",
        "prepare",
        "row",
        "sweep",
        "rerun",
        "cold_measure",
        "ablation",
    ):
        assert hasattr(modal_bench_mod, fn_name), f"Missing {fn_name} in bench.py"

    # Verify prepare_cache_cpu calls snapshot_download and never calls resolve_model_dir().
    src = inspect.getsource(modal_bench_mod._execute_bench)
    assert "snapshot_download(" in src
    assert "resolve_model_dir(" not in src

    # Verify every Modal Image places .env() BEFORE deferred .add_local_*() mounts (prevents load-time InvalidError).
    _assert_no_build_step_after_deferred_mount(modal_bench_mod.BLACKWELL_IMAGE)
    _assert_no_build_step_after_deferred_mount(modal_bench_mod.HOPPER_IMAGE)
    _assert_no_build_step_after_deferred_mount(modal_app_mod._DASH_IMAGE)

    # Negative check: prove the validator actually catches `.add_local_dir(...).env(...)`.
    bad_img = (
        modal.Image.debian_slim(python_version="3.12")
        .add_local_dir(Path(__file__).resolve().parent, remote_path="/root/bad")
        .env({"PYTHONPATH": "/root"})
    )
    with pytest.raises(AssertionError, match="deferred local mount"):
        _assert_no_build_step_after_deferred_mount(bad_img)
    assert os.environ.get("MODAL_TOKEN_ID") == ""
