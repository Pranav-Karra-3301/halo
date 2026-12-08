"""Portable Modal runner for Halo reference benchmarks, data prep, variance studies, and sharded tests.

Requires Python 3.11.4+ (for ``tarfile.extractall(..., filter="data")``; Halo's host uses 3.12+)
and ``modal>=1.3`` (for ``single_use_containers=True``).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

# Keep Modal's runtime packages isolated from Halo's pinned Python environment (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402


def _require_modal_min_version(min_ver: tuple[int, int] = (1, 3)) -> None:
    raw = str(getattr(modal, "__version__", "") or "").strip()
    m = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?(?:\.post\d+)?", raw)
    if not m or (int(m.group(1)), int(m.group(2))) < min_ver:
        raise RuntimeError(
            f"competition/modal_bench.py requires final release modal>={min_ver[0]}.{min_ver[1]} "
            f"(for single_use_containers=True), found modal=={raw!r}; upgrade with: pip install -U 'modal>=1.3'"
        )


_require_modal_min_version()

DEFAULT_BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
UPSTREAM_REPO = "https://github.com/whitecircle/halo.git"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Require leading alphanumeric so ".", "..", and hidden dot-names are rejected.
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_URL_CRED_RE = re.compile(r"(https?://)([^/@\s]+@)")
_BEARER_CRED_RE = re.compile(r"(Authorization:\s*Bearer\s+|Bearer\s+)[^\s\"']+", re.IGNORECASE)
_TOKEN_PREFIX_RE = re.compile(r"\b(github_pat|ghp|gho|ghu|ghs|ghr|hf)_[A-Za-z0-9_]{16,}\b")
# Match sensitive file basenames only (never "token", which collides with tokenizer_*.py).
_SECRET_BASENAME_RE = re.compile(
    r"^(\.env(\.|$)|\.envrc$|\.netrc$|\.pypirc$|\.npmrc$|id_rsa(\.|$)|id_ed25519(\.|$)|id_ecdsa(\.|$))|"
    r"\.(pem|key|p12|pfx)$|(^|[._-])(secret|credential)s?([._-]|$)",
    re.IGNORECASE,
)
_FULL_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_POINT_RE = re.compile(r"\A([1-9]\d*)x([1-9]\d*|max)\Z")

# Modal published per-second list rates as of 2026-12-07 (https://modal.com/pricing):
# B200 $0.002081/s ($7.4916/GPU-h), CPU $0.0000131/core-s, RAM $0.00000222/GiB-s.
_HOURLY_USD = {
    "cpu16": 16 * 0.0000131 * 3600 + 64 * 0.00000222 * 3600,
    "b200x1": 0.002081 * 3600 + 16 * 0.0000131 * 3600 + 128 * 0.00000222 * 3600,
    "b200x2": 2 * (0.002081 * 3600 + 16 * 0.0000131 * 3600 + 128 * 0.00000222 * 3600),
}

app = modal.App("halo-opt-inkling-bench")

image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_CACHE_DIR": "/tmp/triton-cache",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
_HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "").strip()
_SECRETS = [modal.Secret.from_name(_HF_SECRET_NAME)] if _HF_SECRET_NAME else []


def _emit(msg: str) -> None:
    sys.stdout.write(msg if msg.endswith("\n") else msg + "\n")
    sys.stdout.flush()


def _redact_text(text: str) -> str:
    text = _URL_CRED_RE.sub(r"\1***@", text)
    text = _BEARER_CRED_RE.sub(r"\1***", text)
    text = _TOKEN_PREFIX_RE.sub(r"\1_***", text)
    return text


def _sanitize_cmd(cmd: list[str]) -> str:
    return " ".join(_redact_text(part) for part in cmd)


def _runner_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


def _is_secret_filename(rel_path: str) -> bool:
    return bool(_SECRET_BASENAME_RE.search(Path(rel_path).name))


def _parse_extra_env(extra_env: str, *, allow_cross_container_resume: bool) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not extra_env:
        return parsed
    for item in extra_env.split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, val = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"Invalid --extra-env item {item!r}; expected KEY=VALUE")
        clean_key = key.strip()
        if clean_key.upper().startswith("NVIDIA_") and not allow_cross_container_resume:
            raise ValueError(
                f"--extra-env may not override {clean_key!r} without --allow-cross-container-resume "
                "(scored compare runs must preserve container device identity)."
            )
        parsed[clean_key] = val.strip()
    return parsed


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture: bool = True,
    stream: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run subprocess with redacted output; streams live when ``stream=True`` and captures silently when ``stream=False``."""
    safe = _sanitize_cmd(cmd)
    _emit(f"+ {safe}")
    if stream:
        buf: list[str] = []
        popen = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert popen.stdout is not None
        for line in popen.stdout:
            clean = _redact_text(line)
            sys.stdout.write(clean)
            sys.stdout.flush()
            if capture:
                buf.append(clean)
        rc = popen.wait()
        combined = "".join(buf) if capture else ""
        if check and rc != 0:
            raise RuntimeError(f"Command failed ({rc}): {safe}")
        return subprocess.CompletedProcess(cmd, rc, stdout=combined, stderr="")

    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    out_clean = _redact_text(proc.stdout or "")
    err_clean = _redact_text(proc.stderr or "")
    if check and proc.returncode != 0:
        detail = err_clean.strip()[-2000:]
        msg = f"Command failed ({proc.returncode}): {safe}"
        if detail:
            msg = f"{msg}: {detail}"
        raise RuntimeError(msg)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=out_clean, stderr=err_clean)


def _ensure_cached_base_repo(base_commit: str) -> Path:
    """Maintain a cached git repository on the Volume that contains ``base_commit`` by SHA."""
    volume.reload()
    cached_repo = Path("/mnt/halo/opt-base-repo")
    if not (cached_repo / ".git").exists():
        tmp_repo = Path(f"/mnt/halo/.opt-base-repo-init-{os.getpid()}")
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        tmp_repo.mkdir(parents=True, exist_ok=True)
        _run(["git", "init"], cwd=tmp_repo)
        _run(["git", "remote", "add", "origin", UPSTREAM_REPO], cwd=tmp_repo)
        _run(["git", "fetch", "--depth", "1", "origin", base_commit], cwd=tmp_repo)
        _run(["git", "checkout", "--force", "FETCH_HEAD"], cwd=tmp_repo)
        if cached_repo.exists():
            shutil.rmtree(cached_repo)
        tmp_repo.rename(cached_repo)
        volume.commit()
        return cached_repo

    chk = subprocess.run(
        ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
        cwd=cached_repo,
        capture_output=True,
    )
    if chk.returncode != 0:
        _run(["git", "fetch", "--depth", "1", "origin", base_commit], cwd=cached_repo)
        volume.commit()
    return cached_repo


def _warm_row_model_snapshot(cached_repo: Path, base_commit: str, row_id: str) -> dict[str, str]:
    """Read ``rows.yaml`` at ``base_commit`` and download the row's Hugging Face model snapshot into
    ``/mnt/halo/hf`` on CPU16 so concurrent GPU workers do not race downloading weights on B200s."""
    show = subprocess.run(
        ["git", "show", f"{base_commit}:scripts/benchmarks/reference/rows.yaml"],
        cwd=cached_repo,
        capture_output=True,
        text=True,
    )
    if show.returncode != 0 or not show.stdout:
        return {}
    import yaml  # noqa: PLC0415 — container-only dependency

    doc = yaml.safe_load(show.stdout) or {}
    row_spec = None
    for item in doc.get("rows") or []:
        if isinstance(item, dict) and item.get("id") == row_id:
            row_spec = item
            break
    if not row_spec or not isinstance(row_spec.get("model"), dict):
        return {}
    model_id = str(row_spec["model"].get("id") or "").strip()
    revision = str(row_spec["model"].get("revision") or "").strip() or None
    if not model_id:
        return {}

    from huggingface_hub import snapshot_download  # noqa: PLC0415 — container-only dependency

    _emit(f"Warming Hugging Face snapshot {model_id} (revision={revision or 'default'}) on CPU16...")
    local_path = snapshot_download(repo_id=model_id, revision=revision)
    volume.commit()
    return {"model_id": model_id, "revision": revision or "", "snapshot_path": str(local_path)}


def _prepare_work_repo(
    *,
    base_commit: str,
    repo_url: str = "",
    ref: str = "",
    git_bundle: bytes = b"",
    patch_bytes: bytes = b"",
    untracked_tar: bytes = b"",
    expected_head_sha: str = "",
) -> Path:
    """Hydrate an isolated git checkout on local NVMe (``/tmp/halo-work``) at ``base_commit`` + candidate."""
    cached_repo = _ensure_cached_base_repo(base_commit)
    work = Path("/tmp/halo-work")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(cached_repo, work, symlinks=True)

    _run(["git", "config", "user.email", "bench@local"], cwd=work)
    _run(["git", "config", "user.name", "Halo Bench"], cwd=work)
    _run(["git", "checkout", "--force", base_commit], cwd=work)

    if repo_url and ref:
        _run(["git", "fetch", repo_url, ref], cwd=work)
        _run(["git", "checkout", "-B", "opt-candidate", "FETCH_HEAD"], cwd=work)
    elif git_bundle:
        bundle_file = Path("/tmp/candidate.bundle")
        bundle_file.write_bytes(git_bundle)
        _run(["git", "fetch", str(bundle_file), "HEAD"], cwd=work)
        _run(["git", "checkout", "-B", "opt-candidate", "FETCH_HEAD"], cwd=work)
    else:
        _run(["git", "checkout", "-B", "opt-candidate"], cwd=work)
        if patch_bytes:
            patch_file = Path("/tmp/candidate.patch")
            patch_file.write_bytes(patch_bytes)
            _run(["git", "apply", "--whitespace=nowarn", str(patch_file)], cwd=work)
        if untracked_tar:
            with tarfile.open(fileobj=io.BytesIO(untracked_tar), mode="r:gz") as tf:
                tf.extractall(path=work, filter="data")

        status = subprocess.run(["git", "status", "--porcelain"], cwd=work, capture_output=True, text=True, check=True)
        if status.stdout.strip():
            _run(["git", "add", "-A"], cwd=work)
            commit_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Halo Bench",
                "GIT_AUTHOR_EMAIL": "bench@local",
                "GIT_COMMITTER_NAME": "Halo Bench",
                "GIT_COMMITTER_EMAIL": "bench@local",
            }
            _run(["git", "commit", "-m", "opt candidate"], cwd=work, env=commit_env)

    hydrated = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True, check=True
    ).stdout.strip()
    if expected_head_sha and hydrated != expected_head_sha:
        raise RuntimeError(f"Hydrated commit {hydrated} does not match expected {expected_head_sha}")
    return work


def _vol_data_root(base_commit: str) -> Path:
    """Scope canonical datasets on the Volume by ``base_commit`` so scored runs never inherit data built by another
    base or candidate tree."""
    return Path(f"/mnt/halo/ref-data/{base_commit[:12]}")


def _stage_ref_root_local(base_commit: str, row_id: str, include_prep: bool) -> Path:
    """Stage row reference data strictly from the base-scoped Volume root onto ``/tmp/ref-root`` so kit hard links
    stay on one filesystem and scored runs never inherit unscoped or another base's canonical data."""
    volume.reload()
    vol_root = _vol_data_root(base_commit)
    vol_root.mkdir(parents=True, exist_ok=True)
    local_root = Path("/tmp/ref-root")
    if local_root.exists():
        shutil.rmtree(local_root)
    local_root.mkdir(parents=True, exist_ok=True)

    rel_paths = [Path("data") / row_id]
    if include_prep:
        rel_paths.extend((Path("data") / "samples", Path("preparation"), Path("models")))
    for rel in rel_paths:
        src = vol_root / rel
        if src.exists():
            shutil.copytree(src, local_root / rel, symlinks=True)
    return local_root


def _sync_ref_root_back(base_commit: str, local_root: Path, row_id: str, include_prep: bool) -> None:
    """Copy newly generated canonical datasets back to the base-scoped Volume root without touching existing files."""
    vol_root = _vol_data_root(base_commit)
    vol_root.mkdir(parents=True, exist_ok=True)
    copied = False
    rel_roots = [Path("data") / row_id]
    if include_prep:
        rel_roots.extend((Path("data") / "samples", Path("preparation"), Path("models")))
    for rel_root in rel_roots:
        src = local_root / rel_root
        if src.exists():
            for path in src.rglob("*"):
                rel = path.relative_to(local_root)
                target = vol_root / rel
                if path.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                    copied = True
    if copied:
        volume.commit()


def _redact_logs_under(root: Path) -> None:
    """Stream-redact credentials in ``*.log`` files of any size under ``root`` before archiving or syncing."""
    for path in sorted(root.rglob("*.log")):
        if not path.is_file():
            continue
        tmp_path = path.with_name(f".{path.name}.redact.tmp")
        changed = False
        try:
            with (
                path.open("r", encoding="utf-8", errors="replace") as src,
                tmp_path.open("w", encoding="utf-8") as dst,
            ):
                for line in src:
                    redacted = _redact_text(line)
                    if redacted != line:
                        changed = True
                    dst.write(redacted)
            if changed:
                tmp_path.replace(path)
            else:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def _verify_canonical_data_dir(data_dir: Path, *, point: str = "") -> list[str]:
    """Verify that base-scoped canonical data under ``data_dir`` contains non-empty ``canonical.jsonl`` + matching
    ``canonical.jsonl.sha256`` sidecars (and specifically covers ``point`` when given). Returns verified length dirs."""
    if not data_dir.is_dir():
        return []
    req_seq = ""
    if point:
        pm = _POINT_RE.fullmatch(point.strip())
        if not pm:
            return []
        req_seq = f"s{pm.group(1)}"
    candidates = [data_dir / req_seq] if req_seq else sorted(p for p in data_dir.iterdir() if p.is_dir())
    verified: list[str] = []
    for sub in candidates:
        canonical = sub / "canonical.jsonl"
        sha_file = sub / "canonical.jsonl.sha256"
        if not (canonical.is_file() and canonical.stat().st_size > 0 and sha_file.is_file()):
            continue
        recorded = sha_file.read_text(encoding="utf-8", errors="replace").split()
        if not recorded or not _SHA256_HEX_RE.fullmatch(recorded[0]):
            continue
        actual = hashlib.sha256()
        with canonical.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                actual.update(chunk)
        if actual.hexdigest() == recorded[0]:
            verified.append(sub.name)
    return verified


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _pack_dir_tar(root: Path, max_file_mb: int = 15) -> bytes:
    buf = io.BytesIO()
    max_bytes = max_file_mb * 1024 * 1024
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.stat().st_size <= max_bytes:
                tf.add(path, arcname=str(path.relative_to(root)))
    return buf.getvalue()


def _container_env(
    work: Path, *, is_gpu: bool, extra_env: str = "", allow_cross_container_resume: bool = False
) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(work)}
    if is_gpu and allow_cross_container_resume:
        # Diagnostic-only cross-container --resume mode: Modal injects a per-container GPU UUID into
        # NVIDIA_VISIBLE_DEVICES which launching.py hashes into launch_identity_env. Left untouched by default so
        # scored compare runs never mix devices across containers.
        env["NVIDIA_VISIBLE_DEVICES"] = "all"
    env.update(_parse_extra_env(extra_env, allow_cross_container_resume=allow_cross_container_resume))
    return env


def _parse_measure_output(text: str) -> dict[str, object]:
    """Extract structured metrics from ``compare.py measure`` output."""
    parsed: dict[str, object] = {}
    for line in reversed(text.splitlines()):
        if line.startswith("REFERENCE_RESULT "):
            try:
                payload = json.loads(line.split(" ", 1)[1])
                if isinstance(payload, dict):
                    parsed["reference_result"] = payload
                    return parsed
            except json.JSONDecodeError:
                pass
    patterns = {
        "tokens_per_s": r"([0-9]+(?:\.[0-9]+)?)\s+tokens/s/GPU",
        "peak_gib": r"peak\s+([0-9]+(?:\.[0-9]+)?)\s+GiB",
        "batch_digests_sha256": r"batch_digests_sha256[:=\s]+([0-9a-f]{64})",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            raw = m.group(1)
            parsed[key] = raw if key == "batch_digests_sha256" else float(raw)
    return parsed


def _extract_test_summary(output: str) -> list[str]:
    """Pull compact pytest summary and Halo GPU harness RESULT lines for fan-out provenance."""
    lines: list[str] = []
    for line in output.splitlines():
        s = line.strip()
        if (
            re.search(r"\b\d+\s+passed\b", s)
            or s.startswith("RESULT:")
            or s.startswith("__HALO_TEST_RESULT__")
            or s.startswith("FAILED ")
        ):
            lines.append(s[:240])
    return lines[-12:]


def _finite_num_or_none(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _classify_compare_status(
    *,
    action: str,
    fresh: bool,
    run_rc: int,
    report_rc: int,
    result_payload: dict | None,
    allow_cross_container_resume: bool,
    expected_head_sha: str = "",
    report_text: str | None = None,
    report_error: bool = False,
) -> tuple[str, bool]:
    """Classify compare/preview outcome without confusing relaxed_repeats's expected exit 1 with an error,
    handling capacity-only previews, and never accepting stale, modified, kit-changed, SHA-mismatched, or
    diagnostic compare runs as scored ``ok``."""
    if not fresh or not isinstance(result_payload, dict):
        return "execution_error", False
    verdict = result_payload.get("verdict") or {}
    verdict_pass = bool(verdict.get("pass", False))

    if action == "preview":
        is_preview = bool(verdict.get("preview", False))
        failed = [str(item) for item in (verdict.get("failed") or [])]
        non_preview_failures = [item for item in failed if not item.startswith("PREVIEW at ")]
        has_points = bool(result_payload.get("points"))
        # Pinned compare.py report exits 1 on valid previews because PREVIEW prevents a scored manifest result block,
        # printing "No result block:" and "- a check failed: PREVIEW at ...". Accept that exact preview exit as well
        # as rc==0 while rejecting exceptions, crashes, tracebacks, or empty reports.
        report_ok = not report_error and (
            (report_rc == 0 and (report_text is None or bool(report_text.strip())))
            or (
                report_rc == 1
                and isinstance(report_text, str)
                and "No result block:" in report_text
                and "- a check failed: PREVIEW at " in report_text
            )
        )
        if run_rc in (0, 1) and report_ok and is_preview and has_points and not non_preview_failures:
            return "preview_complete", False
        return "preview_check_failed", False

    head_info = result_payload.get("head") or {}
    head_modified = bool(head_info.get("modified", True))
    head_commit = str(head_info.get("commit") or "")
    kit_changed = [
        path
        for path, entry in (result_payload.get("kit") or {}).items()
        if isinstance(entry, dict) and entry.get("head") != entry.get("base")
    ]
    kit_modified = bool(result_payload.get("kit_modified", False)) or bool(kit_changed)
    missing_pts = bool(result_payload.get("points_missing"))
    extra_pts = bool(result_payload.get("points_outside_row"))
    sha_ok = not expected_head_sha or head_commit == expected_head_sha
    if (
        run_rc == 0
        and report_rc == 0
        and verdict_pass
        and not head_modified
        and not kit_modified
        and not missing_pts
        and not extra_pts
        and sha_ok
    ):
        return ("diagnostic_ok" if allow_cross_container_resume else "ok"), True
    return "compare_failed", verdict_pass


def _validate_cli_args(
    *,
    action: str,
    hardware: str,
    row_id: str,
    run_name: str,
    side: str,
    repeats: int | None,
    resume: bool,
    point: str,
    cmd: str,
    workers: int,
    extra_env: str,
    allow_cross_container_resume: bool,
    repo: str = "",
    ref: str = "",
) -> tuple[int, str, str]:
    """Validate CLI flag combinations and return ``(resolved_repeats, resolved_hardware, resolved_run_name)``."""
    valid_actions = {"measure", "compare", "preview", "data", "warm-cache", "variance", "test-fanout", "shell"}
    if action not in valid_actions:
        raise ValueError(f"Unsupported --action {action!r}; choose from {sorted(valid_actions)}.")

    resolved_run_name = run_name.strip() or f"inkling_{action}"
    if not _RUN_NAME_RE.match(resolved_run_name):
        raise ValueError(
            f"Invalid --run-name {resolved_run_name!r}; must start with [A-Za-z0-9] and use only [A-Za-z0-9._-]."
        )

    if hardware and hardware not in ("cpu16", "b200", "b200x2"):
        raise ValueError(f"Unsupported --hardware {hardware!r}; choose from 'cpu16', 'b200', 'b200x2'.")
    if action in ("data", "warm-cache"):
        if hardware and hardware != "cpu16":
            raise ValueError(f"--action {action!r} always runs on cpu16; remove --hardware {hardware!r}.")
        resolved_hardware = "cpu16"
    elif action == "variance":
        if hardware and hardware != "b200":
            raise ValueError(f"--action variance always spawns 1x B200 workers; remove --hardware {hardware!r}.")
        if row_id.endswith("-cpu16"):
            raise ValueError(f"--action variance spawns GPU B200 workers and does not support CPU row {row_id!r}.")
        resolved_hardware = "b200"
    elif action == "test-fanout":
        if hardware:
            raise ValueError(
                f"--action test-fanout schedules fixed cpu16/b200/b200x2 shards; remove --hardware {hardware!r}."
            )
        resolved_hardware = "b200"
    else:
        resolved_hardware = hardware or ("cpu16" if row_id.endswith("-cpu16") else "b200")

    if side not in ("head", "base"):
        raise ValueError(f"Invalid --side {side!r}; expected 'head' or 'base'.")
    if side == "base" and action in ("compare", "preview", "test-fanout", "data", "warm-cache"):
        raise ValueError(f"--side base is invalid for --action {action!r} (only measure, variance, shell).")
    if resume and action not in ("compare", "preview"):
        raise ValueError(f"--resume is only supported for --action compare or preview (got {action!r}).")
    if resume and action == "compare" and not allow_cross_container_resume:
        raise ValueError(
            "Cross-invocation --resume on --action compare spans separate Modal containers and cannot produce a "
            "single-host scored result; pass --allow-cross-container-resume to run in diagnostic mode."
        )
    if action == "compare" and repo and not _FULL_SHA_RE.match(ref):
        raise ValueError(
            f"Scored --action compare with --repo requires a full 40-hex commit SHA for --ref (got {ref!r}); "
            "mutable branch or tag names are not allowed."
        )
    if action == "shell" and not cmd.strip():
        raise ValueError("--cmd is required for --action shell.")
    if action == "variance" and workers < 2:
        raise ValueError(f"--action variance requires --workers >= 2 (got {workers}).")
    if action == "data" and point:
        raise ValueError(
            "--point is not used with --action data (builds all canonical sequence datasets for the row)."
        )
    if action == "measure" and row_id.endswith("-cpu16") and point:
        raise ValueError(f"--point is not used with preparation row {row_id!r}.")
    if allow_cross_container_resume and action == "compare":
        _emit(
            "WARNING: --allow-cross-container-resume enabled; output writes to compare_diagnostic/ with status "
            "'diagnostic_ok' and must not be used for scored submissions."
        )
    _parse_extra_env(extra_env, allow_cross_container_resume=allow_cross_container_resume)

    resolved_repeats = (1 if action == "preview" else 3) if repeats is None else repeats
    if action == "preview" and resolved_repeats not in (1, 2):
        raise ValueError(f"--action preview requires --repeats 1 or 2 (got {resolved_repeats}).")
    if action == "compare" and resolved_repeats < 3:
        raise ValueError(
            f"--action compare requires --repeats >= 3 (got {resolved_repeats}); use --action preview for 1 or 2."
        )
    return resolved_repeats, resolved_hardware, resolved_run_name


def _output_subdir(action: str, allow_cross_container_resume: bool) -> str:
    """Keep diagnostic resumed compare artifacts strictly separated from scored compare artifacts."""
    if action == "compare" and allow_cross_container_resume:
        return "compare_diagnostic"
    return action


def _execute_remote(
    *,
    is_gpu: bool,
    action: str,
    run_name: str,
    row_id: str,
    base_commit: str,
    repo_url: str,
    ref: str,
    git_bundle: bytes,
    patch_bytes: bytes,
    untracked_tar: bytes,
    delivery_mode: str,
    expected_head_sha: str,
    uploaded_untracked: list[str],
    runner_sha256: str,
    repeats: int,
    points: str,
    point: str,
    cmd: str,
    launch_timeout: int,
    resume: bool,
    overwrite: bool,
    extra_env: str,
    side: str = "head",
    allow_cross_container_resume: bool = False,
    return_log: bool = False,
    require_data: bool = False,
) -> dict:
    t0 = time.monotonic()
    modal_task_id = os.environ.get("MODAL_TASK_ID", "")
    invocation_id = uuid.uuid4().hex[:12]
    if action == "warm-cache":
        cached_repo = _ensure_cached_base_repo(base_commit)
        model_info = _warm_row_model_snapshot(cached_repo, base_commit, row_id)
        volume.reload()
        data_dir = _vol_data_root(base_commit) / "data" / row_id
        verified_lengths = _verify_canonical_data_dir(data_dir, point=point)
        data_present = bool(verified_lengths)
        if require_data and not data_present:
            raise FileNotFoundError(
                f"Valid base-scoped canonical data (canonical.jsonl + matching .sha256) missing at {data_dir}"
                f"{f' for point {point!r}' if point else ''}; run --action data --base-commit {base_commit} first."
            )
        return {
            "status": "ok",
            "base_commit": base_commit,
            "row_id": row_id,
            "model_warm": model_info,
            "base_scoped_data_present": data_present,
            "verified_data_lengths": verified_lengths,
            "data_root": str(_vol_data_root(base_commit)),
            "modal_task_id": modal_task_id,
            "runner_sha256": runner_sha256,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    work = _prepare_work_repo(
        base_commit=base_commit,
        repo_url=repo_url,
        ref=ref,
        git_bundle=git_bundle,
        patch_bytes=patch_bytes,
        untracked_tar=untracked_tar,
        expected_head_sha="" if side == "base" else expected_head_sha,
    )
    if side == "base" or action == "data":
        # Canonical dataset building always runs on unmodified base_commit so scored runs never inherit head-built data.
        _run(["git", "checkout", "--force", base_commit], cwd=work)

    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True, check=True
    ).stdout.strip()
    if (side == "base" or action == "data") and head_sha != base_commit:
        raise RuntimeError(f"Expected base checkout {base_commit}, got {head_sha}")
    env = _container_env(
        work,
        is_gpu=is_gpu,
        extra_env=extra_env,
        allow_cross_container_resume=allow_cross_container_resume,
    )

    gpu_info = ""
    if is_gpu:
        proc_gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        gpu_info = proc_gpu.stdout.strip()
        _emit(f"GPU: {gpu_info}")

    if action == "shell":
        if not cmd.strip():
            raise ValueError("--cmd is required for action=shell")
        proc = _run(["bash", "-lc", cmd], cwd=work, env=env, check=False, capture=True, stream=True)
        out_text = _redact_text(proc.stdout or "")
        payload = {
            "status": "ok" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "head_sha": head_sha,
            "delivery_mode": delivery_mode,
            "gpu": gpu_info,
            "modal_task_id": modal_task_id,
            "runner_sha256": runner_sha256,
            "wall_s": time.monotonic() - t0,
            "summary_lines": _extract_test_summary(out_text),
        }
        if return_log:
            # Gzip full redacted output (zero character truncation) for faithful per-shard log retention.
            payload["log_gz"] = gzip.compress(out_text.encode("utf-8"))
        return payload

    include_prep = (action == "data") or row_id.endswith("-cpu16") or (not is_gpu)
    local_root = _stage_ref_root_local(base_commit, row_id, include_prep=include_prep)
    env["HALO_BENCHMARK_ROOT"] = str(local_root)

    if action == "data":
        data_cmd = [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "data",
            row_id,
            "--root",
            str(local_root),
        ]
        _run(data_cmd, cwd=work, env=env, check=True, capture=True, stream=True)
        _sync_ref_root_back(base_commit, local_root, row_id, include_prep=True)
        return {
            "status": "ok",
            "action": "data",
            "row_id": row_id,
            "base_commit": base_commit,
            "head_sha": head_sha,
            "delivery_mode": delivery_mode,
            "modal_task_id": modal_task_id,
            "runner_sha256": runner_sha256,
            "wall_s": time.monotonic() - t0,
        }

    local_out = Path("/tmp/ref-out")
    if local_out.exists():
        shutil.rmtree(local_out)
    subdir = _output_subdir(action, allow_cross_container_resume)
    shared_vol_out = Path(f"/mnt/halo/ref-results/{run_name}/{subdir}")
    # Every invocation publishes into its own unique inv_<id> directory so concurrent Modal Volume v2 containers
    # never clobber each other under last-write-wins semantics.
    vol_out = shared_vol_out / f"inv_{invocation_id}"
    volume.reload()
    if not resume and not overwrite and shared_vol_out.exists() and any(shared_vol_out.iterdir()):
        raise FileExistsError(
            f"Remote Volume directory {shared_vol_out} already exists; pass --overwrite or a new --run-name."
        )
    if resume:
        # Hydrate top-level kit state directly from the newest prior inv_* folder (or legacy top-level shared_vol_out).
        resume_src: Path | None = None
        if shared_vol_out.exists():
            inv_dirs = [
                p
                for p in shared_vol_out.iterdir()
                if p.is_dir() and p.name.startswith("inv_") and any(c.name != "runner.json" for c in p.iterdir())
            ]
            if inv_dirs:
                inv_dirs.sort(
                    key=lambda p: (
                        (p / "runner.json").stat().st_mtime_ns
                        if (p / "runner.json").is_file()
                        else p.stat().st_mtime_ns,
                        p.name,
                    ),
                    reverse=True,
                )
                resume_src = inv_dirs[0]
            elif any(not p.name.startswith("inv_") for p in shared_vol_out.iterdir()):
                resume_src = shared_vol_out
        if resume_src is None:
            raise FileNotFoundError(
                f"--resume requested for {shared_vol_out}, but no prior invocation directory exists to resume from."
            )
        shutil.copytree(resume_src, local_out, symlinks=True)
    else:
        local_out.mkdir(parents=True, exist_ok=True)

    def _write_runner_meta(meta: dict) -> None:
        text = json.dumps(meta, indent=2) + "\n"
        (local_out / "runner.json").write_text(text)
        vol_out.mkdir(parents=True, exist_ok=True)
        (vol_out / "runner.json").write_text(text)

    if action == "measure":
        measure_cmd = [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            row_id,
            "--root",
            str(local_root),
            "--out",
            str(local_out),
            "--timeout",
            str(launch_timeout),
        ]
        if point:
            measure_cmd += ["--point", point]
        proc = _run(measure_cmd, cwd=work, env=env, check=True, capture=True, stream=True)
        _redact_logs_under(local_out)
        metrics = _parse_measure_output(proc.stdout or "")
        launch_json = next(local_out.rglob("launch.json"), None)
        if launch_json and launch_json.exists():
            data = json.loads(launch_json.read_text())
            metrics["launch_json"] = {
                "rate": data.get("rate"),
                "peak_allocated_gib": data.get("peak_allocated_gib") or data.get("peak_mem_allocated_gib"),
                "time_to_step1_s": data.get("time_to_step1_s"),
                "time_to_window_s": data.get("time_to_window_s"),
                "batch_digests_sha256": data.get("batch_digests_sha256"),
                "step1_loss": data.get("step1_loss"),
                "loss_mean": data.get("loss_mean"),
                "grad_norm_step1": data.get("grad_norm_step1"),
                "identity": data.get("identity"),
            }
        meta = {
            "action": "measure",
            "status": "ok",
            "side": side,
            "row_id": row_id,
            "point": point,
            "base_commit": base_commit,
            "data_root": str(_vol_data_root(base_commit)),
            "head_sha": head_sha,
            "expected_head_sha": expected_head_sha,
            "delivery_mode": delivery_mode,
            "uploaded_untracked_files": uploaded_untracked,
            "gpu": gpu_info,
            "modal_task_id": modal_task_id,
            "invocation_id": invocation_id,
            "volume_output_dir": str(vol_out),
            "image": HALO_IMAGE_TAG,
            "runner_sha256": runner_sha256,
            "wall_s": time.monotonic() - t0,
            "metrics": metrics,
        }
        if vol_out.exists():
            shutil.rmtree(vol_out)
        vol_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_out, vol_out, symlinks=True)
        _write_runner_meta(meta)
        volume.commit()
        return {**meta, "tar": _pack_dir_tar(local_out)}

    if action in ("compare", "preview"):
        if action == "preview":
            run_cmd = [
                "python",
                "competition/relaxed_repeats.py",
                "preview",
                "run",
                row_id,
                f"--base={base_commit}",
                f"--repeats={repeats}",
                f"--root={local_root}",
                f"--out={local_out}",
                f"--timeout={launch_timeout}",
            ]
        else:
            run_cmd = [
                "python",
                "scripts/benchmarks/reference/compare.py",
                "run",
                row_id,
                f"--base={base_commit}",
                f"--repeats={repeats}",
                f"--root={local_root}",
                f"--out={local_out}",
                f"--timeout={launch_timeout}",
            ]
        if points and points != "all":
            run_cmd.append(f"--points={points}")

        result_file = local_out / "result.json"
        pre_mtime_ns = result_file.stat().st_mtime_ns if result_file.exists() else None
        pre_sha = _file_sha256(result_file)
        run_rc = 1
        run_error = ""
        try:
            proc_run = _run(run_cmd, cwd=work, env=env, check=False, capture=False, stream=True)
            run_rc = proc_run.returncode
        except Exception as exc:
            run_error = _redact_text(f"{type(exc).__name__}: {exc}")

        _redact_logs_under(local_out)
        post_sha = _file_sha256(result_file)
        fresh = result_file.exists() and (
            pre_mtime_ns is None or result_file.stat().st_mtime_ns > pre_mtime_ns or post_sha != pre_sha
        )
        rj: dict | None = None
        report_text = ""
        report_rc = 1
        report_error = False
        diagnostic = bool(action == "compare" and allow_cross_container_resume)
        if fresh:
            try:
                loaded = json.loads(result_file.read_text())
                if isinstance(loaded, dict):
                    rj = loaded
            except json.JSONDecodeError:
                rj = None
            (local_out / "report.txt").unlink(missing_ok=True)
            try:
                # Diagnostic reports capture output before emitting so an unmarked YAML result block is never streamed.
                rep_proc = _run(
                    ["python", "scripts/benchmarks/reference/compare.py", "report", str(local_out)],
                    cwd=work,
                    env=env,
                    check=False,
                    capture=True,
                    stream=not diagnostic,
                )
                report_rc = rep_proc.returncode
                report_text = _redact_text(rep_proc.stdout or "")
                if diagnostic:
                    cutoff = report_text.find("\nresult:\n")
                    summary_only = report_text[:cutoff] if cutoff != -1 else report_text
                    report_text = (
                        "[DIAGNOSTIC CROSS-CONTAINER RESUME — NOT VALID FOR SCORING]\n"
                        "(Manifest result block withheld; run a single-container compare for scored results.)\n\n"
                        + summary_only.strip()
                        + "\n"
                    )
                    _emit(report_text)
                (local_out / "report.txt").write_text(report_text)
            except Exception as exc:
                report_rc = 1
                report_text = ""
                report_error = True
                err_msg = _redact_text(f"{type(exc).__name__}: {exc}")
                run_error = f"{run_error}; report error: {err_msg}" if run_error else f"report error: {err_msg}"

        status, verdict_pass = _classify_compare_status(
            action=action,
            fresh=fresh,
            run_rc=run_rc,
            report_rc=report_rc,
            result_payload=rj,
            allow_cross_container_resume=allow_cross_container_resume,
            expected_head_sha=expected_head_sha,
            report_text=report_text,
            report_error=report_error,
        )
        publish_artifacts = status in ("ok", "preview_complete", "diagnostic_ok")

        meta = {
            "action": action,
            "status": status,
            "diagnostic": diagnostic,
            "row_id": row_id,
            "base_commit": base_commit,
            "data_root": str(_vol_data_root(base_commit)),
            "volume_output_dir": str(vol_out),
            "run_returncode": run_rc,
            "run_error": run_error,
            "report_returncode": report_rc,
            "verdict_pass": verdict_pass,
            "fresh_result": fresh,
            "result_sha256": post_sha if publish_artifacts else "",
            "head_sha": head_sha,
            "expected_head_sha": expected_head_sha,
            "delivery_mode": delivery_mode,
            "uploaded_untracked_files": uploaded_untracked,
            "gpu": gpu_info,
            "modal_task_id": modal_task_id,
            "invocation_id": invocation_id,
            "image": HALO_IMAGE_TAG,
            "runner_sha256": runner_sha256,
            "cross_container_resume": allow_cross_container_resume,
            "wall_s": time.monotonic() - t0,
        }
        # Publish result.json/report.txt to the Volume and returned tar ONLY after successful classification.
        if publish_artifacts:
            if vol_out.exists():
                shutil.rmtree(vol_out)
            vol_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(local_out, vol_out, symlinks=True)
            _write_runner_meta(meta)
            volume.commit()
            tar_payload = _pack_dir_tar(local_out)
        else:
            if vol_out.exists():
                shutil.rmtree(vol_out)
            vol_out.mkdir(parents=True, exist_ok=True)
            # In resumable modes (preview or opt-in diagnostic resume), persist completed launch/probe subdirectories
            # for a subsequent --resume while withholding result.json and report.txt from both Volume and returned tar.
            if action == "preview" or allow_cross_container_resume:
                for child in local_out.iterdir():
                    if child.name in ("result.json", "report.txt", "runner.json"):
                        continue
                    dst = vol_out / child.name
                    if child.is_dir():
                        shutil.copytree(child, dst, symlinks=True)
                    else:
                        shutil.copy2(child, dst)
            _write_runner_meta(meta)
            volume.commit()
            err_dir = Path("/tmp/ref-out-err")
            if err_dir.exists():
                shutil.rmtree(err_dir)
            err_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_out / "runner.json", err_dir / "runner.json")
            tar_payload = _pack_dir_tar(err_dir)
            report_text = ""

        return {**meta, "report": report_text, "tar": tar_payload}

    raise ValueError(f"Unsupported action: {action!r}")


@app.function(image=image, cpu=16, memory=65536, volumes={"/mnt/halo": volume}, secrets=_SECRETS, timeout=3600)
def run_cpu16(**kwargs) -> dict:
    return _execute_remote(is_gpu=False, **kwargs)


@app.function(
    image=image, gpu="B200:1", cpu=16, memory=131072, volumes={"/mnt/halo": volume}, secrets=_SECRETS, timeout=8 * 3600
)
def run_b200(**kwargs) -> dict:
    return _execute_remote(is_gpu=True, **kwargs)


@app.function(
    image=image,
    gpu="B200:1",
    cpu=16,
    memory=131072,
    volumes={"/mnt/halo": volume},
    secrets=_SECRETS,
    timeout=2 * 3600,
    single_use_containers=True,
)
def run_b200_isolated(**kwargs) -> dict:
    """Single-use B200 container so concurrent variance workers never reuse a warm JIT container."""
    return _execute_remote(is_gpu=True, **kwargs)


@app.function(
    image=image, gpu="B200:2", cpu=32, memory=262144, volumes={"/mnt/halo": volume}, secrets=_SECRETS, timeout=2 * 3600
)
def run_b200x2(**kwargs) -> dict:
    return _execute_remote(is_gpu=True, **kwargs)


def _git_nul_paths(worktree: Path, args: list[str]) -> list[str]:
    """Read NUL-delimited paths from git so filenames with spaces/escapes never bypass basename checks."""
    out = subprocess.run(["git", *args], cwd=worktree, capture_output=True, check=True).stdout
    return [raw.decode("utf-8", errors="surrogateescape") for raw in out.split(b"\0") if raw]


def _bundle_local_worktree(
    worktree: Path, base_commit: str, *, allow_dirty: bool, action_name: str = "compare"
) -> tuple[bytes, bytes, bytes, str, str, list[str]]:
    """Package a local checkout as an exact git bundle (clean) or dirty patch+tar, failing loudly on secret files
    in both clean bundles and dirty trees. Returns ``(patch, untracked_tar, bundle, mode, expected_sha, untracked)``."""
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip()
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip()
    changed_tracked = _git_nul_paths(worktree, ["diff", "--name-only", "-z", base_commit])
    if not status:
        # Screen every path touched by any commit in the bundle range (catches secrets added then deleted).
        bundle_history = _git_nul_paths(
            worktree, ["log", "--name-only", "--pretty=format:", "-z", f"{base_commit}..HEAD"]
        )
        secret_hits = sorted({rel for rel in (*changed_tracked, *bundle_history) if _is_secret_filename(rel)})
        if secret_hits:
            raise ValueError(
                f"Refusing to bundle potential secret file(s) in {base_commit[:12]}..HEAD: {secret_hits}."
            )
        if head_sha == base_commit:
            return b"", b"", b"", "bundle", base_commit, []
        bundle_path = Path(f"/tmp/halo-bundle-{os.getpid()}.bundle")
        try:
            subprocess.run(
                ["git", "bundle", "create", str(bundle_path), f"{base_commit}..HEAD"],
                cwd=worktree,
                capture_output=True,
                check=True,
            )
            return b"", b"", bundle_path.read_bytes(), "bundle", head_sha, []
        finally:
            bundle_path.unlink(missing_ok=True)

    if not allow_dirty:
        raise ValueError(
            f"--action {action_name} requires a clean committed worktree (or --repo/--ref); "
            f"commit or stash uncommitted changes before running {action_name}."
        )

    untracked = _git_nul_paths(worktree, ["ls-files", "--others", "--exclude-standard", "-z"])
    secret_hits = sorted({rel for rel in (*changed_tracked, *untracked) if _is_secret_filename(rel)})
    if secret_hits:
        raise ValueError(
            f"Refusing to upload potential secret file(s) in dirty mode: {secret_hits}. "
            "Remove or exclude them before running."
        )

    diff = subprocess.run(
        ["git", "diff", "--binary", base_commit], cwd=worktree, capture_output=True, check=True
    ).stdout
    safe_untracked: list[str] = []
    for rel in untracked:
        p = worktree / rel
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        safe_untracked.append(rel)
    if safe_untracked:
        _emit(f"Bundling {len(safe_untracked)} untracked file(s): {safe_untracked}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in safe_untracked:
            tf.add(worktree / rel, arcname=rel)
    return diff, buf.getvalue() if safe_untracked else b"", b"", "dirty", "", safe_untracked


@app.local_entrypoint()
def main(
    action: str = "measure",
    row_id: str = "inkling2-mini-sft-lora-1gpu",
    hardware: str = "",
    worktree: str = "",
    repo: str = "",
    ref: str = "",
    base_commit: str = DEFAULT_BASE_COMMIT,
    run_name: str = "",
    repeats: int | None = None,
    points: str = "all",
    point: str = "",
    cmd: str = "",
    launch_timeout: int = 1800,
    resume: bool = False,
    overwrite: bool = False,
    allow_cross_container_resume: bool = False,
    extra_env: str = "",
    side: str = "head",
    workers: int = 5,
    out: str = "/tmp/halo_modal_out",
):
    if action in ("measure", "variance") and not point and not row_id.endswith("-cpu16"):
        point = "4096x1"
    resolved_repeats, resolved_hardware, resolved_run_name = _validate_cli_args(
        action=action,
        hardware=hardware,
        row_id=row_id,
        run_name=run_name,
        side=side,
        repeats=repeats,
        resume=resume,
        point=point,
        cmd=cmd,
        workers=workers,
        extra_env=extra_env,
        allow_cross_container_resume=allow_cross_container_resume,
        repo=repo,
        ref=ref,
    )

    patch_bytes = b""
    untracked_tar = b""
    git_bundle = b""
    delivery_mode = "cache"
    expected_head_sha = ""
    uploaded_untracked: list[str] = []
    if action != "warm-cache":
        if repo and ref:
            delivery_mode = "repo"
            expected_head_sha = ref if _FULL_SHA_RE.match(ref) else ""
            _emit(f"Using remote repo={_sanitize_cmd([repo])} ref={ref}")
        elif worktree:
            wt = Path(worktree).resolve()
            (
                patch_bytes,
                untracked_tar,
                git_bundle,
                delivery_mode,
                expected_head_sha,
                uploaded_untracked,
            ) = _bundle_local_worktree(
                wt, base_commit, allow_dirty=(action not in ("compare", "variance")), action_name=action
            )
            if delivery_mode == "bundle":
                _emit(f"Bundled {len(git_bundle)} bytes exact git bundle from {wt} (sha={expected_head_sha[:12]})")
            else:
                _emit(
                    f"Bundled {len(patch_bytes)} bytes patch + {len(untracked_tar)} bytes untracked from {wt} (dirty)"
                )
        else:
            raise ValueError("Provide either --repo <url> --ref <sha> or --worktree <local path>.")

    runner_hash = _runner_sha256()
    common = {
        "row_id": row_id,
        "base_commit": base_commit,
        "repo_url": repo,
        "ref": ref,
        "git_bundle": git_bundle,
        "patch_bytes": patch_bytes,
        "untracked_tar": untracked_tar,
        "delivery_mode": delivery_mode,
        "expected_head_sha": expected_head_sha,
        "uploaded_untracked": uploaded_untracked,
        "runner_sha256": runner_hash,
        "repeats": resolved_repeats,
        "points": points,
        "point": point,
        "cmd": cmd,
        "launch_timeout": launch_timeout,
        "resume": resume,
        "overwrite": overwrite,
        "extra_env": extra_env,
        "side": side,
        "allow_cross_container_resume": allow_cross_container_resume,
    }

    out_root = Path(out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if action == "warm-cache":
        res = run_cpu16.remote(action="warm-cache", run_name=resolved_run_name, **common)
        _emit(json.dumps(res, indent=2))
        return

    if action == "data":
        res = run_cpu16.remote(action="data", run_name=resolved_run_name, **common)
        _emit(json.dumps(res, indent=2))
        return

    if action == "variance":
        dest = out_root / f"{resolved_run_name}_variance.json"
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Output file {dest} already exists; pass --overwrite or a new --run-name.")
        if repo and ref and not _FULL_SHA_RE.match(ref):
            raise ValueError(
                f"--action variance with --repo requires a pinned 40-hex commit SHA for --ref (got {ref!r}) so "
                "parallel workers cannot fetch different commits."
            )
        if delivery_mode == "dirty":
            raise ValueError(
                "--action variance requires a clean committed worktree or pinned --repo/--ref SHA (dirty snapshots "
                "generate distinct synthetic commit timestamps across parallel workers)."
            )
        target_sha = base_commit if side == "base" else expected_head_sha
        if not _FULL_SHA_RE.match(target_sha):
            raise ValueError(f"--action variance requires a pinned 40-hex target commit SHA (got {target_sha!r}).")
        _emit("Warming shared Volume base-repo, model snapshot, and verifying base-scoped data once via CPU16...")
        warm_res = run_cpu16.remote(
            action="warm-cache", run_name=f"{resolved_run_name}_warm", require_data=True, **common
        )
        t_start = time.monotonic()
        handles: list[tuple[int, object | None, str]] = []
        for i in range(1, workers + 1):
            try:
                handles.append(
                    (i, run_b200_isolated.spawn(action="measure", run_name=f"{resolved_run_name}_w{i}", **common), "")
                )
            except Exception as exc:
                handles.append((i, None, _redact_text(f"spawn error: {exc}")))
        rates = []
        digests = set()
        worker_shas = set()
        gpu_uuids = []
        task_ids = set()
        rows = []
        any_failed = False
        for idx, h, spawn_err in handles:
            if h is None:
                any_failed = True
                rows.append({"worker": idx, "status": "error", "error": spawn_err, "wall_s": 0.0})
                continue
            try:
                res = h.get()
                st = str(res.get("status", "failed"))
                if st != "ok":
                    any_failed = True
                m = res.get("metrics") or {}
                rr = m.get("reference_result") or {}
                lj = m.get("launch_json") or {}
                rate = next(
                    (
                        v
                        for v in (
                            rr.get("tokens_per_second_per_gpu"),
                            rr.get("rate"),
                            lj.get("rate"),
                            m.get("tokens_per_s"),
                        )
                        if v is not None
                    ),
                    None,
                )
                digest = next(
                    (
                        v
                        for v in (
                            rr.get("batch_digests_sha256"),
                            lj.get("batch_digests_sha256"),
                            m.get("batch_digests_sha256"),
                        )
                        if v is not None
                    ),
                    None,
                )
                w_sha = str(res.get("head_sha") or "")
                rate_num = _finite_num_or_none(rate)
                if rate_num is not None and rate_num > 0.0:
                    rate_out: float | None = rate_num
                    rates.append(rate_out)
                else:
                    rate_out = None
                    any_failed = True
                digest_s = digest if isinstance(digest, str) else ""
                if _SHA256_HEX_RE.fullmatch(digest_s):
                    digest_out = digest_s
                    digests.add(digest_out)
                else:
                    digest_out = ""
                    any_failed = True
                if _FULL_SHA_RE.fullmatch(w_sha) and w_sha == target_sha:
                    worker_shas.add(w_sha)
                else:
                    if w_sha:
                        worker_shas.add(w_sha)
                    any_failed = True
                gpu_uuids.append(res.get("gpu", ""))
                raw_tid = res.get("modal_task_id")
                tid = raw_tid.strip() if isinstance(raw_tid, str) else ""
                if tid and not any(ch.isspace() for ch in tid):
                    task_ids.add(tid)
                else:
                    any_failed = True
                wall_num = _finite_num_or_none(res.get("wall_s", 0.0))
                rows.append(
                    {
                        "worker": idx,
                        "status": st,
                        "gpu": res.get("gpu", ""),
                        "modal_task_id": tid,
                        "head_sha": w_sha,
                        "delivery_mode": res.get("delivery_mode", delivery_mode),
                        "wall_s": round(wall_num, 2) if wall_num is not None else 0.0,
                        "rate_tok_s_gpu": rate_out,
                        "peak_allocated_gib": _finite_num_or_none(
                            rr.get("peak_mem_allocated_gib")
                            or rr.get("peak_allocated_gib")
                            or lj.get("peak_allocated_gib")
                        ),
                        "step1_loss": _finite_num_or_none(rr.get("step1_loss") or lj.get("step1_loss")),
                        "loss_mean": _finite_num_or_none(rr.get("loss_mean") or lj.get("loss_mean")),
                        "grad_norm_step1": _finite_num_or_none(rr.get("grad_norm_step1") or lj.get("grad_norm_step1")),
                        "batch_digests_sha256": digest_out,
                        "reference_result": rr,
                    }
                )
            except Exception as exc:
                any_failed = True
                rows.append({"worker": idx, "status": "error", "error": _redact_text(str(exc)), "wall_s": 0.0})
        if worker_shas != {target_sha} or len(digests) != 1 or len(rates) != workers or len(task_ids) != workers:
            any_failed = True
        wall_total = time.monotonic() - t_start
        if any_failed or not rates:
            mean_val = std_val = cv_val = min_val = max_val = None
        else:
            mean_r = statistics.mean(rates)
            std_r = statistics.stdev(rates) if len(rates) > 1 else 0.0
            cv_pct = (std_r / mean_r * 100.0) if mean_r > 0 else 0.0
            mean_val = round(mean_r, 2)
            std_val = round(std_r, 2)
            cv_val = round(cv_pct, 3)
            min_val = round(min(rates), 2)
            max_val = round(max(rates), 2)
        summary = {
            "status": "failed" if any_failed else "ok",
            "row_id": row_id,
            "point": point,
            "side": side,
            "workers": workers,
            "expected_head_sha": target_sha,
            "single_use_containers": True,
            "delivery_mode": delivery_mode,
            "unique_head_shas": sorted(worker_shas),
            "image": HALO_IMAGE_TAG,
            "runner_sha256": runner_hash,
            "warm_cache_s": warm_res.get("wall_s", 0.0),
            "parallel_wall_s": round(wall_total, 2),
            "sequential_sum_s": round(sum(float(r.get("wall_s", 0.0)) for r in rows), 2),
            "mean_tok_s_gpu": mean_val,
            "std_tok_s_gpu": std_val,
            "cv_pct": cv_val,
            "min_tok_s_gpu": min_val,
            "max_tok_s_gpu": max_val,
            "unique_batch_digests": sorted(digests),
            "unique_gpus": len(set(gpu_uuids)),
            "unique_containers": len(task_ids),
            "runs": rows,
        }
        dest.write_text(json.dumps(summary, indent=2) + "\n")
        _emit(json.dumps(summary, indent=2))
        _emit(f"Saved variance summary to {dest}")
        if any_failed:
            raise SystemExit(1)
        return

    if action == "test-fanout":
        dest = out_root / f"{resolved_run_name}_test_fanout.json"
        logs_dir = out_root / f"{resolved_run_name}_test_fanout_logs"
        if (dest.exists() or logs_dir.exists()) and not overwrite:
            raise FileExistsError(f"Output {dest} already exists; pass --overwrite or a new --run-name.")
        _emit("Warming shared Volume base-repo cache once via CPU16 before .spawn() fan-out...")
        warm_res = run_cpu16.remote(action="warm-cache", run_name=f"{resolved_run_name}_warm", **common)
        t_start = time.monotonic()
        shards = [
            (
                "cpu_inkling_sft",
                "cpu16",
                run_cpu16,
                "pytest -m cpu -q tests/cpu/models/test_inkling*.py "
                "tests/cpu/trainers/test_sft_cp_pad_token.py "
                "tests/cpu/trainers/test_sft_cp_token_accuracy.py "
                "tests/cpu/trainers/test_sft_loss_host_syncs.py "
                "tests/cpu/trainers/test_sft_loss_metrics.py "
                "tests/cpu/trainers/test_sft_loss_type.py "
                "tests/cpu/trainers/test_sft_mtp_entry.py "
                "tests/cpu/trainers/test_sft_mtp_metrics.py "
                "tests/cpu/trainers/test_sft_router_aux_weight.py "
                "tests/cpu/trainers/test_sft_rules.py "
                "tests/cpu/trainers/test_sft_trainer_multi_document_rows.py "
                "tests/cpu/trainers/test_sft_trl_loss_inputs.py "
                "tests/cpu/kernels/test_clamped_glu_variants.py "
                "tests/cpu/kernels/test_grouped_mm_backward.py "
                "tests/cpu/conventions/test_mutable_module_state_names.py",
            ),
            (
                "cpu_conventions_hosted",
                "cpu16",
                run_cpu16,
                "pytest -m cpu -q -p no:cacheprovider "
                "tests/cpu/conventions/test_bench_band.py "
                "tests/cpu/conventions/test_docs_link_check.py "
                "tests/cpu/conventions/test_env_var_catalogue.py "
                "tests/cpu/conventions/test_figure_manifest.py "
                "tests/cpu/conventions/test_gpu_harness_conventions.py "
                "tests/cpu/conventions/test_hosted_conventions_are_stdlib.py "
                "tests/cpu/conventions/test_import_layering.py "
                "tests/cpu/conventions/test_logger_form.py "
                "tests/cpu/conventions/test_messages_name_symbols.py "
                "tests/cpu/conventions/test_move_kit.py "
                "tests/cpu/conventions/test_package_inits.py "
                "tests/cpu/conventions/test_references_resolve.py "
                "tests/cpu/conventions/test_sensitive_label.py "
                "tests/cpu/conventions/test_test_conventions.py",
            ),
            ("gpu_residual_kernels", "b200x1", run_b200, "python tests/gpu/models/test_inkling2_block_residual.py"),
            (
                "gpu_flex_and_glu",
                "b200x1",
                run_b200,
                "python tests/gpu/models/test_inkling2_relative_flex.py && python tests/gpu/kernels/test_fused_glu.py",
            ),
            (
                "gpu_ep_etp_2gpu",
                "b200x2",
                run_b200x2,
                "torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_family_vs_reference.py "
                "--family inkling2_text && "
                "torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_family_vs_reference.py "
                "--family inkling2_text --expert-tp-size 2 && "
                "torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py && "
                "torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py "
                "--family inkling2_loop",
            ),
        ]
        handles_f: list[tuple[str, str, str, object | None, str]] = []
        for name, hw, fn, shard_cmd in shards:
            try:
                h = fn.spawn(
                    action="shell",
                    run_name=f"{resolved_run_name}_{name}",
                    **{**common, "cmd": shard_cmd, "return_log": True},
                )
                handles_f.append((name, hw, shard_cmd, h, ""))
            except Exception as exc:
                handles_f.append(
                    (name, hw, shard_cmd, None, _redact_text(f"Worker spawn error on shard {name}: {exc}"))
                )
        logs_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        any_failed = False
        for name, hw, shard_cmd, h, spawn_err in handles_f:
            log_file = logs_dir / f"{name}.log"
            if h is None:
                any_failed = True
                log_file.write_text(spawn_err + "\n")
                rows.append(
                    {
                        "shard": name,
                        "hardware": hw,
                        "status": "error",
                        "error": spawn_err,
                        "wall_s": 0.0,
                        "log_file": str(log_file.relative_to(out_root)),
                    }
                )
                continue
            try:
                res = h.get()
                wall_s = round(float(res.get("wall_s", 0.0)), 2)
                st = str(res.get("status", "failed"))
                if st != "ok":
                    any_failed = True
                log_gz = res.get("log_gz") or b""
                full_log = _redact_text(gzip.decompress(log_gz).decode("utf-8", errors="replace")) if log_gz else ""
                log_file.write_text(full_log)
                rows.append(
                    {
                        "shard": name,
                        "hardware": hw,
                        "status": st,
                        "returncode": res.get("returncode"),
                        "head_sha": res.get("head_sha", ""),
                        "delivery_mode": res.get("delivery_mode", delivery_mode),
                        "gpu": res.get("gpu", ""),
                        "modal_task_id": res.get("modal_task_id", ""),
                        "wall_s": wall_s,
                        "est_usd": round(wall_s / 3600.0 * _HOURLY_USD[hw], 4),
                        "cmd": shard_cmd,
                        "log_file": str(log_file.relative_to(out_root)),
                        "log_bytes": len(full_log.encode("utf-8")),
                        "summary_lines": res.get("summary_lines", []),
                    }
                )
            except Exception as exc:
                any_failed = True
                err_text = _redact_text(f"Worker transport/execution error on shard {name}: {exc}\n")
                log_file.write_text(err_text)
                rows.append(
                    {
                        "shard": name,
                        "hardware": hw,
                        "status": "error",
                        "error": _redact_text(str(exc)),
                        "wall_s": 0.0,
                        "log_file": str(log_file.relative_to(out_root)),
                    }
                )

        wall_total = round(time.monotonic() - t_start, 2)
        seq_sum = round(sum(r["wall_s"] for r in rows), 2)
        summary = {
            "status": "failed" if any_failed else "ok",
            "delivery_mode": delivery_mode,
            "image": HALO_IMAGE_TAG,
            "runner_sha256": runner_hash,
            "warm_cache_s": warm_res.get("wall_s", 0.0),
            "parallel_wall_s": wall_total,
            "sequential_sum_s": seq_sum,
            "speedup_vs_sequential": round(seq_sum / max(wall_total, 1e-6), 2),
            "est_total_usd": round(sum(float(r.get("est_usd", 0.0)) for r in rows), 3),
            "shards": rows,
        }
        dest.write_text(json.dumps(summary, indent=2) + "\n")
        _emit(json.dumps(summary, indent=2))
        _emit(f"Saved test fan-out summary to {dest} and full shard logs to {logs_dir}")
        if any_failed:
            raise SystemExit(1)
        return

    fn_map = {"cpu16": run_cpu16, "b200": run_b200, "b200x2": run_b200x2}
    subdir = _output_subdir(action, allow_cross_container_resume)
    dest_dir = out_root / resolved_run_name / subdir
    if dest_dir.exists() and not (resume or overwrite):
        raise FileExistsError(f"Output directory {dest_dir} already exists; pass --overwrite or --resume.")

    res = fn_map[resolved_hardware].remote(action=action, run_name=resolved_run_name, **common)
    tar_bytes = res.pop("tar", b"")
    if tar_bytes:
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(path=dest_dir, filter="data")
        _emit(f"Saved remote artifacts to {dest_dir}")
    _emit(json.dumps({k: v for k, v in res.items() if k != "report"}, indent=2))
    if res.get("status") == "diagnostic_ok":
        _emit("NOTE: diagnostic_ok (cross-container resume); saved under compare_diagnostic/, not valid for scoring.")
    if res.get("status") not in ("ok", "preview_complete", "diagnostic_ok"):
        raise SystemExit(1)
