"""Deterministic visual preprocessing, resolution budgeting, perceptual hashing, and
realistic vintage-scan / smartphone-camera augmentations for sheet music OMR.

Uses ONLY Pillow and NumPy (both pre-installed in Halo containers; zero extra dependencies).
"""

from __future__ import annotations

import io
import math
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Muse-Glimmer ViT-G/14: patch_size=14, merge_size=2 -> 28x28 px per <|patch|> token.
PATCH_MERGED_PX = 28
# Below ~512 px height, grand-staff 10-line geometry aliases inside 28 px merged patches.
MIN_SYSTEM_HEIGHT = 512
# Cap visual tokens <= 2,200 so visual + LMX text (<1,600) + framing (<200) always fits in max_length=4096.
MAX_VISUAL_TOKENS = 2200

AugmentMode = Literal["clean", "vintage_scan", "camera_photo"]


def estimate_visual_tokens(width: int, height: int, patch_px: int = PATCH_MERGED_PX) -> int:
    """Upper-bound estimate of Muse-Glimmer <|patch|> visual tokens for a (width, height) image."""
    w_tok = max(1, math.ceil(width / patch_px))
    h_tok = max(1, math.ceil(height / patch_px))
    return w_tok * h_tok


def preprocess_score_image(
    image: Image.Image,
    *,
    min_height: int = MIN_SYSTEM_HEIGHT,
    max_visual_tokens: int = MAX_VISUAL_TOKENS,
) -> Image.Image:
    """Deterministic resolution normalization for a single grand-staff system image.

    1. Convert to RGB.
    2. Upscale narrow systems with H < min_height up to H = min_height (preserving aspect ratio).
    3. Downscale uniformly if estimated visual tokens exceed max_visual_tokens, guaranteeing every
       system fits cleanly inside max_length=4096 without truncation errors in VLMDataCollator.
    """
    img = image.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")

    # Step 1: Upscale low-height systems so staff lines span >= 18 vertical merged patches.
    if h < min_height:
        scale = min_height / float(h)
        w = max(PATCH_MERGED_PX, int(round(w * scale)))
        h = min_height

    # Step 2: Cap total visual token budget while preserving aspect ratio.
    if estimate_visual_tokens(w, h) > max_visual_tokens:
        aspect = w / float(h)
        # Solve (h_t * w_t) <= max_visual_tokens with w_t ~= aspect * h_t
        target_h = math.sqrt(max_visual_tokens / max(aspect, 0.1)) * PATCH_MERGED_PX
        scale = target_h / float(h)
        w = max(PATCH_MERGED_PX, int(math.floor(w * scale)))
        h = max(PATCH_MERGED_PX, int(math.floor(h * scale)))
        while estimate_visual_tokens(w, h) > max_visual_tokens and w > PATCH_MERGED_PX and h > PATCH_MERGED_PX:
            w = max(PATCH_MERGED_PX, int(math.floor(w * 0.97)))
            h = max(PATCH_MERGED_PX, int(math.floor(h * 0.97)))

    if (w, h) != img.size:
        img = img.resize((w, h), resample=Image.Resampling.BICUBIC)
    return img


def dhash_image(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a deterministic 64-bit perceptual difference hash (16 hex chars) for leakage auditing."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:0{hash_size * hash_size // 4}x}"


def _find_perspective_coeffs(
    src_pts: list[tuple[float, float]], dst_pts: list[tuple[float, float]]
) -> tuple[float, ...]:
    """Solve 8-parameter projective transform mapping output (dst) -> input (src) for PIL PERSPECTIVE."""
    matrix = []
    rhs = []
    for (x_s, y_s), (x_d, y_d) in zip(src_pts, dst_pts, strict=True):
        matrix.append([x_d, y_d, 1.0, 0.0, 0.0, 0.0, -x_s * x_d, -x_s * y_d])
        matrix.append([0.0, 0.0, 0.0, x_d, y_d, 1.0, -y_s * x_d, -y_s * y_d])
        rhs.append(x_s)
        rhs.append(y_s)
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(c) for c in coeffs)


def _apply_lighting_and_paper(
    arr: np.ndarray,
    rng: np.random.Generator,
    *,
    paper_tint_strength: float,
    shading_strength: float,
    noise_sigma_range: tuple[float, float],
    speckle_prob: float,
) -> np.ndarray:
    """Apply smooth directional/vignette shading, warm/aged paper tint, grain, and scan speckle."""
    h, w, _ = arr.shape
    out = arr.astype(np.float32)

    # 1. Warm/aged paper tint & subtle white-balance shift
    r_mul = float(rng.uniform(1.0 - 0.05 * paper_tint_strength, 1.0))
    g_mul = float(rng.uniform(1.0 - 0.09 * paper_tint_strength, 1.0 - 0.01 * paper_tint_strength))
    b_mul = float(rng.uniform(1.0 - 0.16 * paper_tint_strength, 1.0 - 0.03 * paper_tint_strength))
    out[:, :, 0] *= r_mul
    out[:, :, 1] *= g_mul
    out[:, :, 2] *= b_mul

    # 2. Low-frequency uneven illumination (directional ramp + mild radial vignette)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    ramp = math.cos(angle) * xx + math.sin(angle) * yy
    ramp_amp = float(rng.uniform(-shading_strength, shading_strength))
    cx = float(rng.uniform(-0.4, 0.4))
    cy = float(rng.uniform(-0.4, 0.4))
    radial = ((xx - cx) ** 2 + (yy - cy) ** 2) * float(rng.uniform(0.0, shading_strength * 0.9))
    illum = np.clip(1.0 + ramp_amp * 0.5 * ramp - radial, 0.65, 1.12)
    out *= illum[:, :, None]

    # 3. Gaussian grain / sensor noise (float32 RNG = 2x faster, half RAM)
    sigma = float(rng.uniform(*noise_sigma_range))
    if sigma > 0.0:
        out += rng.standard_normal(size=out.shape, dtype=np.float32) * np.float32(sigma)

    # 4. Sparse dark/light dust speckles (vintage scan dust / photocopy noise)
    if speckle_prob > 0.0:
        mask = rng.random((h, w), dtype=np.float32) < np.float32(speckle_prob)
        if np.any(mask):
            dark = rng.random((h, w), dtype=np.float32) < np.float32(0.75)
            out[mask & dark] *= np.float32(rng.uniform(0.25, 0.65))
            out[mask & ~dark] = np.minimum(np.float32(255.0), out[mask & ~dark] + np.float32(45.0))

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), subsampling="4:2:0")
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def augment_score_image(
    image: Image.Image,
    rng: np.random.Generator,
    mode: AugmentMode = "vintage_scan",
) -> Image.Image:
    """Apply realistic deterministic vintage-scan or smartphone-camera degradations.

    Expects an already resolution-normalized RGB image from `preprocess_score_image`.
    """
    img = image.convert("RGB")
    if mode == "clean":
        return img

    w, h = img.size
    # Sample realistic off-white paper border color so rotation/warp borders look natural.
    bg = (
        int(rng.integers(232, 252)),
        int(rng.integers(226, 248)),
        int(rng.integers(212, 240)),
    )

    if mode == "vintage_scan":
        # Mild page skew
        angle = float(rng.uniform(-2.2, 2.2))
        if abs(angle) > 0.15:
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)

        # Slight ink contrast / brightness variance (faded vs heavy vintage ink)
        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.82, 1.18)))
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.92, 1.05)))

        # Optional mild scanner blur
        blur_r = float(rng.uniform(0.0, 0.85))
        if blur_r > 0.25:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

        arr = _apply_lighting_and_paper(
            np.asarray(img),
            rng,
            paper_tint_strength=1.0,
            shading_strength=0.14,
            noise_sigma_range=(2.0, 7.5),
            speckle_prob=float(rng.uniform(0.0002, 0.0015)),
        )
        img = Image.fromarray(arr, mode="RGB")
        if rng.random() < 0.85:
            img = _jpeg_roundtrip(img, int(rng.integers(68, 93)))
        return img

    if mode == "camera_photo":
        # Mild handheld perspective keystone warp (keep all notation inside frame via subtle inset)
        dx = float(rng.uniform(0.01, 0.032)) * w
        dy = float(rng.uniform(0.015, 0.045)) * h
        dst_corners = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        src_corners = [
            (float(rng.uniform(-dx * 0.5, dx)), float(rng.uniform(-dy * 0.5, dy))),
            (w - float(rng.uniform(-dx * 0.5, dx)), float(rng.uniform(-dy * 0.5, dy))),
            (w - float(rng.uniform(-dx * 0.5, dx)), h - float(rng.uniform(-dy * 0.5, dy))),
            (float(rng.uniform(-dx * 0.5, dx)), h - float(rng.uniform(-dy * 0.5, dy))),
        ]
        coeffs = _find_perspective_coeffs(src_corners, dst_corners)
        img = img.transform(
            (w, h),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=bg,
        )

        # Mild rotation
        angle = float(rng.uniform(-2.5, 2.5))
        if abs(angle) > 0.15:
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)

        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.75, 1.15)))
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.84, 1.06)))

        blur_r = float(rng.uniform(0.25, 1.05))
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

        arr = _apply_lighting_and_paper(
            np.asarray(img),
            rng,
            paper_tint_strength=1.35,
            shading_strength=0.25,
            noise_sigma_range=(3.0, 9.5),
            speckle_prob=float(rng.uniform(0.0001, 0.0006)),
        )
        img = Image.fromarray(arr, mode="RGB")
        img = _jpeg_roundtrip(img, int(rng.integers(58, 88)))
        return img

    raise ValueError(f"Unknown augment mode: {mode!r}")
