"""Isolated, verdict-independent scientific forensic visualization for A-PAT (Phase 2).

Consumes raw image bytes, decoded RGB imagery, and measured model crop scores only.
Never accesses global verdicts, calibration thresholds, or classification outcomes,
and never feeds back into authenticity, edit, or reliability classification scores.

All anomaly thresholds in this module (ELA/HF zone cutoffs and overlay outlier
gates) are unvalidated heuristic screening criteria, not calibrated pixel-level
manipulation probabilities or ground-truth tampering detectors.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_ZONE_COLS = ("A", "B", "C", "D")
_ZONE_ROWS = ("1", "2", "3", "4")
_ZONE_POS_MAP = {
    (0, 0): "Top-Left",      (0, 1): "Upper-Center-L", (0, 2): "Upper-Center-R", (0, 3): "Top-Right",
    (1, 0): "Upper-Left",    (1, 1): "Inner Upper-L",  (1, 2): "Inner Upper-R",  (1, 3): "Upper-Right",
    (2, 0): "Lower-Left",    (2, 1): "Inner Lower-L",  (2, 2): "Inner Lower-R",  (2, 3): "Lower-Right",
    (3, 0): "Bottom-Left",   (3, 1): "Bottom-Center-L",(3, 2): "Bottom-Center-R",(3, 3): "Bottom-Right",
}

# Fixed physical normalization bounds (avoid misleading per-image min-max/p99 stretch)
_ELA_FULL_SCALE = 22.0      # Mean RGB grayscale residual (out of 255) mapped to 1.0
_HF_FULL_SCALE = 16.0       # Mean 8-neighbor high-pass residual mapped to 1.0
_GRAD_FULL_SCALE = 28.0     # Mean directional luminance gradient mapped to 1.0
_MAX_VIZ_SIDE = 520
_MAX_DISP_SIDE = 760
_STRIP_MAX_NATIVE_ROWS = 512


def _load_mono_font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _encode_png_data_url(img: Image.Image, compress_level: int = 3) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compress_level)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_data_url(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _apply_ela_lut(norm_f32: np.ndarray) -> np.ndarray:
    """Neutral dark-indigo -> cyan -> amber palette for physical recompression residual magnitude."""
    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.04 + np.where(t < 0.45, t * 0.25, 0.11 + (t - 0.45) * 1.62), 0.0, 1.0)
    g = np.clip(0.06 + np.where(t < 0.55, t * 1.25, 0.69 + (t - 0.55) * 0.35), 0.0, 1.0)
    b = np.clip(0.14 + np.where(t < 0.45, t * 1.45, 0.79 - (t - 0.45) * 1.35), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _apply_residual_lut(norm_f32: np.ndarray) -> np.ndarray:
    """Neutral dark-slate -> teal -> light-cyan palette for high-frequency spatial energy."""
    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.05 + (t ** 1.35) * 0.55, 0.0, 1.0)
    g = np.clip(0.08 + t * 0.80, 0.0, 1.0)
    b = np.clip(0.15 + np.where(t < 0.55, t * 1.02, 0.56 + (t - 0.55) * 0.58), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _apply_neutral_amber_lut(norm_f32: np.ndarray) -> np.ndarray:
    """Neutral amber-violet outlier palette (avoids deceptive red=AI / green=real color semantics)."""
    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.85 + 0.15 * t, 0.0, 1.0)
    g = np.clip(0.68 - 0.34 * t, 0.0, 1.0)
    b = np.clip(0.22 + 0.32 * t, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _apply_detail_lut(norm_f32: np.ndarray) -> np.ndarray:
    """Neutral slate -> seafoam palette for local spatial edge & texture energy."""
    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.10 + t * 0.22, 0.0, 1.0)
    g = np.clip(0.28 + t * 0.60, 0.0, 1.0)
    b = np.clip(0.38 + t * 0.48, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _draw_zone_grid(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    font,
    line_alpha: int = 44,
) -> None:
    line_col = (237, 242, 255, line_alpha)
    for k in range(1, 4):
        xk = (k * w) // 4
        yk = (k * h) // 4
        draw.line([(xk, 0), (xk, h - 1)], fill=line_col, width=1)
        draw.line([(0, yk), (w - 1, yk)], fill=line_col, width=1)

    if (w // 4) >= 26 and h >= 36:
        for c in range(4):
            cx = (c * w) // 4 + 6
            _draw_pill(draw, cx, 6, _ZONE_COLS[c], font, (7, 19, 51, 165), (203, 213, 225, 220))
    if (h // 4) >= 22 and w >= 56:
        for r in range(1, 4):
            ry = (r * h) // 4 + 6
            _draw_pill(draw, 6, ry, _ZONE_ROWS[r], font, (7, 19, 51, 165), (203, 213, 225, 220))


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font,
    fill_bg: tuple[int, int, int, int],
    fill_fg: tuple[int, int, int, int],
    pad_x: int = 5,
    pad_y: int = 2,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    draw.rectangle([(x, y), (x + tw + 2 * pad_x, y + th + 2 * pad_y)], fill=fill_bg)
    draw.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, fill=fill_fg, font=font)


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
    arm: int = 16,
    width: int = 2,
) -> None:
    a = min(arm, max(6, (x1 - x0) // 3), max(6, (y1 - y0) // 3))
    pts = [
        [(x0, y0 + a), (x0, y0), (x0 + a, y0)],
        [(x1 - a, y0), (x1, y0), (x1, y0 + a)],
        [(x0, y1 - a), (x0, y1), (x0 + a, y1)],
        [(x1 - a, y1), (x1, y1), (x1, y1 - a)],
    ]
    for seg in pts:
        draw.line(seg, fill=color, width=width)


def _inspect_source_encoding(image_bytes: bytes) -> dict[str, Any]:
    """Read actual container format and JPEG metadata from original encoded bytes."""
    info = {
        "source_format": "UNKNOWN",
        "is_jpeg": False,
        "has_quantization_table": False,
    }
    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            fmt = (src.format or "UNKNOWN").upper()
            info["source_format"] = fmt
            info["is_jpeg"] = fmt in {"JPEG", "JPG"}
            if info["is_jpeg"]:
                info["has_quantization_table"] = bool(getattr(src, "quantization", None))
    except Exception:
        pass
    return info


def _compute_native_fft(rgb_img: Image.Image) -> dict[str, Any]:
    """Compute centered 2D logarithmic FFT magnitude strictly on a 1:1 central window (<=512px)."""
    w, h = rgb_img.size
    side = min(w, h, 512)
    cx0 = (w - side) // 2
    cy0 = (h - side) // 2
    crop = rgb_img.crop((cx0, cy0, cx0 + side, cy0 + side)).convert("L")
    gray = np.asarray(crop, dtype=np.float32)
    gray = gray - float(gray.mean())

    win = np.outer(np.hanning(side), np.hanning(side)).astype(np.float32)
    fft_s = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.log1p(np.abs(fft_s))
    p_low = float(np.percentile(mag, 5.0))
    p_hi = float(np.percentile(mag, 99.95))
    fft_norm = np.clip((mag - p_low) / max(1.0, p_hi - p_low), 0.0, 1.0).astype(np.float32)

    power = np.abs(fft_s) ** 2
    yy, xx = np.ogrid[:side, :side]
    c = side // 2
    dist = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    hf_ratio = float(power[dist > 0.35 * 0.5 * side].sum()) / (float(power.sum()) + 1e-8)

    off_axis = (
        (dist > 0.35 * 0.5 * side)
        & (np.abs(yy - c) > max(6, side // 24))
        & (np.abs(xx - c) > max(6, side // 24))
    )
    outer_vals = fft_norm[off_axis]
    outer_spike = float(np.percentile(outer_vals, 99.85) - np.median(outer_vals)) if outer_vals.size > 16 else 0.0
    coverage_pct = round((100.0 * side * side) / float(max(1, w * h)), 2)

    return {
        "fft_norm": fft_norm,
        "fft_window_px": side,
        "fft_is_1x1_crop": (side < w or side < h),
        "fft_scope": "central_window_1x1",
        "coverage_pct": coverage_pct,
        "hf_energy_ratio": round(hf_ratio, 4),
        "outer_spike": round(outer_spike, 3),
    }


def _extract_measured_crops(model_scores: list[dict[str, Any]], width: int, height: int) -> dict[str, Any]:
    """Return ONLY actually evaluated regional crop scores without interpolating a 4x4 grid."""
    regions: list[dict[str, Any]] = []
    for entry in model_scores or []:
        views = entry.get("views") or {}
        model_name = str(entry.get("model", "model")).split("/")[-1]
        if "left_square" in views and "right_square" in views:
            min_frac_w = min(1.0, height / max(1.0, float(width)))
            regions.append({"model": model_name, "crop": "left_square", "box": [0.0, 0.0, round(min_frac_w, 3), 1.0], "ai_prob": float(views["left_square"])})
            regions.append({"model": model_name, "crop": "right_square", "box": [round(1.0 - min_frac_w, 3), 0.0, 1.0, 1.0], "ai_prob": float(views["right_square"])})
        if "top_square" in views and "bottom_square" in views:
            min_frac_h = min(1.0, width / max(1.0, float(height)))
            regions.append({"model": model_name, "crop": "top_square", "box": [0.0, 0.0, 1.0, round(min_frac_h, 3)], "ai_prob": float(views["top_square"])})
            regions.append({"model": model_name, "crop": "bottom_square", "box": [0.0, round(1.0 - min_frac_h, 3), 1.0, 1.0], "ai_prob": float(views["bottom_square"])})
        if "onnx_region_a" in views and "onnx_region_b" in views:
            if width >= height:
                regions.append({"model": model_name, "crop": "left_65pct", "box": [0.0, 0.0, 0.65, 1.0], "ai_prob": float(views["onnx_region_a"])})
                regions.append({"model": model_name, "crop": "right_65pct", "box": [0.35, 0.0, 1.0, 1.0], "ai_prob": float(views["onnx_region_b"])})
            else:
                regions.append({"model": model_name, "crop": "top_65pct", "box": [0.0, 0.0, 1.0, 0.65], "ai_prob": float(views["onnx_region_a"])})
                regions.append({"model": model_name, "crop": "bottom_65pct", "box": [0.0, 0.35, 1.0, 1.0], "ai_prob": float(views["onnx_region_b"])})

    return {
        "has_regional_crops": len(regions) >= 2,
        "coverage": "overlapping_regional_crops" if len(regions) >= 2 else "global_or_center_crop_only",
        "regions": regions,
    }


def compute_viz_evidence(
    image_bytes: bytes,
    rgb_img: Image.Image,
    *,
    forensic_base: dict[str, Any] | None = None,
    model_scores: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute bounded-memory, native-aligned forensic maps without using global verdicts."""
    w, h = rgb_img.size
    if min(w, h) < 32:
        return {}

    src_info = _inspect_source_encoding(image_bytes)
    # Preserve exact native aspect ratio without minimum-dimension stretching
    if w >= h:
        disp_w = min(w, _MAX_VIZ_SIDE)
        disp_h = max(1, min(h, int(round(disp_w * (h / float(w))))))
    else:
        disp_h = min(h, _MAX_VIZ_SIDE)
        disp_w = max(1, min(w, int(round(disp_h * (w / float(h))))))

    # Grid edges aligned to native coordinates so strip pooling never misses or double-counts pixels
    y_edges = np.linspace(0, h, disp_h + 1, dtype=np.int32)
    x_edges = np.linspace(0, w, disp_w + 1, dtype=np.int32)
    x_counts = (x_edges[1:] - x_edges[:-1]).astype(np.float32)

    ela_map = np.zeros((disp_h, disp_w), dtype=np.float32)
    hf_map = np.zeros((disp_h, disp_w), dtype=np.float32)
    grad_map = np.zeros((disp_h, disp_w), dtype=np.float32)
    luma_map = np.zeros((disp_h, disp_w), dtype=np.float32)

    # Native 4x4 zone accumulators computed directly from full-resolution strips
    z_y_edges = [((r * h) // 4, ((r + 1) * h) // 4) for r in range(4)]
    z_x_edges = [((c * w) // 4, ((c + 1) * w) // 4) for c in range(4)]
    z_px = np.zeros((4, 4), dtype=np.int64)
    z_ela_sum = np.zeros((4, 4), dtype=np.float64)
    z_hf_sum = np.zeros((4, 4), dtype=np.float64)
    z_grad_sum = np.zeros((4, 4), dtype=np.float64)
    z_luma_sum = np.zeros((4, 4), dtype=np.float64)
    z_flat_px = np.zeros((4, 4), dtype=np.int64)
    z_flat_hf_sum = np.zeros((4, 4), dtype=np.float64)
    z_flat_hf_sq = np.zeros((4, 4), dtype=np.float64)

    total_ela_sum = 0.0
    total_hf_sum = 0.0
    total_flat_px = 0
    total_flat_hf_sum = 0.0
    total_flat_hf_sq = 0.0
    total_edge_px = 0
    total_px = w * h

    # Controlled native-resolution JPEG Q=90 (4:4:4 subsampling=0 avoids chroma staircase false positives)
    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=90, optimize=False, subsampling=0)
    buf.seek(0)

    batch_rows = max(4, min(disp_h, int(_STRIP_MAX_NATIVE_ROWS * disp_h / max(1, h))))
    with Image.open(buf) as resaved_raw:
        resaved = resaved_raw.convert("RGB")
        for r0 in range(0, disp_h, batch_rows):
            r1 = min(disp_h, r0 + batch_rows)
            y0 = int(y_edges[r0])
            y1 = int(y_edges[r1])
            if y1 <= y0:
                continue

            # Native ELA residual on exact JPEG grid without prior downsampling
            orig_strip = np.asarray(rgb_img.crop((0, y0, w, y1)), dtype=np.int16)
            resv_strip = np.asarray(resaved.crop((0, y0, w, y1)), dtype=np.int16)
            ela_strip = np.abs(orig_strip - resv_strip).mean(axis=2, dtype=np.float32)

            # Pad 1 native row above & below for seamless 3x3 high-pass and gradient computation
            py0 = max(0, y0 - 1)
            py1 = min(h, y1 + 1)
            if py0 == y0 and py1 == y1:
                rgb_pad = orig_strip
            else:
                rgb_pad = np.asarray(rgb_img.crop((0, py0, w, py1)), dtype=np.int16)

            luma_pad = (
                0.299 * rgb_pad[:, :, 0].astype(np.float32)
                + 0.587 * rgb_pad[:, :, 1].astype(np.float32)
                + 0.114 * rgb_pad[:, :, 2].astype(np.float32)
            )
            pad_top = y0 - py0
            luma_strip = luma_pad[pad_top:pad_top + (y1 - y0), :]

            # 8-neighbor discrete high-pass residual & central-difference edge gradient on native pixels
            lp = np.pad(luma_pad, ((1 if py0 == 0 else 0, 1 if py1 == h else 0), (1, 1)), mode="edge")
            center_r0 = 1 if py0 == 0 else pad_top
            center_r1 = center_r0 + (y1 - y0)

            win_sum = (
                lp[center_r0 - 1:center_r1 - 1, 0:w]
                + lp[center_r0 - 1:center_r1 - 1, 1:w + 1]
                + lp[center_r0 - 1:center_r1 - 1, 2:w + 2]
                + lp[center_r0:center_r1, 0:w]
                + lp[center_r0:center_r1, 2:w + 2]
                + lp[center_r0 + 1:center_r1 + 1, 0:w]
                + lp[center_r0 + 1:center_r1 + 1, 1:w + 1]
                + lp[center_r0 + 1:center_r1 + 1, 2:w + 2]
            )
            center_vals = lp[center_r0:center_r1, 1:w + 1]
            hp_strip = np.abs(center_vals - (win_sum / 8.0))
            gx_strip = 0.5 * np.abs(lp[center_r0:center_r1, 2:w + 2] - lp[center_r0:center_r1, 0:w])
            gy_strip = 0.5 * np.abs(lp[center_r0 + 1:center_r1 + 1, 1:w + 1] - lp[center_r0 - 1:center_r1 - 1, 1:w + 1])
            grad_strip = gx_strip + gy_strip

            total_ela_sum += float(ela_strip.sum())
            total_hf_sum += float(hp_strip.sum())
            flat_mask = grad_strip < 8.0
            edge_cnt = int((grad_strip >= 10.0).sum())
            total_edge_px += edge_cnt
            flat_cnt = int(flat_mask.sum())
            if flat_cnt > 0:
                f_vals = hp_strip[flat_mask]
                total_flat_px += flat_cnt
                total_flat_hf_sum += float(f_vals.sum())
                total_flat_hf_sq += float((f_vals * f_vals).sum())

            # Accumulate exact native 4x4 zones intersecting [y0, y1)
            for zr in range(4):
                zy0, zy1 = z_y_edges[zr]
                oy0, oy1 = max(y0, zy0), min(y1, zy1)
                if oy1 <= oy0:
                    continue
                sy0, sy1 = oy0 - y0, oy1 - y0
                for zc in range(4):
                    zx0, zx1 = z_x_edges[zc]
                    cnt = (oy1 - oy0) * (zx1 - zx0)
                    if cnt <= 0:
                        continue
                    z_px[zr, zc] += cnt
                    z_ela_sum[zr, zc] += float(ela_strip[sy0:sy1, zx0:zx1].sum())
                    z_hf_sum[zr, zc] += float(hp_strip[sy0:sy1, zx0:zx1].sum())
                    z_grad_sum[zr, zc] += float(grad_strip[sy0:sy1, zx0:zx1].sum())
                    z_luma_sum[zr, zc] += float(luma_strip[sy0:sy1, zx0:zx1].sum())
                    fm_z = flat_mask[sy0:sy1, zx0:zx1]
                    z_fc = int(fm_z.sum())
                    if z_fc > 0:
                        fv = hp_strip[sy0:sy1, zx0:zx1][fm_z]
                        z_flat_px[zr, zc] += z_fc
                        z_flat_hf_sum[zr, zc] += float(fv.sum())
                        z_flat_hf_sq[zr, zc] += float((fv * fv).sum())

            # Bin strip into display resolution [r0:r1, :] using exact native row/col boundaries
            local_y_edges = y_edges[r0:r1] - y0
            y_counts = (y_edges[r0 + 1:r1 + 1] - y_edges[r0:r1]).astype(np.float32)[:, None]
            cell_area = y_counts * x_counts[None, :]
            for src_arr, dst_arr in (
                (ela_strip, ela_map),
                (hp_strip, hf_map),
                (grad_strip, grad_map),
                (luma_strip, luma_map),
            ):
                x_sum = np.add.reduceat(src_arr, x_edges[:-1], axis=1)
                xy_sum = np.add.reduceat(x_sum, local_y_edges, axis=0)
                dst_arr[r0:r1, :] = xy_sum / cell_area

    flat_std = 0.0
    if total_flat_px > 0:
        f_mean = total_flat_hf_sum / total_flat_px
        flat_std = float(np.sqrt(max(0.0, (total_flat_hf_sq / total_flat_px) - (f_mean * f_mean))))

    zone_blocks: list[dict[str, Any]] = []
    for r in range(4):
        for c in range(4):
            px_cnt = max(1, int(z_px[r, c]))
            z_ela = float(z_ela_sum[r, c] / px_cnt)
            z_hf = float(z_hf_sum[r, c] / px_cnt)
            z_grad = float(z_grad_sum[r, c] / px_cnt)
            z_luma = float(z_luma_sum[r, c] / px_cnt)
            z_fc = int(z_flat_px[r, c])
            z_flat_std = 0.0
            if z_fc > 0:
                zm = z_flat_hf_sum[r, c] / z_fc
                z_flat_std = float(np.sqrt(max(0.0, (z_flat_hf_sq[r, c] / z_fc) - zm * zm)))
            zone_blocks.append({
                "id": f"{_ZONE_COLS[c]}{_ZONE_ROWS[r]}",
                "r": r,
                "c": c,
                "pos": _ZONE_POS_MAP[(r, c)],
                "ela": round(z_ela, 2),
                "noise": round(z_hf, 2),       # Alias kept for frontend grid hover compatibility
                "hf_residual": round(z_hf, 2),
                "flat_residual_std": round(z_flat_std, 2),
                "grad": round(z_grad, 1),
                "luma": round(z_luma, 1),
                "textured": bool(z_grad >= 4.5 and 18.0 <= z_luma <= 240.0),
                "edge_ela": z_ela / (1.0 + 0.045 * z_grad),
            })

    tex_zones = [z for z in zone_blocks if z["textured"]]
    ref_pool = tex_zones if len(tex_zones) >= 4 else zone_blocks
    med_ela = float(np.median([z["ela"] for z in zone_blocks])) if zone_blocks else 0.0
    med_edge_ela = float(np.median([z["edge_ela"] for z in ref_pool])) if ref_pool else 0.5
    med_tex_hf = float(np.median([z["hf_residual"] for z in tex_zones])) if tex_zones else float(np.median([z["hf_residual"] for z in zone_blocks]))

    for z in zone_blocks:
        z["ela_rel"] = round(z["ela"] / max(0.35, med_ela), 2)
        z["ela_excess"] = round(z["edge_ela"] / max(0.25, med_edge_ela), 2)
        smooth_def = (
            max(0.0, (med_tex_hf - z["hf_residual"]) / max(1.0, med_tex_hf))
            if (z["textured"] and med_tex_hf > 0.5)
            else 0.0
        )
        z["smooth_deficit"] = round(smooth_def, 3)

    fft_data = _compute_native_fft(rgb_img)

    return {
        "enhanced": True,
        "width": w,
        "height": h,
        "disp_w": disp_w,
        "disp_h": disp_h,
        "source_format": src_info["source_format"],
        "is_jpeg": src_info["is_jpeg"],
        "has_quantization_table": src_info["has_quantization_table"],
        "ela_map": ela_map,
        "hf_map": hf_map,
        "grad_map": grad_map,
        "luma_map": luma_map,
        "fft_norm": fft_data["fft_norm"],
        "fft_meta": {
            "window_px": fft_data["fft_window_px"],
            "is_1x1_crop": fft_data["fft_is_1x1_crop"],
            "analysis_scope": fft_data["fft_scope"],
            "coverage_pct": fft_data["coverage_pct"],
            "hf_energy_ratio": fft_data["hf_energy_ratio"],
            "outer_spike": fft_data["outer_spike"],
        },
        "native_summary": {
            "mean_ela": round(total_ela_sum / max(1, total_px), 3),
            "ela_ratio": round(max(z["ela"] for z in zone_blocks) / (med_ela + 0.35), 2) if zone_blocks else 1.0,
            "mean_hf_residual": round(total_hf_sum / max(1, total_px), 3),
            "flat_residual_std": round(flat_std, 3),
            "edge_fraction": round(total_edge_px / max(1, total_px), 4),
            "med_tex_hf": round(med_tex_hf, 3),
        },
        "zone_blocks": zone_blocks,
    }


def build_unbiased_heatmap_analysis(
    viz_base: dict[str, Any],
    model_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize strictly measured pixel residuals and actual crop scores with zero verdict input."""
    if not viz_base:
        return {}

    w = int(viz_base["width"])
    h = int(viz_base["height"])
    zone_blocks = viz_base.get("zone_blocks") or []
    is_jpeg = bool(viz_base.get("is_jpeg"))
    src_fmt = str(viz_base.get("source_format", "UNKNOWN"))
    nat = viz_base.get("native_summary") or {}
    fft_meta = viz_base.get("fft_meta") or {}

    crop_evidence = _extract_measured_crops(model_scores, w, h)
    regional_vals = [float(r["ai_prob"]) for r in crop_evidence["regions"]]
    crop_spread = (max(regional_vals) - min(regional_vals)) if len(regional_vals) >= 2 else 0.0

    # Unvalidated heuristic zone anomaly screening cutoffs (verdict-independent; not calibrated tampering masks)
    enriched_blocks: list[dict[str, Any]] = []
    for z in zone_blocks:
        # Unvalidated heuristic ELA screen: requires true JPEG container + residual above baseline
        ela_comp = (
            min(1.0, max(0.0, (z["ela_excess"] - 1.55) / 1.15))
            if (is_jpeg and z["ela"] >= 3.5)
            else 0.0
        )
        # Unvalidated heuristic HF drop screen within textured regions only
        hf_drop_comp = (
            min(1.0, max(0.0, (z["smooth_deficit"] - 0.35) / 0.50))
            if (z["textured"] and nat.get("med_tex_hf", 0.0) >= 2.0)
            else 0.0
        )
        combined = min(1.0, max(ela_comp, 0.75 * ela_comp + 0.55 * hf_drop_comp))

        reasons: list[str] = []
        if ela_comp >= 0.35:
            reasons.append(f"JPEG ELA +{z['ela_rel']:.1f}x ({z['ela']:.1f} gray lvl)")
        if hf_drop_comp >= 0.35:
            reasons.append(f"Lower HF residual (-{int(round(z['smooth_deficit'] * 100))}%)")

        enriched_blocks.append({
            "id": z["id"],
            "r": z["r"],
            "c": z["c"],
            "pos": z["pos"],
            "ela": z["ela"],
            "ela_rel": z["ela_rel"],
            "ela_excess": z["ela_excess"],
            "noise": z["noise"],
            "hf_residual": z["hf_residual"],
            "flat_residual_std": z["flat_residual_std"],
            "grad": z["grad"],
            "textured": z["textured"],
            "smooth_deficit_pct": int(round(z["smooth_deficit"] * 100)),
            "anomaly": round(combined, 3),
            "reason": "; ".join(reasons) if reasons else "Within normal image variance",
        })

    # Honest suspect zones: empty list if nothing passes unvalidated heuristic screening cutoff (no forced hotspots!)
    suspect_zones: list[dict[str, Any]] = []
    for b in sorted(enriched_blocks, key=lambda x: x["anomaly"], reverse=True):
        if len(suspect_zones) >= 3:
            break
        if b["anomaly"] >= 0.40:
            suspect_zones.append({
                "id": b["id"],
                "r": b["r"],
                "c": b["c"],
                "pos": b["pos"],
                "anomaly": b["anomaly"],
                "reason": b["reason"],
            })

    peak_ela_zone = max(enriched_blocks, key=lambda b: b["ela"], default=None)
    tex_enriched = [b for b in enriched_blocks if b["textured"]] or enriched_blocks
    smoothest_zone = min(tex_enriched, key=lambda b: b["hf_residual"], default=None)
    highest_hf_zone = max(enriched_blocks, key=lambda b: b["hf_residual"], default=None)

    hf_ratio = float(fft_meta.get("hf_energy_ratio", 0.0))
    outer_spike = float(fft_meta.get("outer_spike", 0.0))
    if outer_spike >= 0.30:
        fft_status = "PERIODIC SPIKE"
    elif hf_ratio < 0.020:
        fft_status = "LOW HF ENERGY"
    else:
        fft_status = "CONTINUOUS SPECTRUM"

    ela_ratio = float(nat.get("ela_ratio", 1.0))
    return {
        "schema": "phase2_unbiased_v1",
        "verdict_independent": True,
        "threshold_calibration": "unvalidated_heuristic",
        "threshold_disclaimer": (
            "Numeric anomaly cutoffs (ELA >= 3.5 gray lvl, 1.55x edge-adjusted ratio, "
            "0.35 HF deficit, 0.40 composite index) are unvalidated heuristics, not "
            "calibrated pixel-level tampering or AI probabilities."
        ),
        "source_format": src_fmt,
        "ela_validity": "jpeg_recompression" if is_jpeg else "non_jpeg_limited",
        "ela_limitation_note": (
            "JPEG source inspected against controlled Q=90 recompression."
            if is_jpeg
            else f"Input stream is {src_fmt} (non-JPEG); Q=90 recompression highlights sharp edges from first-time JPEG quantization rather than prior splice history."
        ),
        "mode": "measured_anomalies" if suspect_zones else "neutral_no_strong_outliers",
        "is_clean_human": False,  # Deprecated verdict-coupled field kept neutral
        "blocks": enriched_blocks,
        "crop_ai_grid": None,  # Do NOT extrapolate/fabricate a 4x4 neural grid
        "measured_crops": crop_evidence,
        "native_summary": nat,
        "peak_ela_zone": {
            "id": peak_ela_zone["id"],
            "r": peak_ela_zone["r"],
            "c": peak_ela_zone["c"],
            "pos": peak_ela_zone["pos"],
            "ela": peak_ela_zone["ela"],
            "ela_rel": peak_ela_zone["ela_rel"],
        } if peak_ela_zone else None,
        "smoothest_zone": {
            "id": smoothest_zone["id"],
            "r": smoothest_zone["r"],
            "c": smoothest_zone["c"],
            "pos": smoothest_zone["pos"],
            "noise": smoothest_zone["hf_residual"],
            "deficit_pct": smoothest_zone["smooth_deficit_pct"],
        } if smoothest_zone else None,
        "highest_grain_zone": {
            "id": highest_hf_zone["id"],
            "r": highest_hf_zone["r"],
            "c": highest_hf_zone["c"],
            "pos": highest_hf_zone["pos"],
            "noise": highest_hf_zone["hf_residual"],
        } if highest_hf_zone else None,
        "suspect_zones": suspect_zones,
        "regional_bias": {
            "summary": (
                f"Measured crop divergence spread: {crop_spread * 100:.0f}%"
                if crop_evidence["has_regional_crops"]
                else "Single global/center crop evaluated (no spatial model split)"
            ),
            "crop_spread": round(crop_spread, 4),
        },
        "fft_summary": {
            "hf_pct": round(hf_ratio * 100.0, 2),
            "status": fft_status,
            "outer_spike": round(outer_spike, 3),
            "window_px": int(fft_meta.get("window_px", 0)),
            "is_1x1_crop": bool(fft_meta.get("is_1x1_crop", False)),
            "analysis_scope": str(fft_meta.get("analysis_scope", "central_window_1x1")),
            "frame_coverage_pct": float(fft_meta.get("coverage_pct", 100.0)),
        },
        "ela_summary": {
            "source_format": src_fmt,
            "is_jpeg": is_jpeg,
            "mean_ela": float(nat.get("mean_ela", 0.0)),
            "ela_ratio": ela_ratio,
        },
    }


def _render_genuine_fft_spectrum(viz_base: dict[str, Any]) -> Image.Image:
    """Render genuine centered 2D logarithmic Fourier spectrum on a 1:1 central window."""
    fft_norm = viz_base["fft_norm"]
    fft_meta = viz_base.get("fft_meta") or {}
    hf_ratio = float(fft_meta.get("hf_energy_ratio", 0.0))
    outer_spike = float(fft_meta.get("outer_spike", 0.0))
    win_px = int(fft_meta.get("window_px", fft_norm.shape[0]))
    is_crop = bool(fft_meta.get("is_1x1_crop", False))
    cov_pct = float(fft_meta.get("coverage_pct", 100.0))

    side = 520
    lut_rgb = (_apply_ela_lut(fft_norm) * 255.0).astype(np.uint8)
    canvas = Image.fromarray(lut_rgb, mode="RGB").resize((side, side), Image.Resampling.BICUBIC).convert("RGBA")
    overlay = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    c = side // 2
    hf_radius = int(0.35 * 0.5 * side)

    draw.line([(c, 18), (c, side - 18)], fill=(237, 242, 255, 64), width=1)
    draw.line([(18, c), (side - 18, c)], fill=(237, 242, 255, 64), width=1)
    draw.ellipse(
        [(c - hf_radius, c - hf_radius), (c + hf_radius, c + hf_radius)],
        outline=(251, 191, 36, 195),
        width=2,
    )

    font_sm = _load_mono_font(11)
    font_xs = _load_mono_font(10)

    if outer_spike >= 0.30:
        status_label, status_col = "PERIODIC SPIKE", (251, 146, 60, 250)
    elif hf_ratio < 0.020:
        status_label, status_col = "LOW HF POWER", (251, 191, 36, 250)
    else:
        status_label, status_col = "CONTINUOUS", (148, 226, 213, 250)

    scope_tag = f"CENTER {win_px}px ({cov_pct:.0f}%)" if is_crop else f"CENTER {win_px}px"
    top_title = f"CENTRAL-WINDOW 2D FFT ({scope_tag}) | HF: {hf_ratio * 100:.2f}%"
    draw.rectangle([(10, 10), (side - 10, 38)], fill=(7, 19, 51, 225), outline=(255, 255, 255, 60))
    draw.text((16, 18), top_title, fill=(237, 242, 255, 250), font=font_sm)
    st_box = draw.textbbox((0, 0), status_label, font=font_xs)
    st_w = st_box[2] - st_box[0]
    draw.text((side - 16 - st_w, 19), status_label, fill=status_col, font=font_xs)

    draw.rectangle([(c - 64, c - hf_radius - 22), (c + 64, c - hf_radius - 4)], fill=(7, 19, 51, 220))
    draw.text((c - 54, c - hf_radius - 19), "0.35 HF CUTOFF", fill=(251, 191, 36, 250), font=font_xs)

    foot_txt = (
        "CENTRAL CROP ONLY (PERIMETER EXCLUDED) | NON-SPATIAL FREQ AXES"
        if is_crop
        else "CENTRAL SQUARE WINDOW | NON-SPATIAL FREQ AXES | DC:CENTER"
    )
    draw.rectangle([(10, side - 34), (side - 10, side - 10)], fill=(7, 19, 51, 225), outline=(255, 255, 255, 48))
    draw.text((16, side - 27), foot_txt, fill=(226, 232, 240, 245), font=font_xs)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def render_unbiased_heatmaps(
    viz_base: dict[str, Any],
    model_scores: list[dict[str, Any]],
    *,
    ela_gain: float = 1.0,
) -> dict[str, str]:
    """Render separated, verdict-independent forensic outputs: overlay, ela, noise, fft, spatial_detail.

    ela_gain (>=1.0, capped at 8.0) is strictly display-only contrast amplification on the
    rendered ELA colormap; it never modifies numeric measurements or anomaly thresholds.
    """
    if not viz_base:
        return {}

    orig_w = int(viz_base["width"])
    orig_h = int(viz_base["height"])
    ela_map = viz_base["ela_map"]
    hf_map = viz_base["hf_map"]
    grad_map = viz_base["grad_map"]
    luma_map = viz_base["luma_map"]
    is_jpeg = bool(viz_base.get("is_jpeg"))
    nat = viz_base.get("native_summary") or {}
    analysis = build_unbiased_heatmap_analysis(viz_base, model_scores)
    suspect_zones = analysis.get("suspect_zones") or []
    safe_ela_gain = min(8.0, max(1.0, float(ela_gain)))

    # Preserve exact native aspect ratio (do not clamp narrow/tall side up to 240 px)
    if orig_w >= orig_h:
        disp_w = _MAX_DISP_SIDE
        disp_h = max(1, int(round(_MAX_DISP_SIDE * (orig_h / float(orig_w)))))
    else:
        disp_h = _MAX_DISP_SIDE
        disp_w = max(1, int(round(_MAX_DISP_SIDE * (orig_w / float(orig_h)))))
    font_xs = _load_mono_font(11)

    # 1) ELA (Native-Aligned Recompression Residual with fixed physical scale + optional display-only gain)
    ela_norm = np.clip(ela_map / _ELA_FULL_SCALE, 0.0, 1.0)
    ela_disp_norm = np.clip((ela_map * safe_ela_gain) / _ELA_FULL_SCALE, 0.0, 1.0)
    ela_base = Image.fromarray((_apply_ela_lut(ela_disp_norm) * 255.0).astype(np.uint8), mode="RGB").resize(
        (disp_w, disp_h), Image.Resampling.BICUBIC
    ).convert("RGBA")
    ela_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    ela_draw = ImageDraw.Draw(ela_hud)
    _draw_zone_grid(ela_draw, disp_w, disp_h, font_xs, line_alpha=44)
    pk_ela = analysis.get("peak_ela_zone")
    if is_jpeg and pk_ela and float(nat.get("ela_ratio", 1.0)) >= 2.2 and float(pk_ela["ela"]) >= 3.5:
        x0, x1 = (pk_ela["c"] * disp_w) // 4, ((pk_ela["c"] + 1) * disp_w) // 4 - 1
        y0, y1 = (pk_ela["r"] * disp_h) // 4, ((pk_ela["r"] + 1) * disp_h) // 4 - 1
        if (x1 - x0) >= 16 and (y1 - y0) >= 16:
            _draw_corner_brackets(ela_draw, x0 + 3, y0 + 3, x1 - 3, y1 - 3, (251, 191, 36, 235), arm=18, width=2)
    src_fmt = str(viz_base.get("source_format", "UNKNOWN"))
    if disp_w >= 260 and disp_h >= 90:
        ela_badges: list[str] = []
        if not is_jpeg:
            ela_badges.append(f"NON-JPEG ({src_fmt}) | LIMITED ELA")
        if safe_ela_gain > 1.0:
            ela_badges.append(f"DISPLAY {safe_ela_gain:g}x ONLY")
        if ela_badges:
            badge_txt = "  |  ".join(ela_badges)
            bb = ela_draw.textbbox((0, 0), badge_txt, font=font_xs)
            bw = bb[2] - bb[0]
            bh = bb[3] - bb[1]
            _draw_pill(
                ela_draw,
                max(8, disp_w - bw - 18),
                max(8, disp_h - bh - 14),
                badge_txt,
                font_xs,
                (7, 19, 51, 210),
                (251, 191, 36, 245) if not is_jpeg else (148, 226, 213, 245),
            )
    ela_img = Image.alpha_composite(ela_base, ela_hud).convert("RGB")

    # 2) High-Frequency Residual (Fixed physical scale; edges + texture + noise)
    hf_norm = np.clip(hf_map / _HF_FULL_SCALE, 0.0, 1.0)
    hf_base = Image.fromarray((_apply_residual_lut(hf_norm) * 255.0).astype(np.uint8), mode="RGB").resize(
        (disp_w, disp_h), Image.Resampling.BICUBIC
    ).convert("RGBA")
    hf_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    hf_draw = ImageDraw.Draw(hf_hud)
    _draw_zone_grid(hf_draw, disp_w, disp_h, font_xs, line_alpha=44)
    noise_img = Image.alpha_composite(hf_base, hf_hud).convert("RGB")

    # 3) Spatial Detail (Edge + micro-texture spatial layout, decoupled from FFT)
    grad_norm = np.clip(grad_map / _GRAD_FULL_SCALE, 0.0, 1.0)
    detail_energy = np.clip(0.55 * hf_norm + 0.45 * grad_norm, 0.0, 1.0)
    detail_rgb = (_apply_detail_lut(detail_energy) * 255.0).astype(np.uint8)
    detail_alpha = np.clip(detail_energy * 0.68, 0.0, 0.72)[..., None] * 255.0
    detail_rgba = np.clip(np.concatenate([detail_rgb.astype(np.float32), detail_alpha], axis=-1), 0.0, 255.0).astype(np.uint8)
    detail_img = Image.fromarray(detail_rgba, mode="RGBA").resize((disp_w, disp_h), Image.Resampling.BILINEAR)
    detail_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    detail_draw = ImageDraw.Draw(detail_hud)
    _draw_zone_grid(detail_draw, disp_w, disp_h, font_xs, line_alpha=32)
    spatial_detail_img = Image.alpha_composite(detail_img, detail_hud)

    # 4) Genuine 2D Fourier Frequency Spectrum (standalone, non-spatial)
    fft_spectrum_img = _render_genuine_fft_spectrum(viz_base)

    # 5) Verdict-Independent Forensic Deviation Overlay (weak evidence remains transparent/empty)
    smooth_ela = np.asarray(
        Image.fromarray((ela_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)),
        dtype=np.float32,
    ) / 255.0
    grad_smooth = np.asarray(
        Image.fromarray((grad_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=5)),
        dtype=np.float32,
    ) / 255.0
    luma_norm = np.clip(luma_map / 255.0, 0.0, 1.0)

    # Unvalidated heuristic ELA outlier gate: dimensionless ratio to image median + 2.2 gray-lvl noise floor
    if is_jpeg:
        ela_edge_rel = smooth_ela / (0.12 + 0.55 * grad_smooth)
        ela_med = max(0.04, float(np.median(ela_edge_rel)))
        ela_ratio_px = ela_edge_rel / ela_med
        ela_mad_rel = float(np.median(np.abs(ela_ratio_px - 1.0))) + 0.15
        abs_ela_gate = np.clip((smooth_ela * _ELA_FULL_SCALE - 2.2) / 3.2, 0.0, 1.0)
        ela_outlier = abs_ela_gate * np.clip(
            (ela_ratio_px - max(1.65, 1.0 + 2.5 * ela_mad_rel)) / 0.90,
            0.0,
            1.0,
        )
    else:
        ela_outlier = np.zeros_like(smooth_ela, dtype=np.float32)

    smooth_hf = np.asarray(
        Image.fromarray((hf_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=7)),
        dtype=np.float32,
    ) / 255.0
    # Unvalidated heuristic smoothness-drop gate within textured pixels only
    tex_mask = (grad_smooth >= 0.14) & (luma_norm >= 0.08) & (luma_norm <= 0.92)
    tex_weight = (
        np.clip((grad_smooth - 0.08) / 0.16, 0.0, 1.0)
        * np.clip(luma_norm / 0.12, 0.0, 1.0)
        * np.clip((1.0 - luma_norm) / 0.12, 0.0, 1.0)
    )
    if int(tex_mask.sum()) >= 64:
        ref_hf = float(np.percentile(smooth_hf[tex_mask], 70))
        hf_drop = tex_weight * np.clip(((ref_hf - smooth_hf) / max(0.14, ref_hf)) - 0.42, 0.0, 0.58) / 0.58
    else:
        hf_drop = np.zeros_like(smooth_hf, dtype=np.float32)

    raw_dev = np.clip(np.maximum(ela_outlier, 0.65 * ela_outlier + 0.55 * hf_drop), 0.0, 1.0)
    heat_smooth = np.asarray(
        Image.fromarray(np.clip(raw_dev * 255.0, 0.0, 255.0).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=10)
        ),
        dtype=np.float32,
    ) / 255.0

    # Keep weak/noise signals transparent below unvalidated heuristic threshold 0.10 (no verdict reinforcement)
    heat_rgb = _apply_neutral_amber_lut(heat_smooth)
    alpha = np.where(heat_smooth <= 0.10, 0.0, np.clip((heat_smooth - 0.10) * 0.85, 0.0, 0.68))[..., None]
    overlay_rgba = np.clip(np.concatenate([heat_rgb, alpha], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_rgba, mode="RGBA").resize((disp_w, disp_h), Image.Resampling.BILINEAR)

    hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    hud_draw = ImageDraw.Draw(hud)
    _draw_zone_grid(hud_draw, disp_w, disp_h, font_xs, line_alpha=28)
    for sz in suspect_zones[:2]:
        x0, x1 = (sz["c"] * disp_w) // 4, ((sz["c"] + 1) * disp_w) // 4 - 1
        y0, y1 = (sz["r"] * disp_h) // 4, ((sz["r"] + 1) * disp_h) // 4 - 1
        if (x1 - x0) >= 16 and (y1 - y0) >= 16:
            _draw_corner_brackets(hud_draw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, (251, 191, 36, 230), arm=18, width=2)
    overlay_img = Image.alpha_composite(overlay_img, hud)

    return {
        "overlay": _encode_png_data_url(overlay_img, compress_level=3),
        "ela": _encode_jpeg_data_url(ela_img),
        "noise": _encode_jpeg_data_url(noise_img),
        "fft": _encode_jpeg_data_url(fft_spectrum_img),
        "spatial_detail": _encode_png_data_url(spatial_detail_img, compress_level=3),
    }
