"""Optional deep-scan CPU occlusion attribution for A-PAT (Phase 3).

Computes signed regional sensitivity (`baseline_ai_score - occluded_ai_score`) on a 3x3
grid using a single lightweight full-frame detector (`haywoodsloan/ai-image-detector-dev-deploy`,
SwinV2 256x256 without center cropping).

Strictly separated from core ensemble classification and manipulation localization:
- Never runs during standard fast scans unless explicitly requested.
- Explains ONLY the single attribution detector (never claims complete-ensemble coverage).
- Distinguishes single-model attribution from actual AI manipulation or tampering localization.
- Uses fixed probability-delta display scaling (no forced hotspots or per-image min-max stretch).
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import gc
import io
import os
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_GRID_ROWS = 3
_GRID_COLS = 3
_COL_LABELS = ("A", "B", "C")
_ROW_LABELS = ("1", "2", "3")
_POS_MAP = {
    (0, 0): "Top-Left",      (0, 1): "Top-Center",    (0, 2): "Top-Right",
    (1, 0): "Middle-Left",   (1, 1): "Center",        (1, 2): "Middle-Right",
    (2, 0): "Bottom-Left",   (2, 1): "Bottom-Center", (2, 2): "Bottom-Right",
}

# Fixed signed probability-delta display bounds (avoids per-image min-max exaggeration)
_ATTR_FULL_SCALE = 0.25   # +/- 25 percentage points of detector probability saturates visual alpha
_ATTR_DEADBAND = 0.015    # +/- 1.5 percentage points remain transparent/unflagged
_MAX_INPUT_SIDE = 1024
_MAX_DISP_SIDE = 760


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _proc_mem_mb() -> tuple[float, float]:
    """Return current process (rss_mb, peak_rss_mb)."""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            statm = Path_read_statm()
            if statm:
                return statm
        except Exception:
            pass
    return 0.0, 0.0


def Path_read_statm() -> tuple[float, float] | None:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
        page_kb = os.sysconf("SC_PAGE_SIZE") / 1024.0
        rss_mb = (int(parts[1]) * page_kb) / 1024.0
        return rss_mb, rss_mb
    except Exception:
        return None


def _load_mono_font(size: int = 11):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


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
    arm: int = 18,
    width: int = 2,
) -> None:
    a = min(arm, max(6, (x1 - x0) // 3), max(6, (y1 - y0) // 3))
    pts = [
        [(x0, y0 + a), (x0, y0), (x0 + a, y0)],
        [(x1 - a, y0), (x1, y0), (x1, y0 + a)],
        [(x0, y1 - a), (x0, y1), (x0 + a, y1)],
        [(x1 - a, y1), (x1, y1), (x1 - a, y1)],
    ]
    for seg in pts:
        draw.line(seg, fill=color, width=width)


def build_3x3_occlusion_batch(
    rgb_img: Image.Image,
    *,
    grid_rows: int = _GRID_ROWS,
    grid_cols: int = _GRID_COLS,
    max_input_side: int = _MAX_INPUT_SIDE,
) -> tuple[Image.Image, list[Image.Image], list[dict[str, Any]]]:
    """Prepare aspect-preserving full-frame baseline + grid_rows x grid_cols local-mean masked variants."""
    orig_w, orig_h = rgb_img.size
    if max(orig_w, orig_h) > max_input_side:
        scale = float(max_input_side) / float(max(orig_w, orig_h))
        work_w = max(grid_cols * 2, int(round(orig_w * scale)))
        work_h = max(grid_rows * 2, int(round(orig_h * scale)))
        work_img = rgb_img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_img = rgb_img.copy()
        work_w, work_h = work_img.size

    arr = np.asarray(work_img, dtype=np.float32)
    batch: list[Image.Image] = [work_img]
    cell_meta: list[dict[str, Any]] = []

    for r in range(grid_rows):
        y0 = (r * work_h) // grid_rows
        y1 = ((r + 1) * work_h) // grid_rows
        for c in range(grid_cols):
            x0 = (c * work_w) // grid_cols
            x1 = ((c + 1) * work_w) // grid_cols
            region = arr[y0:y1, x0:x1]
            if region.size > 0:
                mean_col = tuple(int(round(v)) for v in region.mean(axis=(0, 1)))
            else:
                mean_col = (128, 128, 128)
            masked = work_img.copy()
            masked.paste(mean_col, (x0, y0, x1, y1))
            batch.append(masked)

            col_lbl = _COL_LABELS[c] if c < len(_COL_LABELS) else str(c + 1)
            row_lbl = _ROW_LABELS[r] if r < len(_ROW_LABELS) else str(r + 1)
            cell_meta.append({
                "id": f"{col_lbl}{row_lbl}",
                "r": r,
                "c": c,
                "pos": _POS_MAP.get((r, c), f"R{r + 1}C{c + 1}"),
                "box_norm": [
                    round(c / float(grid_cols), 4),
                    round(r / float(grid_rows), 4),
                    round((c + 1) / float(grid_cols), 4),
                    round((r + 1) / float(grid_rows), 4),
                ],
                "box_px": [x0, y0, x1, y1],
            })

    return work_img, batch, cell_meta


def render_occlusion_attribution_heatmap(
    orig_w: int,
    orig_h: int,
    attr_analysis: dict[str, Any],
) -> str:
    """Render aspect-preserving signed attribution overlay with explicit 3x3 numeric readouts.

    Visual presentation upsamples the 3x3 signed score grid bilinearly ONLY for smooth
    display, keeps |delta| < _ATTR_DEADBAND transparent, and stamps actual per-cell deltas
    alongside a bottom disclosure stating that this is single-model attribution, not tampering
    localization.
    """
    if not attr_analysis or orig_w <= 0 or orig_h <= 0:
        return ""

    if orig_w >= orig_h:
        disp_w = _MAX_DISP_SIDE
        disp_h = max(1, int(round(_MAX_DISP_SIDE * (orig_h / float(orig_w)))))
    else:
        disp_h = _MAX_DISP_SIDE
        disp_w = max(1, int(round(_MAX_DISP_SIDE * (orig_w / float(orig_h)))))

    signed_grid = np.asarray(attr_analysis["signed_grid"], dtype=np.float32)
    rows, cols = signed_grid.shape

    pos = np.maximum(0.0, signed_grid)
    neg = np.maximum(0.0, -signed_grid)
    pos_strength = np.clip((pos - _ATTR_DEADBAND) / max(1e-4, _ATTR_FULL_SCALE - _ATTR_DEADBAND), 0.0, 1.0)
    neg_strength = np.clip((neg - _ATTR_DEADBAND) / max(1e-4, _ATTR_FULL_SCALE - _ATTR_DEADBAND), 0.0, 1.0)

    rgb_small = np.zeros((rows, cols, 3), dtype=np.float32)
    alpha_small = np.zeros((rows, cols), dtype=np.float32)

    pos_mask = pos_strength >= neg_strength
    neg_mask = ~pos_mask

    # Positive attribution (removing region reduced AI score): warm coral -> vermilion
    rgb_small[pos_mask, 0] = 0.96 - 0.04 * pos_strength[pos_mask]
    rgb_small[pos_mask, 1] = 0.56 - 0.34 * pos_strength[pos_mask]
    rgb_small[pos_mask, 2] = 0.22 - 0.06 * pos_strength[pos_mask]
    alpha_small[pos_mask] = np.where(pos_strength[pos_mask] > 0.0, 0.16 + 0.58 * pos_strength[pos_mask], 0.0)

    # Negative attribution (removing region increased AI score): cool sky -> azure
    rgb_small[neg_mask, 0] = 0.14
    rgb_small[neg_mask, 1] = 0.62 - 0.12 * neg_strength[neg_mask]
    rgb_small[neg_mask, 2] = 0.92
    alpha_small[neg_mask] = np.where(neg_strength[neg_mask] > 0.0, 0.16 + 0.58 * neg_strength[neg_mask], 0.0)

    rgba_small = np.clip(
        np.concatenate([rgb_small, alpha_small[..., None]], axis=-1) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    overlay_img = Image.fromarray(rgba_small, mode="RGBA").resize((disp_w, disp_h), Image.Resampling.BILINEAR)

    hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)
    font_xs = _load_mono_font(11)
    font_val = _load_mono_font(11)

    grid_col = (241, 245, 249, 76)
    for c in range(1, cols):
        xk = (c * disp_w) // cols
        draw.line([(xk, 0), (xk, disp_h - 1)], fill=grid_col, width=1)
    for r in range(1, rows):
        yk = (r * disp_h) // rows
        draw.line([(0, yk), (disp_w - 1, yk)], fill=grid_col, width=1)

    cells = attr_analysis.get("cells") or []
    cell_w = disp_w // max(1, cols)
    cell_h = disp_h // max(1, rows)
    for cell in cells:
        r = int(cell["r"])
        c = int(cell["c"])
        val = float(cell["attribution"])
        x0 = (c * disp_w) // cols
        y0 = (r * disp_h) // rows
        if cell_w >= 64 and cell_h >= 40:
            sign_ch = "+" if val >= 0 else ""
            lbl = f"{cell['id']} {sign_ch}{val * 100:.1f}%"
            if val >= _ATTR_DEADBAND:
                fg = (254, 215, 170, 245)
            elif val <= -_ATTR_DEADBAND:
                fg = (186, 230, 253, 245)
            else:
                fg = (203, 213, 225, 210)
            _draw_pill(draw, x0 + 6, y0 + 6, lbl, font_val, (7, 19, 51, 185), fg)

    top_pos = attr_analysis.get("top_supporting_cell")
    if top_pos:
        x0 = (int(top_pos["c"]) * disp_w) // cols
        x1 = ((int(top_pos["c"]) + 1) * disp_w) // cols - 1
        y0 = (int(top_pos["r"]) * disp_h) // rows
        y1 = ((int(top_pos["r"]) + 1) * disp_h) // rows - 1
        if (x1 - x0) >= 18 and (y1 - y0) >= 18:
            _draw_corner_brackets(draw, x0 + 3, y0 + 3, x1 - 3, y1 - 3, (251, 146, 60, 240), arm=18, width=2)

    base_pct = float(attr_analysis.get("baseline_ai_score", 0.0)) * 100.0
    if disp_w >= 280 and disp_h >= 120:
        footer_txt = (
            f"SWINV2 3x3 ATTRIBUTION (BASE {base_pct:.0f}%) | NOT TAMPERING LOCALIZATION"
            if disp_w >= 430
            else f"SWINV2 3x3 ATTR ({base_pct:.0f}%) | NOT LOCALIZATION"
        )
        bb = draw.textbbox((0, 0), footer_txt, font=font_xs)
        bw = bb[2] - bb[0]
        bh = bb[3] - bb[1]
        _draw_pill(
            draw,
            max(8, (disp_w - bw) // 2 - 5),
            max(8, disp_h - bh - 12),
            footer_txt,
            font_xs,
            (7, 19, 51, 215),
            (226, 232, 240, 245),
        )

    out_img = Image.alpha_composite(overlay_img, hud)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_occlusion_attribution(
    rgb_img: Image.Image,
    *,
    detector: dict[str, Any] | None = None,
    detector_loader: Callable[[], dict[str, Any] | None] | None = None,
    score_batch_fn: Callable[[dict[str, Any], list[Image.Image]], list[float]] | None = None,
    ensemble_ai_likelihood: float | None = None,
    batch_size: int = 10,
    grid_rows: int = _GRID_ROWS,
    grid_cols: int = _GRID_COLS,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Run CPU-bounded 3x3 signed occlusion sensitivity for one lightweight detector.

    Args:
        rgb_img: Full RGB decoded image.
        detector: Preloaded HF classifier dict (`{"model_id": ..., ...}`).
        detector_loader: Optional lazy loader invoked only if `detector` is None.
        score_batch_fn: Function `(det, batch_imgs) -> list[float]` using identical preprocessing.
        ensemble_ai_likelihood: Optional full-ensemble AI probability for mismatch context.
        batch_size: Max batch size per forward call (defaults to 10 = 1 baseline + 9 patches).
    """
    orig_w, orig_h = rgb_img.size
    if min(orig_w, orig_h) < 24:
        return {"available": False, "reason": "Image dimensions too small for 3x3 occlusion attribution."}

    if progress_cb:
        progress_cb(1, "Loading Lightweight Detector", "Preparing single-model SwinV2 3x3 attribution...")

    gc.collect()
    rss_before, _ = _proc_mem_mb()
    t_total0 = time.perf_counter()

    det = detector if detector is not None else (detector_loader() if detector_loader else None)
    if det is None or score_batch_fn is None:
        return {
            "available": False,
            "reason": "Lightweight attribution detector unavailable or failed to load.",
        }

    rss_after_load, _ = _proc_mem_mb()
    load_overhead_mb = round(rss_after_load - rss_before, 2)

    work_img, batch_imgs, cell_meta = build_3x3_occlusion_batch(
        rgb_img, grid_rows=grid_rows, grid_cols=grid_cols
    )

    if progress_cb:
        progress_cb(
            2,
            "Evaluating 3x3 Occlusion Grid",
            f"Running {len(batch_imgs)} full-frame passes on {det['model_id'].split('/')[-1]}...",
        )

    t_inf0 = time.perf_counter()
    safe_bs = max(1, int(batch_size))
    all_probs: list[float] = []
    for i in range(0, len(batch_imgs), safe_bs):
        chunk = batch_imgs[i:i + safe_bs]
        chunk_probs = score_batch_fn(det, chunk)
        all_probs.extend(float(p) for p in chunk_probs)
    infer_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)

    if len(all_probs) != len(batch_imgs):
        raise RuntimeError(f"Expected {len(batch_imgs)} scores, got {len(all_probs)}")

    baseline_ai = float(all_probs[0])
    occ_probs = all_probs[1:]

    signed_grid = [[0.0 for _ in range(grid_cols)] for _ in range(grid_rows)]
    enriched_cells: list[dict[str, Any]] = []
    for idx, meta in enumerate(cell_meta):
        occ_p = float(occ_probs[idx])
        delta = baseline_ai - occ_p
        r, c = int(meta["r"]), int(meta["c"])
        signed_grid[r][c] = round(delta, 5)
        enriched_cells.append({
            "id": meta["id"],
            "r": r,
            "c": c,
            "pos": meta["pos"],
            "box_norm": meta["box_norm"],
            "occluded_ai_score": round(occ_p, 5),
            "attribution": round(delta, 5),
        })

    vals = [c["attribution"] for c in enriched_cells]
    max_pos = max(vals) if vals else 0.0
    min_neg = min(vals) if vals else 0.0
    mean_abs = float(sum(abs(v) for v in vals) / max(1, len(vals)))

    top_support = max(enriched_cells, key=lambda x: x["attribution"], default=None)
    if top_support and top_support["attribution"] < _ATTR_DEADBAND:
        top_support = None

    top_oppose = min(enriched_cells, key=lambda x: x["attribution"], default=None)
    if top_oppose and top_oppose["attribution"] > -_ATTR_DEADBAND:
        top_oppose = None

    # Honest scientific interpretation without fabricated confidence or localization claims
    if baseline_ai < 0.25 and ensemble_ai_likelihood is not None and ensemble_ai_likelihood >= 0.50:
        status = "weak_detector_signal"
        caveat = (
            f"Single lightweight detector ({det['model_id'].split('/')[-1]}) scored {baseline_ai * 100:.1f}% AI "
            f"on full-frame input, even though the full ensemble scored {ensemble_ai_likelihood * 100:.1f}% AI. "
            "Occlusion attribution explains only this single detector's response and does not explain the primary detectors."
        )
    elif max_pos < _ATTR_DEADBAND and abs(min_neg) < _ATTR_DEADBAND:
        if baseline_ai >= 0.85:
            status = "saturated_or_distributed"
            caveat = (
                f"Detector saturated at {baseline_ai * 100:.1f}% AI across distributed cues; occluding any single 1/9 cell "
                f"changed its score by <= {max(max_pos, abs(min_neg)) * 100:.1f}%. Distributed support does NOT imply missing edits."
            )
        else:
            status = "neutral_real_or_weak"
            caveat = (
                f"Detector baseline is {baseline_ai * 100:.1f}% AI with near-zero regional shifts (all within +/-1.5% deadband). "
                "Overlay remains transparent; no regional AI driver exceeded threshold."
            )
    elif max_pos >= 0.12:
        status = "strong_positive"
        caveat = (
            f"Positive signed deltas indicate removing cell {top_support['id']} dropped {det['model_id'].split('/')[-1]}'s "
            f"AI probability by {top_support['attribution'] * 100:.1f} percentage points. This reflects model sensitivity, NOT proven tampering boundaries."
        )
    else:
        status = "moderate_signal"
        caveat = (
            "Moderate regional sensitivity measured under 3x3 local-mean occlusion. Values show how this single model "
            "responds to masked patches — NOT calibrated pixel-level tampering probabilities."
        )

    rss_after, peak_rss = _proc_mem_mb()
    total_ms = round((time.perf_counter() - t_total0) * 1000.0, 1)

    model_short = str(det.get("model_id", "swinv2")).split("/")[-1]
    analysis = {
        "available": True,
        "schema": "phase3_occlusion_v1",
        "kind": "model_attribution",
        "is_manipulation_localization": False,
        "explains_complete_ensemble": False,
        "model_id": str(det.get("model_id", "")),
        "model_short_name": model_short,
        "method": "3x3_local_mean_occlusion",
        "score_definition": "baseline_ai_score - occluded_ai_score",
        "interpolation": "bilinear_3x3_presentation_only",
        "fixed_display_scale": _ATTR_FULL_SCALE,
        "noise_deadband": _ATTR_DEADBAND,
        "input_dimensions": [work_img.size[0], work_img.size[1]],
        "baseline_ai_score": round(baseline_ai, 5),
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "passes_executed": len(batch_imgs),
        "cells": enriched_cells,
        "signed_grid": signed_grid,
        "max_positive": round(max_pos, 5),
        "max_negative": round(min_neg, 5),
        "mean_abs_attribution": round(mean_abs, 5),
        "top_supporting_cell": {
            "id": top_support["id"],
            "r": top_support["r"],
            "c": top_support["c"],
            "pos": top_support["pos"],
            "attribution": top_support["attribution"],
        } if top_support else None,
        "top_opposing_cell": {
            "id": top_oppose["id"],
            "r": top_oppose["r"],
            "c": top_oppose["c"],
            "pos": top_oppose["pos"],
            "attribution": top_oppose["attribution"],
        } if top_oppose else None,
        "status": status,
        "caveat": caveat,
        "attribution_vs_localization_note": (
            f"Single-model AI Prediction Attribution ({model_short}) measures region influence on one neural detector's score. "
            "It is NOT pixel-level AI manipulation localization or splicing ground truth."
        ),
        "latency_ms": total_ms,
        "inference_ms": infer_ms,
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "model_load_delta_mb": load_overhead_mb,
        "peak_rss_mb": round(peak_rss, 2),
    }

    if progress_cb:
        progress_cb(3, "Rendering Attribution Map", "Encoding fixed-scale signed 3x3 attribution map...")
    heatmap_url = render_occlusion_attribution_heatmap(orig_w, orig_h, analysis)

    return {
        "available": True,
        "attribution_analysis": analysis,
        "heatmap": heatmap_url,
    }
