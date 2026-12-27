"""
Empirical Platt calibration script for A-PAT detection_module.py.

Generates calibration.json (ensemble_temperature, ensemble_bias, and thresholds)
from labeled Real vs. AI/Edited image folders so A-PAT transitions from
prior_temperature to empirical_platt calibration — matching commercial detectors.

Usage:
    python calibrate.py --real path/to/real_photos --ai path/to/ai_images
    python calibrate.py --real ./benchmark/real --ai ./benchmark/ai --edited ./benchmark/edited

Zero extra pip dependencies: uses pure NumPy gradient descent NLL minimization.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _collect_images(folder: Path | None) -> list[Path]:
    if folder is None or not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / float(len(pos) * len(neg))


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return ece


def compute_ace_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Adaptive Calibration Error (equal-sample-count bins) and Maximum Calibration Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0

    order = np.argsort(y_prob)
    y_true_s = y_true[order]
    y_prob_s = y_prob[order]

    bins = np.array_split(np.arange(n), min(n_bins, n))
    errors = []
    ace = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        err = abs(float(y_true_s[idx].mean()) - float(y_prob_s[idx].mean()))
        errors.append(err)
        ace += (len(idx) / n) * err

    mce = max(errors) if errors else 0.0
    return round(ace, 5), round(mce, 5)


def elkan_ai_threshold(fp_cost: float = 4.0, fn_cost: float = 1.0) -> float:
    """Optional Bayes cost-optimal AI flag threshold for calibrated probabilities."""
    denom = float(fp_cost) + float(fn_cost)
    if float(fp_cost) < 0.0 or float(fn_cost) <= 0.0 or denom <= 0.0:
        raise ValueError("fp_cost must be >= 0 and fn_cost must be > 0.")
    return round(float(fp_cost) / denom, 4)


def _eval_metrics(y_true: np.ndarray, probs: np.ndarray, ai_t: float = 0.68, hu_t: float = 0.32) -> dict[str, float]:
    real_mask = y_true == 0
    ai_mask = y_true == 1
    fpr = float((probs[real_mask] >= ai_t).mean()) if real_mask.any() else 0.0
    recall = float((probs[ai_mask] >= ai_t).mean()) if ai_mask.any() else 0.0
    hard_acc = float((((probs >= 0.5).astype(int)) == y_true).mean())
    uncertain_rate = float(((probs > hu_t) & (probs < ai_t)).mean())
    brier = float(((probs - y_true) ** 2).mean())
    ece = _compute_ece(y_true, probs)
    ace, mce = compute_ace_mce(y_true, probs)
    auc = _compute_roc_auc(y_true, probs)
    return {
        "accuracy_at_0.5": round(hard_acc, 4),
        "roc_auc": round(auc, 4),
        "ai_recall": round(recall, 4),
        "real_false_positive_rate": round(fpr, 4),
        "uncertain_rate": round(uncertain_rate, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "ace": round(ace, 4),
        "mce": round(mce, 4),
    }


def fit_platt_scaling(raw_probs: np.ndarray, labels: np.ndarray, reg_l2: float | None = None) -> tuple[float, float]:
    """
    Fit (temperature, bias) matching detection_module._calibrate_ensemble_prob:
        z = (logit(p_raw) + bias) / temperature
    Minimizes class-balanced, regularized Binary Cross-Entropy via pure NumPy Adam.
    """
    eps = 2e-3
    p = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    y = labels.astype(np.float64)

    real_mask = y < 0.5
    n_real = max(1, int(real_mask.sum()))
    n_ai = max(1, int((~real_mask).sum()))
    sample_w = np.where(real_mask, 0.5 / n_real, 0.5 / n_ai)

    min_cls = min(n_real, n_ai)
    base_reg = float(reg_l2) if reg_l2 is not None else max(1e-2, 0.35 / max(1, min_cls))
    bias_reg = float(reg_l2) if reg_l2 is not None else max(base_reg, 0.80 / max(1, min_cls))

    # Parameterize a = 1 / temperature (> 0), b = bias / temperature -> z = a * logits + b
    a = 1.0 / 1.25
    b = 0.0
    m_a = m_b = v_a = v_b = 0.0
    lr = 0.03

    for step in range(1, 2001):
        z = a * logits + b
        pred = _sigmoid(z)
        err = pred - y
        # Class-balanced gradient + sample-aware L2 regularization pulling toward prior (a=1/1.25, b=0)
        ga = float((sample_w * err * logits).sum()) + base_reg * (a - (1.0 / 1.25))
        gb = float((sample_w * err).sum()) + bias_reg * b

        m_a = 0.9 * m_a + 0.1 * ga
        m_b = 0.9 * m_b + 0.1 * gb
        v_a = 0.999 * v_a + 0.001 * (ga * ga)
        v_b = 0.999 * v_b + 0.001 * (gb * gb)
        m_a_hat = m_a / (1.0 - 0.9 ** step)
        m_b_hat = m_b / (1.0 - 0.9 ** step)
        v_a_hat = v_a / (1.0 - 0.999 ** step)
        v_b_hat = v_b / (1.0 - 0.999 ** step)

        a = float(np.clip(a - lr * m_a_hat / (math.sqrt(v_a_hat) + 1e-8), 0.25, 3.0))
        b = float(np.clip(b - lr * m_b_hat / (math.sqrt(v_b_hat) + 1e-8), -3.0, 3.0))

    temperature = min(4.0, max(0.35, 1.0 / a))
    bias = min(2.5, max(-2.5, b * temperature))
    return round(temperature, 4), round(bias, 4)


def evaluate_calibration_quality(cal: dict[str, Any]) -> list[str]:
    """Return blocking quality warnings if a fit would hurt accuracy or confidence reliability."""
    summary = cal.get("benchmark_summary") or {}
    before = summary.get("before_calibration") or {}
    after = summary.get("after_calibration") or {}
    n_real = int(summary.get("real_images", 0))
    n_ai = int(summary.get("ai_images", 0))
    bias = abs(float(cal.get("ensemble_bias", 0.0)))

    warnings: list[str] = []
    if min(n_real, n_ai) < 10:
        warnings.append(
            f"Sample size too small (real={n_real}, ai={n_ai}; use at least 10+ per class, 25-50+ recommended)."
        )
    if float(after.get("accuracy_at_0.5", 0.0)) + 0.02 < float(before.get("accuracy_at_0.5", 0.0)):
        warnings.append(
            f"Accuracy at 0.5 dropped ({before.get('accuracy_at_0.5')} -> {after.get('accuracy_at_0.5')})."
        )
    if float(after.get("uncertain_rate", 0.0)) >= 0.45 and float(after.get("uncertain_rate", 0.0)) > float(before.get("uncertain_rate", 0.0)) + 0.25:
        warnings.append(
            f"Uncertain band expanded sharply ({before.get('uncertain_rate')} -> {after.get('uncertain_rate')})."
        )
    if float(after.get("real_false_positive_rate", 0.0)) > float(before.get("real_false_positive_rate", 0.0)) + 0.08:
        warnings.append(
            f"Real-photo false-positive rate increased ({before.get('real_false_positive_rate')} -> {after.get('real_false_positive_rate')})."
        )
    if bias > 1.25 and min(n_real, n_ai) < 25:
        warnings.append(
            f"Large ensemble bias ({cal.get('ensemble_bias')}) on small sample count (real={n_real}, ai={n_ai})."
        )
    return warnings


def pick_thresholds(labels: np.ndarray, cal_probs: np.ndarray) -> tuple[float, float]:
    """Select balanced human/ai thresholds keeping real FPR low."""
    real_p = cal_probs[labels == 0]
    ai_p = cal_probs[labels == 1]
    ai_t = 0.68
    hu_t = 0.32
    if len(real_p) >= 5:
        q95_real = float(np.percentile(real_p, 95))
        ai_t = round(min(0.85, max(0.58, max(0.68, q95_real + 0.05))), 2)
    if len(ai_p) >= 5:
        q05_ai = float(np.percentile(ai_p, 5))
        hu_t = round(max(0.26, min(0.42, min(0.32, q05_ai - 0.05))), 2)
    if hu_t >= ai_t:
        hu_t, ai_t = 0.32, 0.68
    return hu_t, ai_t


def build_calibration_dict(
    raw_probs: np.ndarray,
    labels: np.ndarray,
    sample_count_edited: int = 0,
    edit_detect_rate: float | None = None,
    fp_cost: float = 0.0,
    fn_cost: float = 1.0,
) -> dict[str, Any]:
    """Fit Platt calibration and build the exact calibration.json payload."""
    prior_logits = np.log(np.clip(raw_probs, 2e-3, 1.0 - 2e-3) / (1.0 - np.clip(raw_probs, 2e-3, 1.0 - 2e-3)))
    prior_probs = _sigmoid(prior_logits / 1.25)
    before = _eval_metrics(labels, prior_probs)

    temp, bias = fit_platt_scaling(raw_probs, labels)
    cal_probs = _sigmoid((prior_logits + bias) / temp)
    hu_t, ai_t = pick_thresholds(labels, cal_probs)
    if fp_cost > 0.0:
        ai_t = min(0.95, max(hu_t + 0.05, elkan_ai_threshold(fp_cost=fp_cost, fn_cost=fn_cost)))
    after = _eval_metrics(labels, cal_probs, ai_t=ai_t, hu_t=hu_t)

    payload: dict[str, Any] = {
        "ensemble_temperature": temp,
        "ensemble_bias": bias,
        "ai_threshold": ai_t,
        "human_threshold": hu_t,
        "domain_thresholds": {
            "photo": {"human_threshold": hu_t, "ai_threshold": ai_t},
            "illustration": {"human_threshold": round(min(0.42, hu_t + 0.02), 2), "ai_threshold": round(min(0.88, ai_t + 0.02), 2)},
            "document": {"human_threshold": round(min(0.44, hu_t + 0.04), 2), "ai_threshold": round(min(0.90, ai_t + 0.04), 2)},
            "graphic_text": {"human_threshold": round(min(0.45, hu_t + 0.06), 2), "ai_threshold": round(min(0.92, ai_t + 0.06), 2)},
        },
        "benchmark_summary": {
            "real_images": int((labels == 0).sum()),
            "ai_images": int((labels == 1).sum()),
            "edited_images": sample_count_edited,
            "before_calibration": before,
            "after_calibration": after,
        },
    }
    if edit_detect_rate is not None:
        payload["benchmark_summary"]["human_edit_detection_rate"] = round(edit_detect_rate, 4)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit empirical calibration.json for A-PAT detection_module.py")
    parser.add_argument("--real", type=Path, default=Path("benchmark/real"), help="Directory of untouched real photos")
    parser.add_argument("--ai", type=Path, default=Path("benchmark/ai"), help="Directory of AI-generated / AI-edited photos")
    parser.add_argument("--edited", type=Path, default=None, help="Optional directory of manually edited real photos")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().with_name("calibration.json"), help="Output JSON path")
    parser.add_argument("--full-ensemble", action="store_true", help="Disable fast cascade during calibration for maximum accuracy")
    parser.add_argument("--fp-cost", type=float, default=0.0, help="Optional false-positive cost for Elkan AI threshold (>0 switches from q95 rule)")
    parser.add_argument("--fn-cost", type=float, default=1.0, help="False-negative cost paired with --fp-cost (default 1.0)")
    parser.add_argument("--force", action="store_true", help="Save calibration.json even if the quality guard detects regression or small sample count")
    args = parser.parse_args()

    if args.full_ensemble:
        os.environ["AI_DETECTOR_FAST_CASCADE"] = "false"

    real_files = _collect_images(args.real)
    ai_files = _collect_images(args.ai)
    edited_files = _collect_images(args.edited)

    if len(real_files) < 5 or len(ai_files) < 5:
        print(
            f"Need at least 5 images each in --real ({len(real_files)} found at {args.real}) "
            f"and --ai ({len(ai_files)} found at {args.ai}).",
            file=sys.stderr,
        )
        return 1

    import detection_module as dm

    raw_probs: list[float] = []
    labels: list[int] = []
    scored_names: list[tuple[str, str, float]] = []

    for label, files, group in ((0, real_files, "real"), (1, ai_files, "ai")):
        for idx, path in enumerate(files, 1):
            print(f"[{group} {idx}/{len(files)}] Scoring {path.name}...")
            res = dm.run_ai_detection(path.read_bytes(), include_heatmaps=False)
            raw_p = float((res.get("forensics") or {}).get("raw_ai_likelihood", res["ai_likelihood"]))
            raw_probs.append(raw_p)
            labels.append(label)
            scored_names.append((group, path.name, raw_p))

    edit_detect_rate: float | None = None
    if edited_files:
        hits = 0
        for idx, path in enumerate(edited_files, 1):
            print(f"[edited {idx}/{len(edited_files)}] Scoring {path.name}...")
            res = dm.run_ai_detection(path.read_bytes(), include_heatmaps=False)
            if "edited" in res["verdict"].lower() or float(res.get("edit_likelihood", 0.0)) >= 0.45:
                hits += 1
        edit_detect_rate = hits / float(len(edited_files))

    raw_arr = np.array(raw_probs, dtype=np.float64)
    lbl_arr = np.array(labels, dtype=np.int32)
    cal = build_calibration_dict(
        raw_arr,
        lbl_arr,
        sample_count_edited=len(edited_files),
        edit_detect_rate=edit_detect_rate,
        fp_cost=args.fp_cost,
        fn_cost=args.fn_cost,
    )

    logits = np.log(np.clip(raw_arr, 2e-3, 1.0 - 2e-3) / (1.0 - np.clip(raw_arr, 2e-3, 1.0 - 2e-3)))
    cal_probs = _sigmoid((logits + cal["ensemble_bias"]) / cal["ensemble_temperature"])

    print("\n=== Empirical Calibration Summary ===")
    print(f"Temperature={cal['ensemble_temperature']}, Bias={cal['ensemble_bias']}")
    print(f"Thresholds: Human <= {cal['human_threshold']}, AI >= {cal['ai_threshold']}")
    print("Before:", cal["benchmark_summary"]["before_calibration"])
    print("After :", cal["benchmark_summary"]["after_calibration"])
    if edit_detect_rate is not None:
        print(f"Human Edit Detection Rate ({len(edited_files)} images): {edit_detect_rate:.1%}")

    # Show worst misses / outliers so mismatched or mislabeled images stand out immediately
    ai_entries = [(name, raw_p, float(cp)) for (grp, name, raw_p), cp in zip(scored_names, cal_probs) if grp == "ai"]
    real_entries = [(name, raw_p, float(cp)) for (grp, name, raw_p), cp in zip(scored_names, cal_probs) if grp == "real"]
    missed_ai = sorted([e for e in ai_entries if e[2] < cal["ai_threshold"]], key=lambda x: x[2])[:5]
    flagged_real = sorted([e for e in real_entries if e[2] > cal["human_threshold"]], key=lambda x: -x[2])[:5]
    if missed_ai:
        print("\nLowest-scoring AI images (missed / uncertain):")
        for name, raw_p, cp in missed_ai:
            print(f"  - {name}: raw={raw_p:.3f}, calibrated={cp:.3f}")
    if flagged_real:
        print("\nHighest-scoring Real photos (flagged / uncertain):")
        for name, raw_p, cp in flagged_real:
            print(f"  - {name}: raw={raw_p:.3f}, calibrated={cp:.3f}")

    guard_warnings = evaluate_calibration_quality(cal)
    if guard_warnings and not args.force:
        print(f"\n[QUALITY GUARD] Skipped saving {args.out} to protect live detector accuracy:", file=sys.stderr)
        for reason in guard_warnings:
            print(f"  - {reason}", file=sys.stderr)
        print("Add balanced images (25-50+ per class) and re-run, or pass --force to write anyway.", file=sys.stderr)
        return 2

    args.out.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
