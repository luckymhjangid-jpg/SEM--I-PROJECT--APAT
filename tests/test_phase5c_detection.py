"""Dedicated Phase 5c detection accuracy, preprocessing, cascade, calibration & rollback tests."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["APAT_OFFLINE"] = "true"
os.environ["SIGHTENGINE_API_USER"] = ""
os.environ["SIGHTENGINE_API_SECRET"] = ""
os.environ["JWT_SECRET_KEY"] = "phase5c-isolated-test-secret-key-32ch!"
os.environ["JWT_ALGORITHM"] = "HS256"
os.environ["JWT_EXPIRE_HOURS"] = "12"

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
BENCH_DIR = ROOT / "benchmark"
SMOKE_BASELINE_PATH = Path(__file__).resolve().parent / "baselines" / "smoke_baseline.json"
PHASE1_CAL_BACKUP_PATH = Path(__file__).resolve().parent / "baselines" / "calibration_phase1_backup.json"
PHASE5C_MANIFEST_PATH = Path(__file__).resolve().parent / "_phase5c_checkpoint" / "manifest.json"
PHASE1_MANIFEST_PATH = Path(__file__).resolve().parent / "_phase1_checkpoint" / "manifest.json"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import detection_module as dm  # noqa: E402


def _strip_metadata_and_crop_bottom_15pct_png(path: Path) -> bytes:
    """Create pixel-only PNG with bottom 15% cropped (strips EXIF/C2PA + visible corner badges)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        crop = rgb.crop((0, 0, w, max(64, int(h * 0.85))))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        return buf.getvalue()


class _FakeONNXIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeONNXSession:
    def __init__(self, out_val: list[list[float]], name: str = "pixel_values") -> None:
        self._out = np.asarray(out_val, dtype=np.float32)
        self._name = name
        self.calls: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [_FakeONNXIO(self._name)]

    def run(self, _outputs, feed_dict):
        arr = next(iter(feed_dict.values()))
        self.calls.append(tuple(arr.shape))
        return [self._out]


class APATPhase5cDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.smoke_baseline = json.loads(SMOKE_BASELINE_PATH.read_text(encoding="utf-8"))

    def test_01_calibration_activation_and_checkpoints_intact(self) -> None:
        """Active calibration matches validated Phase 5c candidate and both Phase 1 & 5c backups stay intact."""
        self.assertTrue(dm.PHASE5C_DETECTION)
        cfg = json.loads((APP_DIR / "calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["schema_version"], "phase5c-v1")
        self.assertEqual(cfg["logit_eps"], 0.0005)
        self.assertEqual(cfg["ensemble_temperature"], 1.3513)
        self.assertEqual(cfg["ensemble_bias"], 1.4982)
        self.assertEqual(cfg["ai_threshold"], 0.62)
        self.assertEqual(cfg["human_threshold"], 0.36)

        for dom in ("photo", "illustration", "document", "graphic_text"):
            temp, bias, ai_t, hu_t, is_cal = dm._load_calibration_params(dom)
            self.assertTrue(is_cal)
            self.assertAlmostEqual(temp, 1.3513, places=6)
            self.assertAlmostEqual(bias, 1.4982, places=6)
            self.assertAlmostEqual(ai_t, 0.62, places=6)
            self.assertAlmostEqual(hu_t, 0.36, places=6)

        backup = json.loads(PHASE1_CAL_BACKUP_PATH.read_text(encoding="utf-8"))
        self.assertEqual(backup["ensemble_temperature"], 1.4692)
        self.assertEqual(backup["ensemble_bias"], 1.0919)

        # Verify Phase 1 and Phase 5c snapshot manifests match untouched snapshot files on disk
        for manifest_path, dict_key in (
            (PHASE1_MANIFEST_PATH, "source_files"),
            (PHASE5C_MANIFEST_PATH, "files"),
        ):
            self.assertTrue(manifest_path.exists(), msg=f"Missing checkpoint manifest: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            snap_dir = manifest_path.parent / "source_snapshot"
            for rel, meta in manifest[dict_key].items():
                snap_file = snap_dir / rel
                self.assertTrue(snap_file.exists(), msg=f"Missing snapshot copy: {snap_file}")
                self.assertEqual(
                    hashlib.sha256(snap_file.read_bytes()).hexdigest(),
                    meta["sha256"],
                    msg=f"Checkpoint snapshot altered: {snap_file}",
                )

    def test_02_official_smaug_crops3_and_onnx_whole_image_behavior(self) -> None:
        """Verify Smaug crops=3, ONNX whole-image scoring, no native_1x1 leak, and splice-only regions."""
        seen_calls: list[tuple[tuple[int, int], int | None]] = []

        def _spy_smaug(img: Image.Image, crops=None):
            seen_calls.append((img.size, crops))
            return 0.25

        det_smaug = {"model_id": dm.SMAUG_MODEL_ID, "kind": "smaug", "detector": _spy_smaug}
        sq_img = Image.new("RGB", (1400, 1400), (120, 130, 140))
        with patch.object(dm, "PHASE5C_DETECTION", True), patch.object(dm, "_SMAUG_CROPS", "auto"):
            prob, _ = dm._score_smaug_detector(det_smaug, sq_img)
            self.assertAlmostEqual(prob, 0.25, places=6)
            self.assertEqual(seen_calls[-1], ((1400, 1400), 3))

        with patch.object(dm, "PHASE5C_DETECTION", False), patch.object(dm, "_SMAUG_CROPS", "auto"):
            dm._score_smaug_detector(det_smaug, sq_img)
            self.assertEqual(seen_calls[-1], ((1400, 1400), 1))

        # Mock ONNX sessions: global head outputs 0.12 when 1st call; splice call outputs 0.90 / 0.10
        mock_det = {
            "model_id": dm.ONNX_DUAL_MODEL_ID,
            "kind": "onnx_dual",
            "siglip_session": _FakeONNXSession([[0.1] * 8]),
            "dino_session": _FakeONNXSession([[0.2] * 8]),
            "head_session": _FakeONNXSession([[0.12]]),
        }
        hi_img = Image.new("RGB", (2000, 1200), (80, 90, 100))
        thumb = hi_img.copy()
        thumb.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

        with patch.object(dm, "PHASE5C_DETECTION", True):
            p_clean, crops_clean = dm._score_onnx_dual_detector(
                mock_det, thumb, smaug_prob_hint=0.50, force_regional_crops=False, native_rgb=hi_img
            )
            self.assertEqual(len(crops_clean), 1)
            self.assertAlmostEqual(p_clean, 0.12, places=6)

        # Even with force_regional_crops=True & strong splice diff, Phase 5c preserves global whole_prob
        seq_probs = iter([0.12, 0.92, 0.08])
        with (
            patch.object(dm, "PHASE5C_DETECTION", True),
            patch.object(dm, "_run_onnx_crop", side_effect=lambda *a, **kw: next(seq_probs)),
        ):
            p_splice, crops_splice = dm._score_onnx_dual_detector(
                mock_det, thumb, smaug_prob_hint=0.98, force_regional_crops=True, native_rgb=hi_img
            )
            self.assertEqual(len(crops_splice), 3)
            self.assertAlmostEqual(p_splice, 0.12, places=6)
            self.assertAlmostEqual(crops_splice[1], 0.92, places=6)
            self.assertAlmostEqual(crops_splice[2], 0.08, places=6)

        # Verify eps=5e-4 preserves sharper log-odds separation than legacy eps=0.012
        with patch.object(dm, "PHASE5C_DETECTION", True):
            fused_p5c = dm._fuse_log_odds([(0.0005, 0.50), (0.995, 0.50)])
        with patch.object(dm, "PHASE5C_DETECTION", False):
            fused_p1 = dm._fuse_log_odds([(0.0005, 0.50), (0.995, 0.50)])
        # Wait: symmetric pair rounds near 0.5; test asymmetric decisive pair (0.0005, 0.65) vs (0.95, 0.35)
        with patch.object(dm, "PHASE5C_DETECTION", True):
            asym_p5c = dm._fuse_log_odds([(0.0005, 0.65), (0.95, 0.35)])
        with patch.object(dm, "PHASE5C_DETECTION", False):
            asym_p1 = dm._fuse_log_odds([(0.0005, 0.65), (0.95, 0.35)])
        self.assertLess(asym_p5c, asym_p1)
        self.assertAlmostEqual(fused_p5c, 1.0 - dm._fuse_log_odds([(0.9995, 0.50), (0.005, 0.50)]), places=5)
        self.assertGreater(fused_p1, 0.4)

    def test_03_smart_consensus_cascade_and_siglip_isolation(self) -> None:
        """Primary ensemble avoids SigLIP trap; consensus skips ONNX only when Smaug & SwinV2 both agree."""
        fake_smaug = {"model_id": dm.SMAUG_MODEL_ID, "kind": "smaug"}
        fake_swinv2 = {"model_id": dm.SWINV2_MODEL_ID, "kind": "hf_classifier"}
        fake_siglip = {"model_id": dm.SIGLIP_MODEL_ID, "kind": "hf_classifier"}
        fake_art = {"model_id": dm.ART_VIT_MODEL_ID, "kind": "hf_classifier"}
        fake_onnx = {"model_id": dm.ONNX_DUAL_MODEL_ID, "kind": "onnx_dual"}

        with (
            patch.object(dm, "PHASE5C_DETECTION", True),
            patch.object(dm, "DETECTOR_PROFILE", "max"),
            patch.object(dm, "FAST_CASCADE", True),
            patch.object(
                dm,
                "_get_or_load",
                side_effect=lambda k, *a, **kw: {
                    "smaug": fake_smaug,
                    "swinv2": fake_swinv2,
                    "siglip": fake_siglip,
                    "art_vit": fake_art,
                }.get(k),
            ),
            patch.object(dm, "_load_optional_onnx_dual", return_value=fake_onnx),
        ):
            for dom in ("photo", "document", "graphic_text"):
                ids = [d["model_id"] for d, _ in dm._select_ensemble_for_domain(dom)]
                self.assertEqual(ids, [dm.SMAUG_MODEL_ID, dm.SWINV2_MODEL_ID])
                self.assertNotIn(dm.SIGLIP_MODEL_ID, ids)

            # Check live consensus gating end-to-end with mocked model scoring + real CLIP routing
            real_bytes = (BENCH_DIR / "real/real1.jpg").read_bytes()

            def _run_cascade_case(sm_val: float, s2_val: float, onnx_val: float = 0.25) -> list[str]:
                with (
                    patch.object(dm, "_score_smaug_detector", return_value=(sm_val, [sm_val])),
                    patch.object(dm, "_score_hf_detector", return_value=(s2_val, [s2_val])),
                    patch.object(dm, "_score_onnx_dual_detector", return_value=(onnx_val, [onnx_val])),
                    patch.object(dm, "_classify_visual_domain", return_value=("photo", {"photo": 0.99})),
                ):
                    dm.clear_result_cache()
                    r = dm.run_ai_detection(real_bytes, include_heatmaps=False)
                    return [m["model"] for m in r["forensics"]["model_breakdown"]]

            # Consensus real -> skips ONNX
            self.assertEqual(_run_cascade_case(0.001, 0.05), [dm.SMAUG_MODEL_ID, dm.SWINV2_MODEL_ID])
            # Consensus AI -> skips ONNX
            self.assertEqual(_run_cascade_case(0.990, 0.85), [dm.SMAUG_MODEL_ID, dm.SWINV2_MODEL_ID])
            # Disagreement (Khejri pattern: Smaug high, SwinV2 low) -> escalates ONNX
            self.assertIn(dm.ONNX_DUAL_MODEL_ID, _run_cascade_case(0.978, 0.027))
            # Disagreement (ai38 pattern: Smaug low, SwinV2 high) -> escalates ONNX
            self.assertIn(dm.ONNX_DUAL_MODEL_ID, _run_cascade_case(0.002, 0.998))

    def test_04_live_phase5c_fixes_and_watermark_stripped_gemini(self) -> None:
        """Verify live Phase 5c fixes on key failure cases + metadata/watermark-stripped Gemini."""
        wa_27 = next((BENCH_DIR / "real").glob("*22.27.04*"))
        dm.clear_result_cache()
        r_real = dm.run_ai_detection((BENCH_DIR / "real/real1.jpg").read_bytes(), include_heatmaps=False)
        self.assertEqual(r_real["verdict"], "Likely Human")
        self.assertLess(r_real["ai_likelihood"], 0.05)

        dm.clear_result_cache()
        r_wa = dm.run_ai_detection(wa_27.read_bytes(), include_heatmaps=False)
        self.assertEqual(r_wa["verdict"], "Likely Human")
        wa_models = [m["model"] for m in r_wa["forensics"]["model_breakdown"]]
        self.assertNotIn(dm.SIGLIP_MODEL_ID, wa_models)

        dm.clear_result_cache()
        r_ai43 = dm.run_ai_detection((BENCH_DIR / "ai/ai43.webp").read_bytes(), include_heatmaps=False)
        self.assertEqual(r_ai43["verdict"], "Likely AI-generated")
        self.assertGreaterEqual(r_ai43["forensics"]["raw_ai_likelihood"], 0.80)

        gem_path = BENCH_DIR / "ai/Gemini_Generated_Image_462bba804567348c (2).png"
        cropped_png = _strip_metadata_and_crop_bottom_15pct_png(gem_path)
        dm.clear_result_cache()
        r_gem_pure = dm.run_ai_detection(cropped_png, include_heatmaps=False)
        self.assertEqual(r_gem_pure["forensics"]["metadata_signals"]["ai_provenance_tags"], [])
        self.assertFalse(r_gem_pure["forensics"]["metadata_signals"]["c2pa_present"])
        self.assertIn(
            r_gem_pure["verdict"],
            {"Likely AI-generated", "Likely AI-Edited (Retouched Real)"},
        )
        self.assertGreaterEqual(r_gem_pure["ai_likelihood"], 0.62)
        print(
            f"\n[Phase 5c Live Metadata+Watermark-Free Gemini crop85] "
            f"raw={r_gem_pure['forensics']['raw_ai_likelihood']:.4f} "
            f"fin={r_gem_pure['ai_likelihood']:.4f} edit={r_gem_pure['edit_likelihood']:.4f} "
            f"verdict={r_gem_pure['verdict']}",
            flush=True,
        )

    def test_05_rollback_parity_and_phase2_phase3_preservation(self) -> None:
        """APAT_PHASE5C_DETECTION=false restores exact Phase 1 outputs while Phase 2 & 3 stay intact."""
        for rel in ("real/real1.jpg", "ai/ai8.webp"):
            ref = next(r for r in self.smoke_baseline["per_image"] if r["file"] == rel)
            img_bytes = (BENCH_DIR / rel).read_bytes()
            with patch.object(dm, "PHASE5C_DETECTION", False):
                dm.clear_result_cache()
                cur = dm.run_ai_detection(img_bytes, include_heatmaps=True)
            self.assertEqual(cur["verdict"], ref["verdict"])
            self.assertAlmostEqual(cur["ai_likelihood"], ref["ai_likelihood"], delta=1e-6)
            self.assertAlmostEqual(cur["forensics"]["raw_ai_likelihood"], ref["raw_ai_likelihood"], delta=1e-6)
            self.assertEqual(set(cur["heatmaps"].keys()), {"overlay", "ela", "noise", "fft", "spatial_detail"})

        # Phase 3 deep attribution works seamlessly under default active PHASE5C_DETECTION=True
        ai8_bytes = (BENCH_DIR / "ai/ai8.webp").read_bytes()
        deep = dm.compute_deep_attribution(ai8_bytes)
        self.assertTrue(deep["available"])
        self.assertFalse(deep["attribution_analysis"]["is_manipulation_localization"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
