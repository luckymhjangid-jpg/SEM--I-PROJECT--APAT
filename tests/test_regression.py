"""Isolated Phase 1 regression tests for A-PAT.

Runs completely offline with external paid APIs disabled and MySQL/SMTP mocked.
Never modifies production source code, calibration.json, benchmark images, or .env.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# Guard environment BEFORE importing app modules (never read .env or hit network/APIs)
os.environ["APAT_OFFLINE"] = "true"
os.environ["SIGHTENGINE_API_USER"] = ""
os.environ["SIGHTENGINE_API_SECRET"] = ""
os.environ["JWT_SECRET_KEY"] = "phase1-isolated-test-secret-key-32ch!"
os.environ["JWT_ALGORITHM"] = "HS256"
os.environ["JWT_EXPIRE_HOURS"] = "12"
os.environ["SENDER_EMAIL"] = ""
os.environ["SENDER_APP_PASSWORD"] = ""

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
BENCH_DIR = ROOT / "benchmark"
SMOKE_BASELINE_PATH = Path(__file__).resolve().parent / "baselines" / "smoke_baseline.json"
CHECKPOINT_MANIFEST_PATH = Path(__file__).resolve().parent / "_phase1_checkpoint" / "manifest.json"

# Stub dotenv.load_dotenv before importing main so .env is never read during unit tests
if "dotenv" not in sys.modules:
    stub_dotenv = types.ModuleType("dotenv")
    stub_dotenv.load_dotenv = lambda *args, **kwargs: False
    sys.modules["dotenv"] = stub_dotenv
else:
    sys.modules["dotenv"].load_dotenv = lambda *args, **kwargs: False

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import detection_module as dm  # noqa: E402
import ingestion_module as im  # noqa: E402
import main as api_main  # noqa: E402

# Measured repeatability drift on current Windows CPU interpreter was 0.0 across 3 runs;
# 1e-6 enforces tight invariance without loosening to mask real regressions.
FLOAT_TOL = 1e-6


class _FakeDBState:
    def __init__(self) -> None:
        self.users: list[dict] = []
        self.scans: list[dict] = []
        self.next_user_id = 1
        self.next_scan_id = 1


class _FakeCursor:
    def __init__(self, state: _FakeDBState) -> None:
        self.state = state
        self.lastrowid = None
        self._row = None

    def execute(self, query: str, params: tuple = ()) -> None:
        sql = " ".join(query.strip().split()).upper()
        self._row = None

        if sql == "SELECT ID FROM USERS WHERE EMAIL = %S":
            email = params[0]
            hit = next((u for u in self.state.users if u["EMAIL"] == email), None)
            self._row = (hit["ID"],) if hit else None
        elif sql == "SELECT ID FROM USERS WHERE USERNAME = %S":
            uname = params[0]
            hit = next((u for u in self.state.users if u["USERNAME"] == uname), None)
            self._row = (hit["ID"],) if hit else None
        elif sql.startswith("INSERT INTO USERS (USERNAME, EMAIL, PASSWORD_HASH)"):
            uid = self.state.next_user_id
            self.state.next_user_id += 1
            self.state.users.append({
                "ID": uid,
                "USERNAME": params[0],
                "EMAIL": params[1],
                "PASSWORD_HASH": params[2],
                "RESET_CODE": None,
                "RESET_EXPIRES_AT": None,
            })
            self.lastrowid = uid
        elif sql == "SELECT ID, USERNAME, PASSWORD_HASH FROM USERS WHERE EMAIL = %S":
            email = params[0]
            hit = next((u for u in self.state.users if u["EMAIL"] == email), None)
            self._row = (hit["ID"], hit["USERNAME"], hit["PASSWORD_HASH"]) if hit else None
        elif sql.startswith("UPDATE USERS SET RESET_CODE = %S, RESET_EXPIRES_AT = %S WHERE EMAIL = %S"):
            code, exp, email = params
            for u in self.state.users:
                if u["EMAIL"] == email:
                    u["RESET_CODE"] = code
                    u["RESET_EXPIRES_AT"] = exp
        elif sql == "SELECT RESET_CODE, RESET_EXPIRES_AT FROM USERS WHERE EMAIL = %S":
            email = params[0]
            hit = next((u for u in self.state.users if u["EMAIL"] == email), None)
            self._row = (hit["RESET_CODE"], hit["RESET_EXPIRES_AT"]) if hit else None
        elif sql.startswith("UPDATE USERS SET RESET_CODE = NULL, RESET_EXPIRES_AT = NULL WHERE EMAIL = %S"):
            email = params[0]
            for u in self.state.users:
                if u["EMAIL"] == email:
                    u["RESET_CODE"] = None
                    u["RESET_EXPIRES_AT"] = None
        elif sql.startswith("UPDATE USERS SET PASSWORD_HASH = %S, RESET_CODE = NULL, RESET_EXPIRES_AT = NULL WHERE EMAIL = %S"):
            pw_hash, email = params
            for u in self.state.users:
                if u["EMAIL"] == email:
                    u["PASSWORD_HASH"] = pw_hash
                    u["RESET_CODE"] = None
                    u["RESET_EXPIRES_AT"] = None
        elif sql == "SELECT ID, USERNAME, EMAIL FROM USERS WHERE ID = %S":
            uid = int(params[0])
            hit = next((u for u in self.state.users if u["ID"] == uid), None)
            self._row = (hit["ID"], hit["USERNAME"], hit["EMAIL"]) if hit else None
        elif sql == "SELECT SCAN_ID FROM SCANS WHERE USER_ID = %S AND SHA256_HASH = %S":
            uid, sha = int(params[0]), params[1]
            hit = next((s for s in self.state.scans if s["USER_ID"] == uid and s["SHA256_HASH"] == sha), None)
            self._row = (hit["SCAN_ID"],) if hit else None
        elif sql.startswith("INSERT INTO SCANS"):
            sid = self.state.next_scan_id
            self.state.next_scan_id += 1
            self.state.scans.append({
                "SCAN_ID": sid,
                "USER_ID": int(params[0]),
                "SHA256_HASH": params[1],
                "FILENAME": params[2],
                "IMAGE_FORMAT": params[3],
                "DIMENSIONS": params[4],
                "FILE_SIZE_KB": params[5],
            })
            self.lastrowid = sid
        elif sql == "SELECT SCAN_ID FROM SCANS WHERE SCAN_ID = %S AND USER_ID = %S":
            sid, uid = int(params[0]), int(params[1])
            hit = next((s for s in self.state.scans if s["SCAN_ID"] == sid and s["USER_ID"] == uid), None)
            self._row = (hit["SCAN_ID"],) if hit else None
        else:
            raise AssertionError(f"Unexpected SQL query in mock DB: {sql}")

    def fetchone(self):
        return self._row

    def close(self) -> None:
        pass


class _FakeConn:
    def __init__(self, state: _FakeDBState) -> None:
        self.state = state

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.state)

    def commit(self) -> None:
        pass

    def close(self) -> None:
        pass


def _heatmap_hashes(heatmaps: dict[str, str]) -> dict[str, str]:
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in heatmaps.items()}


class APATPhase1RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if SMOKE_BASELINE_PATH.exists():
            cls.smoke_baseline = json.loads(SMOKE_BASELINE_PATH.read_text(encoding="utf-8"))
        else:
            cls.smoke_baseline = None

    def test_01_calibration_configuration_preserved(self) -> None:
        cal_file = APP_DIR / "calibration.json"
        self.assertTrue(cal_file.exists())
        cfg = json.loads(cal_file.read_text(encoding="utf-8"))
        self.assertEqual(cfg["schema_version"], "phase5c-v1")
        self.assertEqual(cfg["ensemble_temperature"], 1.3513)
        self.assertEqual(cfg["ensemble_bias"], 1.4982)
        self.assertEqual(cfg["ai_threshold"], 0.62)
        self.assertEqual(cfg["human_threshold"], 0.36)

        backup_cal = Path(__file__).resolve().parent / "baselines" / "calibration_phase1_backup.json"
        self.assertTrue(backup_cal.exists())
        bcfg = json.loads(backup_cal.read_text(encoding="utf-8"))
        self.assertEqual(bcfg["ensemble_temperature"], 1.4692)
        self.assertEqual(bcfg["ensemble_bias"], 1.0919)
        self.assertEqual(bcfg["ai_threshold"], 0.68)
        self.assertEqual(bcfg["human_threshold"], 0.26)

        expected_domains_p1 = {
            "photo": (0.26, 0.68),
            "illustration": (0.28, 0.70),
            "document": (0.30, 0.72),
            "graphic_text": (0.32, 0.74),
        }
        with patch.object(dm, "PHASE5C_DETECTION", False):
            for dom, (hu, ai) in expected_domains_p1.items():
                temp, bias, ai_t, hu_t, is_cal = dm._load_calibration_params(dom)
                self.assertTrue(is_cal)
                self.assertAlmostEqual(temp, 1.4692, delta=FLOAT_TOL)
                self.assertAlmostEqual(bias, 1.0919, delta=FLOAT_TOL)
                self.assertAlmostEqual(hu_t, hu, delta=FLOAT_TOL)
                self.assertAlmostEqual(ai_t, ai, delta=FLOAT_TOL)

    def test_02_baseline_classification_preservation(self) -> None:
        self.assertIsNotNone(self.smoke_baseline, "Run smoke baseline before regression suite.")
        target_files = {"real/real1.jpg", "ai/ai8.webp", "ai/ai44.png", "ai/ai11.png"}
        ref_records = {r["file"]: r for r in self.smoke_baseline["per_image"] if r["file"] in target_files}
        self.assertEqual(len(ref_records), len(target_files))

        with patch.object(dm, "PHASE5C_DETECTION", False):
            for rel, ref in ref_records.items():
                dm.clear_result_cache()
                res = dm.run_ai_detection((BENCH_DIR / rel).read_bytes(), include_heatmaps=True)
                fx = res["forensics"]
                self.assertEqual(res["verdict"], ref["verdict"], msg=f"Verdict drifted for {rel}")
                self.assertEqual(res["signal_level"], ref["signal_level"])
                self.assertEqual(fx["detected_domain"], ref["detected_domain"])
                self.assertEqual(fx["applied_thresholds"], ref["applied_thresholds"])
                self.assertEqual([m["model"] for m in fx["model_breakdown"]], ref["models_selected"])
                self.assertAlmostEqual(res["ai_likelihood"], ref["ai_likelihood"], delta=FLOAT_TOL)
                self.assertAlmostEqual(fx["raw_ai_likelihood"], ref["raw_ai_likelihood"], delta=FLOAT_TOL)
                self.assertAlmostEqual(res["edit_likelihood"], ref["edit_likelihood"], delta=FLOAT_TOL)
                self.assertAlmostEqual(res["confidence_score"], ref["confidence_score"], delta=FLOAT_TOL)
                self.assertAlmostEqual(fx["reliability_factor"], ref["reliability_factor"], delta=FLOAT_TOL)
                for cur_m, ref_m in zip(fx["model_breakdown"], ref["model_breakdown"]):
                    self.assertEqual(cur_m["model"], ref_m["model"])
                    self.assertAlmostEqual(cur_m["ai_probability"], ref_m["ai_probability"], delta=FLOAT_TOL)

    def test_03_cache_hit_and_cache_miss_parity(self) -> None:
        img_bytes = (BENCH_DIR / "ai/ai8.webp").read_bytes()
        dm.clear_result_cache()
        miss_res = dm.run_ai_detection(img_bytes, include_heatmaps=True)
        self.assertFalse(miss_res["model_info"].get("cache_hit", False))

        hit_res = dm.run_ai_detection(img_bytes, include_heatmaps=True)
        self.assertTrue(hit_res["model_info"].get("cache_hit", False))

        self.assertEqual(miss_res["verdict"], hit_res["verdict"])
        self.assertEqual(miss_res["signal_level"], hit_res["signal_level"])
        self.assertEqual(miss_res["forensics"]["detected_domain"], hit_res["forensics"]["detected_domain"])
        self.assertEqual(miss_res["forensics"]["applied_thresholds"], hit_res["forensics"]["applied_thresholds"])
        self.assertAlmostEqual(miss_res["ai_likelihood"], hit_res["ai_likelihood"], delta=FLOAT_TOL)
        self.assertAlmostEqual(miss_res["edit_likelihood"], hit_res["edit_likelihood"], delta=FLOAT_TOL)
        self.assertAlmostEqual(miss_res["confidence_score"], hit_res["confidence_score"], delta=FLOAT_TOL)
        self.assertEqual(miss_res["forensics"]["heatmap_analysis"], hit_res["forensics"]["heatmap_analysis"])
        self.assertEqual(_heatmap_hashes(miss_res["heatmaps"]), _heatmap_hashes(hit_res["heatmaps"]))

    def test_04_include_heatmaps_true_vs_false_parity(self) -> None:
        img_bytes = (BENCH_DIR / "ai/ai8.webp").read_bytes()
        dm.clear_result_cache()
        with_hm = dm.run_ai_detection(img_bytes, include_heatmaps=True)

        dm.clear_result_cache()
        no_hm = dm.run_ai_detection(img_bytes, include_heatmaps=False)
        self.assertEqual(no_hm["heatmaps"], {})
        deferred_hm = dm.render_heatmaps(no_hm["heatmap_token"])

        self.assertEqual(with_hm["verdict"], no_hm["verdict"])
        self.assertEqual(with_hm["signal_level"], no_hm["signal_level"])
        self.assertEqual(with_hm["probabilities"], no_hm["probabilities"])
        self.assertEqual(with_hm["forensics"]["detected_domain"], no_hm["forensics"]["detected_domain"])
        self.assertEqual(with_hm["forensics"]["applied_thresholds"], no_hm["forensics"]["applied_thresholds"])
        self.assertEqual(with_hm["forensics"]["model_breakdown"], no_hm["forensics"]["model_breakdown"])
        self.assertEqual(with_hm["forensics"]["heatmap_analysis"], no_hm["forensics"]["heatmap_analysis"])
        self.assertEqual(_heatmap_hashes(with_hm["heatmaps"]), _heatmap_hashes(deferred_hm))

    def test_05_repeated_inference_consistency(self) -> None:
        img_bytes = (BENCH_DIR / "real/WhatsApp Image 2026-12-26 at 22.26.48.jpeg").read_bytes()
        dm.clear_result_cache()
        r1 = dm.run_ai_detection(img_bytes, include_heatmaps=True)
        dm.clear_result_cache()
        r2 = dm.run_ai_detection(img_bytes, include_heatmaps=True)

        self.assertEqual(r1["verdict"], r2["verdict"])
        self.assertEqual(r1["forensics"]["detected_domain"], r2["forensics"]["detected_domain"])
        self.assertAlmostEqual(r1["ai_likelihood"], r2["ai_likelihood"], delta=FLOAT_TOL)
        self.assertAlmostEqual(r1["forensics"]["raw_ai_likelihood"], r2["forensics"]["raw_ai_likelihood"], delta=FLOAT_TOL)
        self.assertAlmostEqual(r1["edit_likelihood"], r2["edit_likelihood"], delta=FLOAT_TOL)
        self.assertEqual(_heatmap_hashes(r1["heatmaps"]), _heatmap_hashes(r2["heatmaps"]))

    def test_06_domain_routing_and_weights(self) -> None:
        fake_detectors = {
            "smaug": {"model_id": dm.SMAUG_MODEL_ID, "kind": "smaug"},
            "art_vit": {"model_id": dm.ART_VIT_MODEL_ID, "kind": "hf_classifier"},
            "siglip": {"model_id": dm.SIGLIP_MODEL_ID, "kind": "hf_classifier"},
            "swinv2": {"model_id": dm.SWINV2_MODEL_ID, "kind": "hf_classifier"},
            "swin": {"model_id": dm.SWIN_MODEL_ID, "kind": "hf_classifier"},
        }
        fake_onnx = {"model_id": dm.ONNX_DUAL_MODEL_ID, "kind": "onnx_dual"}

        with (
            patch.object(dm, "_get_or_load", side_effect=lambda k, *a, **kw: fake_detectors.get(k)),
            patch.object(dm, "_load_optional_onnx_dual", return_value=fake_onnx),
            patch.object(dm, "DETECTOR_PROFILE", "max"),
            patch.object(dm, "FAST_CASCADE", True),
            patch.object(dm, "PHASE5C_DETECTION", False),
        ):
            photo_ens = dm._select_ensemble_for_domain("photo")
            self.assertEqual([(d["model_id"], round(w, 4)) for d, w in photo_ens], [(dm.SMAUG_MODEL_ID, 1.0)])

            ill_ens = dm._select_ensemble_for_domain("illustration")
            self.assertEqual([(d["model_id"], round(w, 4)) for d, w in ill_ens], [
                (dm.SMAUG_MODEL_ID, 0.55),
                (dm.ART_VIT_MODEL_ID, 0.45),
            ])

            doc_ens = dm._select_ensemble_for_domain("document")
            self.assertEqual([(d["model_id"], round(w, 4)) for d, w in doc_ens], [
                (dm.SMAUG_MODEL_ID, 0.6),
                (dm.SIGLIP_MODEL_ID, 0.4),
            ])

            gfx_ens = dm._select_ensemble_for_domain("graphic_text")
            self.assertEqual([(d["model_id"], round(w, 4)) for d, w in gfx_ens], [(dm.SMAUG_MODEL_ID, 1.0)])

        with (
            patch.object(dm, "_get_or_load", side_effect=lambda k, *a, **kw: fake_detectors.get(k)),
            patch.object(dm, "_load_optional_onnx_dual", return_value=fake_onnx),
            patch.object(dm, "DETECTOR_PROFILE", "max"),
            patch.object(dm, "PHASE5C_DETECTION", True),
        ):
            with patch.object(dm, "FAST_CASCADE", True):
                self.assertEqual([(d["model_id"], round(w, 4)) for d, w in dm._select_ensemble_for_domain("photo")], [
                    (dm.SMAUG_MODEL_ID, 0.7143),
                    (dm.SWINV2_MODEL_ID, 0.2857),
                ])
                self.assertEqual([(d["model_id"], round(w, 4)) for d, w in dm._select_ensemble_for_domain("illustration")], [
                    (dm.SMAUG_MODEL_ID, 0.5),
                    (dm.ART_VIT_MODEL_ID, 0.35),
                    (dm.SWINV2_MODEL_ID, 0.15),
                ])
            with patch.object(dm, "FAST_CASCADE", False):
                self.assertEqual([(d["model_id"], round(w, 4)) for d, w in dm._select_ensemble_for_domain("photo")], [
                    (dm.SMAUG_MODEL_ID, 0.5),
                    (dm.ONNX_DUAL_MODEL_ID, 0.3),
                    (dm.SWINV2_MODEL_ID, 0.2),
                ])
                self.assertEqual([(d["model_id"], round(w, 4)) for d, w in dm._select_ensemble_for_domain("document")], [
                    (dm.SMAUG_MODEL_ID, 0.5),
                    (dm.ONNX_DUAL_MODEL_ID, 0.3),
                    (dm.SWINV2_MODEL_ID, 0.2),
                ])

        # Live CLIP visual domain router sanity check on real photo
        with Image.open(BENCH_DIR / "real/real1.jpg") as im_real:
            domain, scores = dm._classify_visual_domain(im_real.convert("RGB"))
            self.assertEqual(domain, "photo")
            self.assertIn("photo", scores)

        # Synthetic UI-like card screenshot must still classify into valid _DOMAIN_KEYS
        ui_img = Image.new("RGB", (640, 480), (242, 246, 252))
        d = ImageDraw.Draw(ui_img)
        d.rectangle([20, 20, 620, 72], fill=(22, 49, 68))
        d.rectangle([40, 110, 280, 430], fill=(255, 255, 255), outline=(200, 210, 225))
        d.rectangle([310, 110, 600, 430], fill=(255, 255, 255), outline=(200, 210, 225))
        ui_domain, _ = dm._classify_visual_domain(ui_img)
        self.assertIn(ui_domain, dm._DOMAIN_KEYS)

    def test_07_image_ingestion_module_contracts(self) -> None:
        real_bytes = (BENCH_DIR / "real/real1.jpg").read_bytes()
        meta = im.process_ingested_image(real_bytes, "image/jpeg", "../../dir/real1.jpg")
        self.assertEqual(meta["filename"], "real1.jpg")
        self.assertEqual(meta["format"], "JPEG")
        self.assertEqual(meta["sha256_hash"], hashlib.sha256(real_bytes).hexdigest())
        self.assertGreater(meta["size_kb"], 0)
        self.assertIn("x", meta["dimensions"])

        rgba_bytes = (BENCH_DIR / "ai/ai44.png").read_bytes()
        meta_rgba = im.process_ingested_image(rgba_bytes, "image/png", "")
        self.assertEqual(meta_rgba["filename"], "clipboard_paste.png")
        self.assertEqual(meta_rgba["format"], "PNG")
        self.assertEqual(meta_rgba["color_mode"], "RGBA")

        with self.assertRaises(api_main.HTTPException) as ctx_empty:
            im.process_ingested_image(b"", "image/jpeg", "empty.jpg")
        self.assertEqual(ctx_empty.exception.status_code, 400)

        with self.assertRaises(api_main.HTTPException) as ctx_big:
            im.process_ingested_image(b"x" * (im.MAX_FILE_SIZE_BYTES + 1), "image/jpeg", "big.jpg")
        self.assertEqual(ctx_big.exception.status_code, 400)

        with self.assertRaises(api_main.HTTPException) as ctx_mime:
            im.process_ingested_image(real_bytes, "image/gif", "anim.gif")
        self.assertEqual(ctx_mime.exception.status_code, 400)

        with self.assertRaises(api_main.HTTPException) as ctx_corrupt:
            im.process_ingested_image(b"not-an-image", "image/jpeg", "bad.jpg")
        self.assertEqual(ctx_corrupt.exception.status_code, 400)

    def test_08_api_contracts_auth_ingest_detect_isolated(self) -> None:
        fake_db = _FakeDBState()
        sent_otps: list[tuple[str, str]] = []
        api_main.SCAN_RAM_CACHE.clear()
        api_main.SCAN_PROGRESS.clear()

        with (
            patch.object(api_main, "get_db_connection", side_effect=lambda: _FakeConn(fake_db)),
            patch.object(api_main, "send_otp_email", side_effect=lambda e, o: sent_otps.append((e, o))),
            patch.object(api_main, "trigger_background_warmup", lambda: None),
        ):
            client = TestClient(api_main.app)

            # Static pages & health
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/test.css").status_code, 200)
            self.assertEqual(client.get("/script.js").status_code, 200)

            # Unauthenticated profile rejected
            self.assertEqual(client.get("/profile").status_code, 401)

            # Register -> Login (cookie mode) -> Profile -> Forgot/Reset password -> Login with new password
            reg = client.post("/register", json={
                "username": "alice_test",
                "email": "alice@example.org",
                "password": "Password123!",
                "confirm_password": "Password123!",
            })
            self.assertEqual(reg.status_code, 200)

            login = client.post("/login", json={"email": "alice@example.org", "password": "Password123!"})
            self.assertEqual(login.status_code, 200)
            self.assertEqual(login.json()["auth_mode"], "cookie")
            self.assertIn(api_main.ACCESS_COOKIE_NAME, login.cookies)

            prof = client.get("/profile")
            self.assertEqual(prof.status_code, 200)
            self.assertEqual(prof.json()["username"], "alice_test")

            # OTP flow (mocked SMTP)
            fp = client.post("/forgot-password", json={"email": "alice@example.org"})
            self.assertEqual(fp.status_code, 200)
            self.assertEqual(len(sent_otps), 1)
            rp = client.post("/reset-password", json={
                "email": "alice@example.org",
                "code": sent_otps[0][1],
                "new_password": "NewPassword456!",
            })
            self.assertEqual(rp.status_code, 200)

            # Ingest -> Detect real fast image -> Verify full schema keys & cross-user ownership block
            img_bytes = (BENCH_DIR / "ai/ai8.webp").read_bytes()
            ing = client.post("/ingest/file", files={"file": ("ai8.webp", img_bytes, "image/webp")})
            self.assertEqual(ing.status_code, 200)
            scan_id = ing.json()["scan_id"]
            self.assertIn(scan_id, api_main.SCAN_RAM_CACHE)

            det = client.post(f"/detect/{scan_id}")
            self.assertEqual(det.status_code, 200)
            payload = det.json()
            for req_key in (
                "scan_id", "verdict", "confidence_score", "ai_likelihood", "edit_likelihood",
                "signal_level", "probabilities", "attribution", "heatmaps", "heatmap_token",
                "forensics", "model_info",
            ):
                self.assertIn(req_key, payload)
            expected_hm_keys = {"overlay", "ela", "noise", "fft", "spatial_detail"} if dm.ENHANCED_FORENSIC_VIZ else {"overlay", "ela", "noise", "fft"}
            self.assertEqual(set(payload["heatmaps"].keys()), expected_hm_keys)

            st = client.get(f"/detect/{scan_id}/status")
            self.assertEqual(st.status_code, 200)
            self.assertFalse(st.json()["active"])

            # Second user cannot access user 1's scan
            client2 = TestClient(api_main.app)
            self.assertEqual(client2.post("/register", json={
                "username": "bob_test",
                "email": "bob@example.org",
                "password": "Password123!",
                "confirm_password": "Password123!",
            }).status_code, 200)
            self.assertEqual(client2.post("/login", json={
                "email": "bob@example.org",
                "password": "Password123!",
            }).status_code, 200)
            self.assertEqual(client2.post(f"/detect/{scan_id}").status_code, 404)

            # Logout clears cookie
            self.assertEqual(client.post("/logout").status_code, 200)

    def test_09_frontend_markup_and_benchmark_integrity(self) -> None:
        html = (APP_DIR / "test.html").read_text(encoding="utf-8")
        js = (APP_DIR / "script.js").read_text(encoding="utf-8")
        for marker in (
            'data-map="overlay"',
            'data-map="ela"',
            'data-map="noise"',
            'data-map="fft"',
            'data-map="spatial_detail"',
            'id="heatmapStage"',
            'id="heatmapOpacity"',
            'id="compareOrigBtn"',
        ):
            self.assertIn(marker, html)
        for endpoint in ("/register", "/login", "/ingest/file", "/detect/"):
            self.assertIn(endpoint, js)

        # Phase-aware integrity: Phase 1 & Phase 5c checkpoints and protected files stay untouched,
        # while only explicitly authorized Phase 2/3/5c extension files may differ.
        phase_authorized_changes = {
            "app/calibration.json",
            "app/detection_module.py",
            "app/main.py",
            "app/test.html",
            "app/script.js",
        }
        if CHECKPOINT_MANIFEST_PATH.exists():
            manifest = json.loads(CHECKPOINT_MANIFEST_PATH.read_text(encoding="utf-8"))
            self.assertEqual(manifest["benchmark_file_count"], 137)
            for rel_deleted in ("Frontend/script.js", "Frontend/test.css", "Frontend/test.html"):
                self.assertFalse((ROOT / rel_deleted).exists(), msg=f"Deleted state altered: {rel_deleted}")

            snap_root = CHECKPOINT_MANIFEST_PATH.parent / "source_snapshot"
            for rel_src, info in manifest["source_files"].items():
                snap_copy = snap_root / rel_src
                self.assertTrue(snap_copy.exists(), msg=f"Checkpoint snapshot copy missing: {rel_src}")
                self.assertEqual(
                    hashlib.sha256(snap_copy.read_bytes()).hexdigest(),
                    info["sha256"],
                    msg=f"Checkpoint snapshot altered: {rel_src}",
                )
                if rel_src not in phase_authorized_changes:
                    p = ROOT / rel_src
                    self.assertTrue(p.exists(), msg=f"Protected file missing: {rel_src}")
                    cur_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    self.assertEqual(cur_sha, info["sha256"], msg=f"Protected file altered outside authorized scope: {rel_src}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
