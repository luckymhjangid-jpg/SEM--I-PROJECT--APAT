"""
A-PAT AI image detector (optimized, single file).

Drop-in replacement: the public API is unchanged
    run_ai_detection(image_bytes, progress_cb=None) -> dict
    trigger_background_warmup() -> None
and two optional additions
    run_ai_detection(..., include_heatmaps=False)  +  render_heatmaps(token)
    clear_result_cache()

Optimizations that do NOT change scores:
  1. CLIP domain router: text embeddings computed once (not on every image).
  2. ELA / noise / FFT forensics and the Sightengine call run in a thread pool
     while the neural models run.
  3. One detection at a time (semaphore) so concurrent uploads do not fight
     over the same CPU cores.
  4. Result cache keyed by SHA-256 of the file + a configuration fingerprint.
  5. Warm-up also runs one dummy inference; optional fully-offline HF mode.
  6. Failed model loads are retried after a cool-down instead of being
     disabled until restart.
  7. Heatmaps can be rendered later (include_heatmaps=False) to return the
     verdict sooner.
  8. calibration.json is re-read only when the file changes; Smaug crop
     setting is read once; bytes blobs are skipped during metadata scanning.

Calibrated photo-domain & studio-portrait routing fixes:
  - Studio portraits on plain backgrounds stay in Domain: Photo (instead of Illustration).
  - When ONNX Dual (SigLIP2 + DINOv2-Large) is available in Photo mode, fast cascade
    runs Smaug first and escalates directly to ONNX Dual on borderline scores or smooth
    synthetic textures, skipping Ateeqq SigLIP false positives on mirror/glare/haze shots.
  - Majority consensus guard prevents a lone outlier vote (3+ models) from pulling
    agreeing detectors into Artificial Uncertain bands.
"""

import base64
import copy
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Match the 4 P-cores on Intel Core Ultra 5 225H (override via env var to test 4 vs 10 vs 12)
_CPU_THREADS = int(os.getenv("APAT_CPU_THREADS", "4"))
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Set APAT_OFFLINE=true once all models are downloaded: removes Hub network checks.
if os.getenv("APAT_OFFLINE", "false").lower() in {"1", "true", "yes"}:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import ExifTags, Image, ImageFilter, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    CLIPModel,
    CLIPProcessor,
)

logger = logging.getLogger(__name__)

# Run cleanly on CPU (laptops without NVIDIA CUDA GPUs)
DEVICE = torch.device("cpu")
torch.set_num_threads(_CPU_THREADS)

# Photo-domain models
SMAUG_MODEL_ID = os.getenv("AI_DETECTOR_SMAUG_MODEL", "abacusai/Smaug-AI-Image-Detector")
ONNX_DUAL_MODEL_ID = os.getenv("AI_DETECTOR_ONNX_DUAL_MODEL", "kilianssl/ai-picture-detector")
SIGLIP_MODEL_ID = os.getenv("AI_DETECTOR_SIGLIP_MODEL", "Ateeqq/ai-vs-human-image-detector")
SWINV2_MODEL_ID = os.getenv("AI_DETECTOR_SWINV2_MODEL", "haywoodsloan/ai-image-detector-dev-deploy")
SWIN_MODEL_ID = os.getenv("AI_DETECTOR_SWIN_MODEL", "Smogy/SMOGY-Ai-images-detector")

# Art / illustration-domain model (prevents photo detectors false-flagging 2D art as 99% AI)
ART_VIT_MODEL_ID = os.getenv("AI_DETECTOR_ART_MODEL", "legekka/AI-Anime-Image-Detector-ViT")

# Zero-shot visual domain router (photo vs 2D art vs graphic/screenshot)
CLIP_DOMAIN_MODEL_ID = os.getenv("AI_DETECTOR_CLIP_DOMAIN_MODEL", "openai/clip-vit-base-patch32")
ENABLE_DOMAIN_ROUTING = os.getenv("AI_DETECTOR_DOMAIN_ROUTING", "true").lower() in {"1", "true", "yes"}

# Optional commercial boost (Sightengine free tier: 2,000 checks/month)
SIGHTENGINE_API_USER = os.getenv("SIGHTENGINE_API_USER", "").strip()
SIGHTENGINE_API_SECRET = os.getenv("SIGHTENGINE_API_SECRET", "").strip()

DETECTOR_PROFILE = os.getenv("AI_DETECTOR_PROFILE", "max").strip().lower()
FAST_CASCADE = os.getenv("AI_DETECTOR_FAST_CASCADE", "true").lower() in {"1", "true", "yes"}
FULL_TTA = os.getenv("AI_DETECTOR_FULL_TTA", "false").lower() in {"1", "true", "yes"}
TEMPERATURE = max(0.5, float(os.getenv("DETECTOR_TEMPERATURE", "1.25")))
ENSEMBLE_TEMPERATURE = max(0.5, float(os.getenv("DETECTOR_ENSEMBLE_TEMP", "1.35")))
ENSEMBLE_BIAS = float(os.getenv("DETECTOR_ENSEMBLE_BIAS", "0.0"))
CALIBRATION_PATH = Path(
    os.getenv("DETECTOR_CALIBRATION_FILE", str(Path(__file__).resolve().with_name("calibration.json")))
)

# Read once (was re-read from the environment on every Smaug call)
_SMAUG_CROPS = os.getenv("AI_DETECTOR_SMAUG_CROPS", "1").strip()

# Performance / caching settings
RESULT_CACHE_SIZE = max(0, int(os.getenv("APAT_RESULT_CACHE_SIZE", "64")))
HEATMAP_STATE_SIZE = max(1, int(os.getenv("APAT_HEATMAP_STATE_SIZE", "24")))
LOAD_RETRY_SECONDS = max(0, int(os.getenv("APAT_LOAD_RETRY_SECONDS", "300")))
RESULT_VERSION = os.getenv("APAT_RESULT_VERSION", "5")  # bump manually to invalidate cached results

AI_THRESHOLD = 0.68
HUMAN_THRESHOLD = 0.32
DOMAIN_THRESHOLDS: dict[str, tuple[float, float]] = {
    "photo": (HUMAN_THRESHOLD, AI_THRESHOLD),
    "illustration": (0.34, 0.70),
    "document": (0.36, 0.72),
    "graphic_text": (0.38, 0.74),
}

_DOMAIN_PROMPTS = [
    "a camera photograph or studio portrait of people, indoor room, outdoor street, animals, or real-world objects",
    "a close-up photograph of a handwritten paper notebook page, textbook, or printed form",
    "a 2D anime, cartoon, manga, comic illustration, or digital painting artwork",
    "a computer desktop, mobile app, or web browser user interface screenshot",
]
_DOMAIN_KEYS = ("photo", "document", "illustration", "graphic_text")

_MODEL_LOCK = threading.Lock()
_LOADED_POOL: dict[str, Any] = {}
_FAILED_AT: dict[str, float] = {}
_LOAD_WARNINGS: list[str] = []
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False

# One detection at a time: concurrent runs would share the same few CPU threads and all slow down.
_DETECT_SEM = threading.BoundedSemaphore(1)
# Helper pool for work that overlaps with neural inference (forensics, network call).
_AUX_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apat-aux")

_RESULT_CACHE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_RESULT_LOCK = threading.Lock()
_HEATMAP_STATE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_HEATMAP_LOCK = threading.Lock()
_CAL_CACHE: dict[str, Any] = {"mtime": None, "cfg": None}

_AI_METADATA_MARKERS = {
    "trainedalgorithmicmedia": "IPTC DigitalSourceType: Trained Algorithmic Media",
    "compositewithtrainedalgorithmicmedia": "IPTC DigitalSourceType: Composite AI Media",
    "comfyui": "ComfyUI workflow metadata",
    "automatic1111": "AUTOMATIC1111 / Stable Diffusion parameters",
    "stable diffusion": "Stable Diffusion generation metadata",
    "midjourney": "Midjourney metadata tag",
    "dall-e": "DALL-E metadata tag",
    "gpt-image": "OpenAI GPT-Image metadata tag",
    "adobe firefly": "Adobe Firefly AI tag",
    "synthid": "SynthID watermark marker",
    "novelai": "NovelAI generation metadata",
}

_EDITOR_SOFTWARE_MARKERS = {
    "adobe photoshop": "Adobe Photoshop",
    "photoshop express": "Photoshop Express",
    "adobe lightroom": "Adobe Lightroom",
    "lightroom": "Adobe Lightroom",
    "snapseed": "Google Snapseed",
    "picsart": "PicsArt",
    "gimp": "GIMP",
    "canva": "Canva",
    "affinity photo": "Affinity Photo",
    "pixelmator": "Pixelmator",
    "photopea": "Photopea",
    "capture one": "Capture One",
    "darktable": "darktable",
    "rawtherapee": "RawTherapee",
    "vsco": "VSCO",
    "camera raw": "Adobe Camera Raw",
    "pixlr": "Pixlr",
    "inshot": "InShot",
    "meitu": "Meitu",
}

_AI_EDIT_MARKERS = {
    "remini": "Remini AI Enhancer",
    "magic eraser": "Magic Eraser AI",
    "generative fill": "Photoshop Generative Fill",
    "topaz": "Topaz AI",
}


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def _resolve_label_indices(id2label: dict[Any, str], model_id: str) -> tuple[int, int]:
    """Resolve (real_idx, ai_idx) safely using token matching on config.id2label."""
    ai_idx = None
    real_idx = None
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        tokens = set(re.split(r"[^a-z0-9]+", str(raw_name).strip().lower()))
        if tokens & {"ai", "artificial", "synthetic", "fake", "generated", "deepfake"}:
            ai_idx = idx
        elif tokens & {"hum", "human", "real", "realism", "authentic", "camera", "natural"}:
            real_idx = idx

    if ai_idx is None or real_idx is None:
        raise ValueError(f"Unsupported id2label mapping for {model_id}: {id2label}")
    return real_idx, ai_idx


def _hf_load(loader_fn, *args, **kwargs):
    """Load from local Hugging Face cache first to skip Hub HTTP requests when already cached."""
    try:
        return loader_fn(*args, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(*args, **kwargs)


def _load_hf_classifier(model_id: str) -> dict[str, Any]:
    processor = _hf_load(AutoImageProcessor.from_pretrained, model_id)
    model = _hf_load(AutoModelForImageClassification.from_pretrained, model_id).to(DEVICE)
    model.eval()
    real_idx, ai_idx = _resolve_label_indices(model.config.id2label, model_id)
    return {
        "kind": "hf_classifier",
        "model_id": model_id,
        "processor": processor,
        "model": model,
        "real_idx": real_idx,
        "ai_idx": ai_idx,
    }


def _load_smaug_detector(model_id: str) -> dict[str, Any]:
    repo_path = _hf_load(snapshot_download, model_id)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    module_file = Path(repo_path) / "smaug_image_detect.py"
    if not module_file.exists():
        raise FileNotFoundError(f"smaug_image_detect.py not found in {repo_path}")

    spec = importlib.util.spec_from_file_location("smaug_image_detect", module_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {module_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    detector = module.SmaugImageDetect.from_pretrained(repo_path)
    return {
        "kind": "smaug",
        "model_id": model_id,
        "detector": detector,
    }


def _load_onnx_dual_detector(model_id: str) -> dict[str, Any]:
    """Load INT8 ONNX SigLIP2 + DINOv2-Large frontier detector (requires onnxruntime >= 1.31)."""
    import onnxruntime as ort  # type: ignore[import-not-found]

    siglip_path = _hf_load(hf_hub_download, repo_id=model_id, filename="siglip.int8.onnx")
    dino_path = _hf_load(hf_hub_download, repo_id=model_id, filename="dino.int8.onnx")
    head_path = _hf_load(hf_hub_download, repo_id=model_id, filename="head.onnx")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return {
        "kind": "onnx_dual",
        "model_id": model_id,
        "siglip_session": ort.InferenceSession(siglip_path, sess_options=opts, providers=["CPUExecutionProvider"]),
        "dino_session": ort.InferenceSession(dino_path, sess_options=opts, providers=["CPUExecutionProvider"]),
        "head_session": ort.InferenceSession(head_path, sess_options=opts, providers=["CPUExecutionProvider"]),
    }


def _load_clip_router(model_id: str) -> dict[str, Any]:
    processor = _hf_load(CLIPProcessor.from_pretrained, model_id)
    model = _hf_load(CLIPModel.from_pretrained, model_id).to(DEVICE)
    model.eval()

    # Optimization 1: the four domain prompts never change, so encode them once.
    text_emb = None
    try:
        with torch.inference_mode():
            text_inputs = processor(text=_DOMAIN_PROMPTS, return_tensors="pt", padding=True)
            text_inputs = {k: v.to(DEVICE) for k, v in text_inputs.items()}
            emb = model.get_text_features(**text_inputs)
            if isinstance(emb, torch.Tensor) and emb.dim() == 2:
                text_emb = emb / emb.norm(dim=-1, keepdim=True)
    except Exception as exc:
        logger.warning("CLIP text-embedding cache unavailable (%s); using full CLIP forward.", exc)

    return {
        "kind": "clip_router",
        "model_id": model_id,
        "processor": processor,
        "model": model,
        "text_emb": text_emb,
    }


def _get_or_load(cache_key: str, loader_fn, model_id: str) -> dict[str, Any] | None:
    """Thread-safe lazy cache; failed loads are retried after LOAD_RETRY_SECONDS."""
    cached = _LOADED_POOL.get(cache_key)
    if cached is not None:
        return cached
    if cache_key in _LOADED_POOL and (time.time() - _FAILED_AT.get(cache_key, 0.0)) < LOAD_RETRY_SECONDS:
        return None

    with _MODEL_LOCK:
        cached = _LOADED_POOL.get(cache_key)
        if cached is not None:
            return cached
        if cache_key in _LOADED_POOL and (time.time() - _FAILED_AT.get(cache_key, 0.0)) < LOAD_RETRY_SECONDS:
            return None
        try:
            loaded = loader_fn(model_id)
            _LOADED_POOL[cache_key] = loaded
            _FAILED_AT.pop(cache_key, None)
            return loaded
        except Exception as exc:
            msg = f"{model_id} skipped ({type(exc).__name__}: {exc})"
            logger.warning(msg)
            if msg not in _LOAD_WARNINGS:
                _LOAD_WARNINGS.append(msg)
            _LOADED_POOL[cache_key] = None
            _FAILED_AT[cache_key] = time.time()
            return None


def _classify_visual_domain(rgb_img: Image.Image) -> tuple[str, dict[str, float]]:
    """Detect whether the image is a camera/photorealistic scene vs 2D art/illustration vs graphic."""
    if not ENABLE_DOMAIN_ROUTING:
        return "photo", {"photo": 1.0, "document": 0.0, "illustration": 0.0, "graphic_text": 0.0}

    router = _get_or_load("clip_router", _load_clip_router, CLIP_DOMAIN_MODEL_ID)
    if router is None:
        return "photo", {"photo": 1.0, "document": 0.0, "illustration": 0.0, "graphic_text": 0.0}

    w, h = rgb_img.size
    min_dim = min(w, h)
    cx0, cy0 = (w - min_dim) // 2, (h - min_dim) // 2
    center_sq = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))
    if min_dim > 256:
        center_sq = center_sq.resize((224, 224), Image.Resampling.BILINEAR)

    text_emb = router.get("text_emb")
    if text_emb is not None:
        pixel_values = router["processor"](images=center_sq, return_tensors="pt")["pixel_values"].to(DEVICE)
        with torch.inference_mode():
            img_emb = router["model"].get_image_features(pixel_values=pixel_values)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            logits = router["model"].logit_scale.exp() * (img_emb @ text_emb.T)
            probs = torch.softmax(logits[0], dim=-1)
    else:
        inputs = router["processor"](
            text=_DOMAIN_PROMPTS,
            images=center_sq,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = router["model"](**inputs).logits_per_image[0]
            probs = torch.softmax(logits, dim=-1)

    domain_scores = {
        key: round(float(probs[i].item()), 4) for i, key in enumerate(_DOMAIN_KEYS)
    }
    photo_score = domain_scores["photo"]
    if domain_scores["illustration"] >= 0.55 and (domain_scores["illustration"] - photo_score) >= 0.20:
        best_domain = "illustration"
    elif domain_scores["document"] >= 0.60 and (domain_scores["document"] - photo_score) >= 0.25:
        best_domain = "document"
    elif domain_scores["graphic_text"] >= 0.55 and (domain_scores["graphic_text"] - photo_score) >= 0.18:
        best_domain = "graphic_text"
    else:
        best_domain = "photo"
    return best_domain, domain_scores


def _load_optional_onnx_dual() -> dict[str, Any] | None:
    """Load frontier SigLIP2+DINOv2 ONNX detector when profile='max' and onnxruntime is installed."""
    if DETECTOR_PROFILE != "max" or importlib.util.find_spec("onnxruntime") is None:
        return None
    return _get_or_load("onnx_dual", _load_onnx_dual_detector, ONNX_DUAL_MODEL_ID)


def _select_ensemble_for_domain(domain: str) -> list[tuple[dict[str, Any], float]]:
    """Route to domain-appropriate models so photo-only or sdxl models don't misfire."""
    weighted_models: list[tuple[dict[str, Any], float]] = []

    smaug = _get_or_load("smaug", _load_smaug_detector, SMAUG_MODEL_ID) if DETECTOR_PROFILE == "max" else None

    if domain == "illustration":
        art_vit = _get_or_load("art_vit", _load_hf_classifier, ART_VIT_MODEL_ID)
        onnx_dual = None if FAST_CASCADE else _load_optional_onnx_dual()
        for det, w in ((smaug, 0.55), (art_vit, 0.45), (onnx_dual, 0.25)):
            if det is not None:
                weighted_models.append((det, w))
        if len(weighted_models) < 2 and FAST_CASCADE:
            onnx_dual = _load_optional_onnx_dual()
            if onnx_dual is not None:
                weighted_models.append((onnx_dual, 0.35))
        if len(weighted_models) < 2:
            siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
            if siglip is not None:
                weighted_models.append((siglip, 0.15))
    elif domain == "document":
        siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
        if smaug is not None:
            weighted_models.append((smaug, 0.60))
            if siglip is not None:
                weighted_models.append((siglip, 0.40))
        elif siglip is not None:
            weighted_models.append((siglip, 1.0))
    elif domain == "graphic_text":
        if FAST_CASCADE and smaug is not None:
            weighted_models.append((smaug, 1.0))
        else:
            onnx_dual = _load_optional_onnx_dual()
            if smaug is not None and onnx_dual is not None:
                weighted_models.append((smaug, 0.70))
                weighted_models.append((onnx_dual, 0.30))
            elif smaug is not None:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                weighted_models.append((smaug, 0.85))
                if siglip is not None:
                    weighted_models.append((siglip, 0.15))
            else:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                swinv2 = _get_or_load("swinv2", _load_hf_classifier, SWINV2_MODEL_ID)
                if siglip is not None:
                    weighted_models.append((siglip, 0.60))
                if swinv2 is not None:
                    weighted_models.append((swinv2, 0.40))
    else:
        onnx_dual = _load_optional_onnx_dual()
        if FAST_CASCADE and smaug is not None:
            if onnx_dual is not None:
                # Run Smaug alone first and escalate directly to ONNX Dual when borderline or anomalous,
                # avoiding Ateeqq SigLIP false positives on mirrors, stainless-steel glare, or haze.
                weighted_models.append((smaug, 1.0))
            else:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                if siglip is not None:
                    weighted_models.append((smaug, 0.72))
                    weighted_models.append((siglip, 0.28))
                else:
                    weighted_models.append((smaug, 1.0))
        else:
            if smaug is not None and onnx_dual is not None:
                weighted_models.append((smaug, 0.55))
                weighted_models.append((onnx_dual, 0.45))
            elif smaug is not None:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                swin = _get_or_load("swin", _load_hf_classifier, SWIN_MODEL_ID)
                weighted_models.append((smaug, 0.68))
                if siglip is not None:
                    weighted_models.append((siglip, 0.16))
                if swin is not None:
                    weighted_models.append((swin, 0.16))
            elif onnx_dual is not None:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                swin = _get_or_load("swin", _load_hf_classifier, SWIN_MODEL_ID)
                weighted_models.append((onnx_dual, 0.55))
                if siglip is not None:
                    weighted_models.append((siglip, 0.25))
                if swin is not None:
                    weighted_models.append((swin, 0.20))
            else:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                swinv2 = _get_or_load("swinv2", _load_hf_classifier, SWINV2_MODEL_ID)
                swin = _get_or_load("swin", _load_hf_classifier, SWIN_MODEL_ID)
                if siglip is not None:
                    weighted_models.append((siglip, 0.50))
                if swinv2 is not None:
                    weighted_models.append((swinv2, 0.30))
                if swin is not None:
                    weighted_models.append((swin, 0.20))

    if not weighted_models:
        raise RuntimeError("No AI detection models could be loaded. Check Python dependencies and network cache.")

    total_w = sum(w for _, w in weighted_models)
    return [(det, w / total_w) for det, w in weighted_models]


# --------------------------------------------------------------------------------------
# External detector, metadata, image decoding
# --------------------------------------------------------------------------------------
def _query_sightengine(image_bytes: bytes) -> float | None:
    """Optional external commercial detector vote (Sightengine genai) via stdlib urllib."""
    if not SIGHTENGINE_API_USER or not SIGHTENGINE_API_SECRET:
        return None
    try:
        boundary = uuid.uuid4().hex
        parts: list[bytes] = []
        fields = {
            "models": "genai",
            "api_user": SIGHTENGINE_API_USER,
            "api_secret": SIGHTENGINE_API_SECRET,
        }
        for key, val in fields.items():
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                    f"{val}\r\n"
                ).encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="media"; filename="upload.jpg"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8")
            + image_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        body = b"".join(parts)

        req = urllib.request.Request(
            "https://api.sightengine.com/1.0/check.json",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        score = payload.get("type", {}).get("ai_generated")
        if score is not None:
            return min(1.0, max(0.0, float(score)))
    except Exception as exc:
        logger.warning("Sightengine request failed (%s); continuing with local ensemble.", exc)
    return None


def _parse_exif_dt(raw: str | None) -> float | None:
    """Parse standard EXIF YYYY:MM:DD HH:MM:SS timestamps into epoch seconds."""
    if not raw:
        return None
    try:
        return time.mktime(time.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S"))
    except Exception:
        return None


def _inspect_provenance(image_bytes: bytes) -> dict[str, Any]:
    """Inspect EXIF, PNG text chunks, and XMP headers for AI tags, editing software, edit history, and camera EXIF."""
    ai_tags: list[str] = []
    ai_edit_tags: list[str] = []
    editor_software: list[str] = []
    camera_fields: list[str] = []
    modified_after_capture = False

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            info_blob_parts = []
            for key, val in (img.info or {}).items():
                # Binary blobs (ICC profiles, raw EXIF) are covered by the header scan below.
                if isinstance(val, (bytes, bytearray)):
                    continue
                key_l = str(key).lower()
                if key_l in {"parameters", "prompt", "workflow"} and val:
                    ai_tags.append(f"Embedded generation chunk: {key}")
                info_blob_parts.append(f"{key}:{str(val)[:40000]}")

            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif.items()}
                for hw_key in ("Make", "Model", "LensModel"):
                    if tag_map.get(hw_key):
                        camera_fields.append(f"{hw_key}={tag_map[hw_key].strip()}")
                for meta_key in ("Software", "ImageDescription", "Artist", "UserComment"):
                    if tag_map.get(meta_key):
                        info_blob_parts.append(tag_map[meta_key])
                t_orig = _parse_exif_dt(tag_map.get("DateTimeOriginal") or exif.get(36867))
                t_mod = _parse_exif_dt(tag_map.get("DateTime") or exif.get(306))
                if t_orig is not None and t_mod is not None and (t_mod - t_orig) > 120.0:
                    modified_after_capture = True

            header_text = image_bytes[:262144].decode("utf-8", errors="ignore").lower()
            combined_text = (" ".join(info_blob_parts)).lower() + " " + header_text

            if "photoshop:history" in combined_text or (
                "xmpmm:history" in combined_text and ("stevt:action" in combined_text or "saved" in combined_text)
            ):
                modified_after_capture = True

            for marker, label in _AI_METADATA_MARKERS.items():
                if marker in combined_text and label not in ai_tags:
                    ai_tags.append(label)
            for marker, label in _AI_EDIT_MARKERS.items():
                if marker in combined_text and label not in ai_edit_tags:
                    ai_edit_tags.append(label)
            for marker, label in _EDITOR_SOFTWARE_MARKERS.items():
                if marker in combined_text and label not in editor_software:
                    editor_software.append(label)
    except Exception:
        pass

    return {
        "ai_tags": ai_tags,
        "ai_edit_tags": ai_edit_tags,
        "editor_software": editor_software,
        "camera_fields": camera_fields,
        "modified_after_capture": modified_after_capture,
    }


def _decode_rgb_image(image_bytes: bytes) -> Image.Image:
    """Decode bytes in RAM, fix EXIF orientation, and composite alpha cleanly."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return img.convert("RGB")


def _build_tta_views(rgb_img: Image.Image) -> tuple[list[Image.Image], list[float], list[str]]:
    """
    Build distortion-free (1:1 square) Test-Time Augmentation views.
    Defaults to 1 center square crop for fast CPU inference; set AI_DETECTOR_FULL_TTA=true
    to include horizontal flips and side/detail crops.
    """
    w, h = rgb_img.size
    min_dim = min(w, h)
    max_dim = max(w, h)

    cx0 = (w - min_dim) // 2
    cy0 = (h - min_dim) // 2
    center_sq = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))

    views: list[Image.Image] = [center_sq]
    weights: list[float] = [1.0]
    names: list[str] = ["center_square"]

    if FULL_TTA:
        center_flip = ImageOps.mirror(center_sq)
        views.append(center_flip)
        weights = [0.65, 0.35]
        names.append("center_square_hflip")

        if max_dim / max(1, min_dim) >= 1.35:
            if w > h:
                views.append(rgb_img.crop((0, 0, min_dim, min_dim)))
                views.append(rgb_img.crop((w - min_dim, 0, w, min_dim)))
                names.extend(["left_square", "right_square"])
            else:
                views.append(rgb_img.crop((0, 0, min_dim, min_dim)))
                views.append(rgb_img.crop((0, h - min_dim, min_dim, h)))
                names.extend(["top_square", "bottom_square"])
            weights = [0.40, 0.20, 0.20, 0.20]

        if min_dim >= 448:
            crop_side = min(min_dim, 512)
            dx0 = (w - crop_side) // 2
            dy0 = (h - crop_side) // 2
            detail_crop = rgb_img.crop((dx0, dy0, dx0 + crop_side, dy0 + crop_side))
            views.append(detail_crop)
            names.append("native_detail_crop")
            scale = 0.75 / sum(weights)
            weights = [w_i * scale for w_i in weights] + [0.25]

    total_w = sum(weights)
    weights = [w_i / total_w for w_i in weights]
    return views, weights, names


# --------------------------------------------------------------------------------------
# Model scoring
# --------------------------------------------------------------------------------------
def _score_hf_detector(
    det: dict[str, Any],
    views: list[Image.Image],
    view_weights: list[float],
) -> tuple[float, list[float]]:
    inputs = det["processor"](images=views, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.inference_mode():
        logits = det["model"](**inputs).logits
        probs = torch.softmax(logits / TEMPERATURE, dim=-1)

    ai_idx = det["ai_idx"]
    real_idx = det["real_idx"]

    per_view_ai: list[float] = []
    for i in range(len(views)):
        p_ai = float(probs[i, ai_idx].item())
        p_real = float(probs[i, real_idx].item())
        denom = p_ai + p_real
        per_view_ai.append(p_ai / denom if denom > 0 else 0.5)

    weighted_ai = sum(w * p for w, p in zip(view_weights, per_view_ai))
    return weighted_ai, per_view_ai


def _score_smaug_detector(det: dict[str, Any], rgb_img: Image.Image) -> tuple[float, list[float]]:
    if _SMAUG_CROPS.isdigit():
        n_crops = 3 if int(_SMAUG_CROPS) >= 2 else 1
        try:
            raw = det["detector"](rgb_img, crops=n_crops)
        except (TypeError, AssertionError):
            raw = det["detector"](rgb_img)
    else:
        raw = det["detector"](rgb_img)
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    ai_prob = min(1.0, max(0.0, float(raw)))
    return ai_prob, [ai_prob]


def _run_onnx_crop(det: dict[str, Any], crop: Image.Image, mean, std) -> float:
    import numpy as np

    s_input = det["siglip_session"].get_inputs()[0].name
    d_input = det["dino_session"].get_inputs()[0].name
    h_input = det["head_session"].get_inputs()[0].name

    siglip_img = crop.resize((384, 384), Image.Resampling.BILINEAR)
    s_arr = (np.array(siglip_img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    s_tensor = np.expand_dims(np.transpose(s_arr, (2, 0, 1)), axis=0)
    siglip_feat = det["siglip_session"].run(None, {s_input: s_tensor})[0]

    dino_img = crop.resize((392, 392), Image.Resampling.BICUBIC)
    d_arr = np.array(dino_img, dtype=np.float32) / 255.0
    d_arr = (d_arr - mean) / std
    d_tensor = np.expand_dims(np.transpose(d_arr, (2, 0, 1)), axis=0)
    dino_feat = det["dino_session"].run(None, {d_input: d_tensor})[0]

    combined = np.concatenate([siglip_feat, dino_feat], axis=1)
    p_ai = det["head_session"].run(None, {h_input: combined})[0]
    return min(1.0, max(0.0, float(np.asarray(p_ai).squeeze())))


def _score_onnx_dual_detector(
    det: dict[str, Any],
    rgb_img: Image.Image,
    smaug_prob_hint: float | None = None,
    force_regional_crops: bool = False,
) -> tuple[float, list[float]]:
    import numpy as np

    w, h = rgb_img.size
    min_dim = min(w, h)
    max_dim = max(w, h)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    if max_dim / max(1, min_dim) >= 1.65:
        cx0 = (w - min_dim) // 2
        cy0 = (h - min_dim) // 2
        first_crop = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))
    else:
        first_crop = rgb_img

    global_prob = _run_onnx_crop(det, first_crop, mean, std)
    crop_probs = [global_prob]
    smaug_borderline = smaug_prob_hint is not None and (0.25 <= smaug_prob_hint <= 0.88)
    global_borderline = 0.35 <= global_prob <= 0.65
    if min_dim >= 320 and (force_regional_crops or global_borderline or smaug_borderline):
        if max_dim / max(1, min_dim) >= 1.65:
            extra = (
                [rgb_img.crop((0, 0, min_dim, min_dim)), rgb_img.crop((w - min_dim, 0, w, min_dim))]
                if w > h
                else [rgb_img.crop((0, 0, min_dim, min_dim)), rgb_img.crop((0, h - min_dim, min_dim, h))]
            )
        else:
            sub_h, sub_w = int(h * 0.65), int(w * 0.65)
            extra = (
                [rgb_img.crop((0, 0, sub_w, h)), rgb_img.crop((w - sub_w, 0, w, h))]
                if w >= h
                else [rgb_img.crop((0, 0, w, sub_h)), rgb_img.crop((0, h - sub_h, w, h))]
            )
        crop_probs.extend(_run_onnx_crop(det, c, mean, std) for c in extra)

    mean_prob = sum(crop_probs) / len(crop_probs)
    peak_prob = max(crop_probs)
    min_prob = min(crop_probs)

    if len(crop_probs) > 1 and peak_prob >= 0.72 and (peak_prob - min_prob) >= 0.45:
        return 0.45 * mean_prob + 0.55 * peak_prob, crop_probs
    return mean_prob, crop_probs


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
def _read_calibration_cfg() -> dict[str, Any] | None:
    """Return parsed calibration.json, re-reading only when the file's modified time changes."""
    try:
        mtime = CALIBRATION_PATH.stat().st_mtime_ns
    except OSError:
        _CAL_CACHE["mtime"] = None
        _CAL_CACHE["cfg"] = None
        return None

    if _CAL_CACHE["mtime"] != mtime:
        cfg = None
        try:
            cfg = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading %s (%s); using prior calibration.", CALIBRATION_PATH, exc)
        _CAL_CACHE["mtime"] = mtime
        _CAL_CACHE["cfg"] = cfg
    return _CAL_CACHE["cfg"]


def _load_calibration_params(domain: str = "photo") -> tuple[float, float, float, float, bool]:
    """Load empirically fit Platt calibration and domain-aware thresholds if calibration.json exists."""
    default_human, default_ai = DOMAIN_THRESHOLDS.get(domain, (HUMAN_THRESHOLD, AI_THRESHOLD))
    cfg = _read_calibration_cfg()
    if cfg:
        try:
            temp = float(cfg["ensemble_temperature"])
            bias = float(cfg.get("ensemble_bias", 0.0))

            domain_cfg = (cfg.get("domain_thresholds") or {}).get(domain)
            if isinstance(domain_cfg, dict):
                ai_thresh = float(domain_cfg.get("ai_threshold", default_ai))
                human_thresh = float(domain_cfg.get("human_threshold", default_human))
            else:
                base_ai = float(cfg.get("ai_threshold", AI_THRESHOLD))
                base_hu = float(cfg.get("human_threshold", HUMAN_THRESHOLD))
                ai_thresh = min(0.95, max(0.55, base_ai + (default_ai - AI_THRESHOLD)))
                human_thresh = max(0.05, min(0.45, base_hu + (default_human - HUMAN_THRESHOLD)))

            if 0.25 <= temp <= 5.0 and 0.05 <= human_thresh < ai_thresh <= 0.95:
                return temp, bias, ai_thresh, human_thresh, True
        except Exception as exc:
            logger.warning("Invalid values in %s (%s); using prior calibration.", CALIBRATION_PATH, exc)

    return ENSEMBLE_TEMPERATURE, ENSEMBLE_BIAS, default_ai, default_human, False


def _calibrate_ensemble_prob(raw_prob: float, temp: float, bias: float) -> float:
    """Apply logit-space Platt / temperature scaling to the combined ensemble probability."""
    eps = 2e-3
    p = min(1.0 - eps, max(eps, float(raw_prob)))
    logit = math.log(p / (1.0 - p))
    z = (logit + bias) / max(0.25, float(temp))
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


# --------------------------------------------------------------------------------------
# Forensics
# --------------------------------------------------------------------------------------
def _inspect_jpeg_quality(image_bytes: bytes) -> dict[str, Any]:
    """Inspect lossy JPEG quantization tables in RAM to spot heavy social-media recompression."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt != "JPEG":
                return {"format": fmt or "UNKNOWN", "jpeg_mean_quant": None, "compression_tier": "non_jpeg"}
            q_tables = getattr(img, "quantization", None) or {}
            luma = q_tables.get(0) or (next(iter(q_tables.values())) if q_tables else None)
            if not luma:
                return {"format": "JPEG", "jpeg_mean_quant": None, "compression_tier": "unknown"}
            mean_q = sum(luma) / len(luma)
            if mean_q >= 65.0:
                tier = "very_heavy"
            elif mean_q >= 40.0:
                tier = "heavy"
            else:
                tier = "standard_or_high"
            return {
                "format": "JPEG",
                "jpeg_mean_quant": round(mean_q, 2),
                "compression_tier": tier,
            }
    except Exception:
        return {"format": "UNKNOWN", "jpeg_mean_quant": None, "compression_tier": "unknown"}


def _compute_forensic_arrays(target_img: Image.Image):
    """Compute aligned RGB float array, ELA residual, high-pass noise residual, normalized FFT, and HF ratio."""
    import numpy as np

    orig_arr = np.asarray(target_img, dtype=np.float32)

    buf = io.BytesIO()
    target_img.save(buf, format="JPEG", quality=90, optimize=False)
    buf.seek(0)
    with Image.open(buf) as resaved:
        resaved_arr = np.asarray(resaved.convert("RGB"), dtype=np.float32)
    ela_mag = np.abs(orig_arr - resaved_arr).mean(axis=2)

    blur_arr = np.asarray(target_img.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32)
    noise_residual = np.abs(orig_arr - blur_arr).mean(axis=2)

    rw, rh = target_img.size
    fft_side = min(320, max(rw, rh))
    scale = fft_side / float(max(rw, rh))
    fft_img = target_img.resize(
        (max(16, int(rw * scale)), max(16, int(rh * scale))),
        Image.Resampling.BILINEAR,
    )
    gray = np.asarray(fft_img.convert("L"), dtype=np.float32)
    gray -= float(gray.mean())
    gh, gw = gray.shape
    win = np.outer(np.hanning(gh), np.hanning(gw)).astype(np.float32)
    fft_s = np.fft.fftshift(np.fft.fft2(gray * win))
    fft_mag = np.log1p(np.abs(fft_s))
    fft_norm = fft_mag / max(1e-5, float(fft_mag.max()))

    power = np.abs(fft_s) ** 2
    yy, xx = np.ogrid[:gh, :gw]
    dist = np.sqrt((yy - gh // 2) ** 2 + (xx - gw // 2) ** 2)
    hf_ratio = float(power[dist > 0.35 * 0.5 * min(gh, gw)].sum()) / (float(power.sum()) + 1e-8)

    return orig_arr, ela_mag, noise_residual, fft_norm, hf_ratio


def _apply_thermal_lut(norm_f32):
    """Map [0..1] forensic anomaly values to cool navy -> cyan -> amber -> bright red."""
    import numpy as np

    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip((t - 0.35) * 2.2, 0.0, 1.0)
    g = np.clip(np.where(t < 0.55, t * 1.6, 1.0 - (t - 0.55) * 1.8), 0.0, 1.0)
    b = np.clip(np.where(t < 0.45, 0.14 + t * 1.7, 0.90 - (t - 0.45) * 2.2), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _encode_png_data_url(img: Image.Image, compress_level: int = 3) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compress_level)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_data_url(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_regional_direction(model_scores: list[dict[str, Any]], width: int, height: int) -> tuple[float, float]:
    """Return signed (horiz_bias, vert_bias) when multi-crop views flag one side much higher than the other."""
    horiz_deltas: list[float] = []
    vert_deltas: list[float] = []

    for entry in model_scores:
        views = entry.get("views") or {}
        if "left_square" in views and "right_square" in views:
            horiz_deltas.append(float(views["right_square"]) - float(views["left_square"]))
        if "top_square" in views and "bottom_square" in views:
            vert_deltas.append(float(views["bottom_square"]) - float(views["top_square"]))
        if "onnx_region_a" in views and "onnx_region_b" in views:
            delta = float(views["onnx_region_b"]) - float(views["onnx_region_a"])
            if width >= height:
                horiz_deltas.append(delta)
            else:
                vert_deltas.append(delta)

    h_bias = max(horiz_deltas, key=abs) if horiz_deltas else 0.0
    v_bias = max(vert_deltas, key=abs) if vert_deltas else 0.0
    return h_bias, v_bias


def _compute_copy_move_matches(rgb_img: Image.Image) -> int:
    """Detect aligned cloned texture blocks (Copy-Move / Clone Stamp edits) without false-flagging walls or edges."""
    try:
        import numpy as np

        work = rgb_img
        if max(work.size) > 1024:
            work = work.copy()
            work.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        cw, ch = work.size
        if min(cw, ch) < 96:
            return 0

        carr = np.asarray(work, dtype=np.float32)
        cgray = np.asarray(work.convert("L"), dtype=np.float32)
        gx = np.abs(cgray[:, 1:] - cgray[:, :-1])
        gy = np.abs(cgray[1:, :] - cgray[:-1, :])

        q_list, q_xy, c_list, c_xy = [], [], [], []
        for y in range(0, ch - 16, 8):
            for x in range(0, cw - 16, 8):
                mx = float(gx[y : y + 16, x : x + 15].mean())
                my = float(gy[y : y + 15, x : x + 16].mean())
                if mx > 5.0 and my > 5.0:
                    p = carr[y : y + 16, x : x + 16]
                    if float(p.std()) > 15.0:
                        p4 = p.reshape(4, 4, 4, 4, 3).mean(axis=(1, 3)).reshape(-1)
                        c_list.append(p4)
                        c_xy.append((x, y))
                        if (y % 16 == 0) and (x % 16 == 0):
                            q_list.append(p4)
                            q_xy.append((x, y))
            if len(c_list) >= 3600:
                break

        if len(q_list) < 2 or len(c_list) < 4:
            return 0

        Q = np.stack(q_list, axis=0)
        C = np.stack(c_list, axis=0)
        qa, ca = np.array(q_xy), np.array(c_xy)
        d2 = (Q ** 2).sum(1, keepdims=True) + (C ** 2).sum(1, keepdims=True).T - 2.0 * (Q @ C.T)
        qi, ci = np.where(d2 < (12.0 * Q.shape[1]))
        if len(qi) == 0:
            return 0
        dx = ca[ci, 0] - qa[qi, 0]
        dy = ca[ci, 1] - qa[qi, 1]
        far = (np.abs(dx) + np.abs(dy)) >= 40
        if not far.any():
            return 0
        buckets = Counter((round(sx / 8), round(sy / 8)) for sx, sy in zip(dx[far].tolist(), dy[far].tolist()))
        return max(buckets.values()) if buckets else 0
    except Exception:
        return 0


def _compute_forensics_base(rgb_img: Image.Image) -> dict[str, Any]:
    """Compute ELA, Noise, FFT, and Edit Forensics arrays ONCE and return stats and reusable arrays."""
    try:
        import numpy as np

        w, h = rgb_img.size
        if min(w, h) < 32:
            return {}

        scale = min(1.0, 520.0 / float(max(w, h)))
        small = rgb_img.resize(
            (max(16, int(w * scale)), max(16, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
        small_arr, ela_mag, noise_mag, fft_norm, hf_ratio = _compute_forensic_arrays(small)

        def grid_stats(arr: np.ndarray, stat_fn, n_div: int) -> list[float]:
            rh, rw = arr.shape
            vals: list[float] = []
            for r in range(n_div):
                y_start, y_end = (r * rh) // n_div, ((r + 1) * rh) // n_div
                for c in range(n_div):
                    x_start, x_end = (c * rw) // n_div, ((c + 1) * rw) // n_div
                    if y_end > y_start and x_end > x_start:
                        vals.append(float(stat_fn(arr[y_start:y_end, x_start:x_end])))
            return vals

        ela_blocks = grid_stats(ela_mag, np.mean, 4)
        med_ela = float(np.median(ela_blocks)) if ela_blocks else 0.0
        max_ela = max(ela_blocks) if ela_blocks else 0.0
        ela_ratio = max_ela / (med_ela + 0.25)

        ela_blocks8 = grid_stats(ela_mag, np.mean, 8)
        ela8_ratio = (float(np.percentile(ela_blocks8, 95)) / (float(np.median(ela_blocks8)) + 0.25)) if ela_blocks8 else ela_ratio

        noise_blocks = grid_stats(noise_mag, np.std, 4)
        noise_spread = (max(noise_blocks) - min(noise_blocks)) if noise_blocks else 0.0

        noise_blocks8 = grid_stats(noise_mag, np.std, 8)
        noise_iqr = (
            float(np.percentile(noise_blocks8, 90) - np.percentile(noise_blocks8, 10))
            if len(noise_blocks8) >= 4
            else noise_spread
        )

        clip_bw = float(((small_arr <= 2.0).all(axis=2) | (small_arr >= 253.0).all(axis=2)).mean())
        extreme_sat = float(((small_arr.max(axis=2) - small_arr.min(axis=2)) >= 145.0).mean())
        clone_matches = _compute_copy_move_matches(rgb_img)

        pixel_stats = {
            "ela_anomaly_ratio": round(ela_ratio, 2),
            "ela8_ratio": round(ela8_ratio, 2),
            "mean_noise": round(float(noise_mag.mean()), 3),
            "noise_spread": round(noise_spread, 3),
            "noise_iqr": round(noise_iqr, 2),
            "high_freq_energy_ratio": round(hf_ratio, 4),
            "tone_clip_ratio": round(clip_bw, 4),
            "saturation_push_ratio": round(extreme_sat, 4),
            "clone_shift_matches": int(clone_matches),
        }

        return {
            "width": w,
            "height": h,
            "ela_mag": ela_mag,
            "noise_mag": noise_mag,
            "fft_norm": fft_norm,
            "pixel_stats": pixel_stats,
        }
    except Exception:
        return {}


def _render_forensic_heatmaps(
    base: dict[str, Any],
    model_scores: list[dict[str, Any]],
) -> dict[str, str]:
    """Render AI Overlay, ELA, Noise, and FFT heatmaps from precomputed forensic arrays."""
    if not base:
        return {}
    try:
        import numpy as np

        w = base["width"]
        h = base["height"]
        ela_mag = base["ela_mag"]
        noise_mag = base["noise_mag"]
        fft_norm = base["fft_norm"]

        p99_ela = float(np.percentile(ela_mag, 99.0))
        ela_norm = np.clip(ela_mag / max(8.0, p99_ela), 0.0, 1.0)
        ela_img = Image.fromarray((_apply_thermal_lut(ela_norm) * 255.0).astype(np.uint8), mode="RGB")

        p98_noise = float(np.percentile(noise_mag, 98.5))
        noise_u8 = np.clip((noise_mag / max(8.0, p98_noise)) * 255.0, 0.0, 255.0).astype(np.uint8)
        noise_img = Image.fromarray(noise_u8, mode="L").convert("RGB")

        fft_img = Image.fromarray((_apply_thermal_lut(fft_norm) * 255.0).astype(np.uint8), mode="RGB")

        smooth_ela = (
            np.asarray(
                Image.fromarray((ela_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=5)),
                dtype=np.float32,
            )
            / 255.0
        )
        med_e = float(np.median(smooth_ela))
        p96_e = float(np.percentile(smooth_ela, 96.0))
        ela_dev = np.clip((smooth_ela - med_e * 0.8) / max(0.22, p96_e - med_e * 0.8), 0.0, 1.0)

        smooth_noise = (
            np.asarray(
                Image.fromarray(noise_u8).filter(ImageFilter.GaussianBlur(radius=6)),
                dtype=np.float32,
            )
            / 255.0
        )
        med_n = float(np.median(smooth_noise))
        noise_abs = np.abs(smooth_noise - med_n)
        noise_dev = np.clip(noise_abs / max(0.20, float(np.percentile(noise_abs, 96.0))), 0.0, 1.0)

        heat = np.clip(0.65 * ela_dev + 0.35 * noise_dev, 0.0, 1.0)

        h_bias, v_bias = _extract_regional_direction(model_scores, w, h)
        sh, sw = heat.shape
        if abs(h_bias) >= 0.20:
            ramp_x = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
            if h_bias < 0:
                ramp_x = 1.0 - ramp_x
            heat = np.clip(heat + ramp_x * (0.35 * min(1.0, (abs(h_bias) - 0.15) / 0.55)), 0.0, 1.0)
        if abs(v_bias) >= 0.20:
            ramp_y = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
            if v_bias < 0:
                ramp_y = 1.0 - ramp_y
            heat = np.clip(heat + ramp_y * (0.35 * min(1.0, (abs(v_bias) - 0.15) / 0.55)), 0.0, 1.0)

        heat_rgb = _apply_thermal_lut(heat)
        alpha = np.clip(0.10 + 0.85 * (heat ** 0.85), 0.0, 1.0)[..., None]
        overlay_rgba = np.clip(np.concatenate([heat_rgb, alpha], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)
        overlay_img = Image.fromarray(overlay_rgba, mode="RGBA")

        return {
            "overlay": _encode_png_data_url(overlay_img, compress_level=3),
            "ela": _encode_jpeg_data_url(ela_img),
            "noise": _encode_jpeg_data_url(noise_img),
            "fft": _encode_jpeg_data_url(fft_img),
        }
    except Exception:
        return {}


# --------------------------------------------------------------------------------------
# Lazy heatmaps (optional): keep the arrays briefly so the UI can request them later
# --------------------------------------------------------------------------------------
def _store_heatmap_state(token: str, base: dict[str, Any], model_scores: list[dict[str, Any]]) -> None:
    if not base:
        return
    with _HEATMAP_LOCK:
        _HEATMAP_STATE[token] = {
            "base": base,
            "scores": copy.deepcopy(model_scores),
            "rendered": None,
        }
        _HEATMAP_STATE.move_to_end(token)
        while len(_HEATMAP_STATE) > HEATMAP_STATE_SIZE:
            _HEATMAP_STATE.popitem(last=False)


def render_heatmaps(token: str) -> dict[str, str]:
    """Render (or return already-rendered) heatmaps for a result token. Empty dict if expired."""
    with _HEATMAP_LOCK:
        state = _HEATMAP_STATE.get(token)
        if state is None:
            return {}
        if state["rendered"] is not None:
            _HEATMAP_STATE.move_to_end(token)
            return dict(state["rendered"])
        base, scores = state["base"], state["scores"]

    rendered = _render_forensic_heatmaps(base, scores)

    with _HEATMAP_LOCK:
        state = _HEATMAP_STATE.get(token)
        if state is not None:
            state["rendered"] = rendered
    return dict(rendered)


def _rebuild_heatmaps(token: str, image_bytes: bytes, model_scores: list[dict[str, Any]]) -> dict[str, str]:
    """
    Fallback for a cache hit whose heatmap state was evicted: recompute the forensic arrays
    from the original bytes (no neural models involved) and render again. The output is
    identical to the first run because the decode and the forensics are deterministic.
    """
    try:
        base = _compute_forensics_base(_decode_rgb_image(image_bytes))
    except Exception as exc:
        logger.warning("Heatmap rebuild failed (%s)", exc)
        return {}
    if not base:
        return {}
    _store_heatmap_state(token, base, model_scores)
    return render_heatmaps(token)


# --------------------------------------------------------------------------------------
# Reliability and verdict
# --------------------------------------------------------------------------------------
def _assess_model_consensus(ai_probs_by_model: list[float]) -> tuple[float, bool, bool]:
    """Compute spread and conflict state, ignoring a lone outlier if 2+ models tightly agree."""
    if len(ai_probs_by_model) >= 3:
        s_probs = sorted(ai_probs_by_model)
        gap_low = s_probs[-2] - s_probs[0]
        gap_high = s_probs[-1] - s_probs[1]
        if min(gap_low, gap_high) <= 0.22:
            disagreement = min(gap_low, gap_high)
            majority_pair = s_probs[:2] if gap_low <= gap_high else s_probs[1:]
            has_ai_vote = any(p >= 0.55 for p in majority_pair)
            has_real_vote = any(p <= 0.45 for p in majority_pair)
        else:
            disagreement = max(ai_probs_by_model) - min(ai_probs_by_model)
            has_ai_vote = any(p >= 0.55 for p in ai_probs_by_model)
            has_real_vote = any(p <= 0.45 for p in ai_probs_by_model)
    else:
        disagreement = max(ai_probs_by_model) - min(ai_probs_by_model) if len(ai_probs_by_model) > 1 else 0.0
        has_ai_vote = any(p >= 0.55 for p in ai_probs_by_model)
        has_real_vote = any(p <= 0.45 for p in ai_probs_by_model)

    true_conflict = (has_ai_vote and has_real_vote and disagreement > 0.30) or disagreement > 0.45
    return disagreement, true_conflict, len(ai_probs_by_model) >= 3 and disagreement <= 0.22 and (max(ai_probs_by_model) - min(ai_probs_by_model)) > 0.50


def _compute_reliability_adjustment(
    min_dim: int,
    compression_info: dict[str, Any],
    disagreement: float,
    true_conflict: bool,
    has_regional_composite: bool,
    max_view_spread: float = 0.0,
    max_flip_delta: float = 0.0,
    pixel_splice_anomaly: bool = False,
    pixel_stats: dict[str, float] | None = None,
) -> tuple[float, list[str], bool]:
    """Shrink overconfident probabilities toward 0.5 when inputs are degraded or predictions conflict."""
    factor = 1.0
    notes: list[str] = []

    if min_dim < 128:
        factor *= 0.65
        notes.append("Very low resolution (<128px); fine pixel textures are degraded.")
    elif min_dim < 224:
        factor *= 0.90
        notes.append("Small image dimensions (<224px); limited spatial detail.")

    tier = compression_info.get("compression_tier")
    if tier == "very_heavy":
        factor *= 0.78
        notes.append("Very heavy JPEG compression detected; lossy recompression degrades subtle pixel traces.")
    elif tier == "heavy":
        factor *= 0.88
        notes.append("Heavy JPEG compression detected; recompression softens fine generation artifacts.")

    if not has_regional_composite:
        if true_conflict:
            excess = max(0.0, disagreement - 0.25)
            factor *= max(0.50, 1.0 - 0.85 * excess)
        elif disagreement > 0.35:
            factor *= max(0.88, 1.0 - 0.25 * (disagreement - 0.35))

        if max_flip_delta >= 0.18:
            factor *= max(0.75, 1.0 - 0.60 * (max_flip_delta - 0.15))
            notes.append(
                f"Mirror flips shifted model scores by {max_flip_delta:.0%}; confidence tempered."
            )
        elif max_view_spread >= 0.35:
            factor *= max(0.80, 1.0 - 0.45 * (max_view_spread - 0.30))
            notes.append(
                f"Crop views gave mixed scores (within-model spread {max_view_spread:.0%}); confidence tempered."
            )

        if pixel_splice_anomaly:
            factor *= 0.88
            ela_val = (pixel_stats or {}).get("ela_anomaly_ratio", 0.0)
            notes.append(
                f"Localized ELA/noise mismatch detected across blocks (ratio {ela_val:.1f}x); check for partial edits."
            )

    factor = max(0.45, min(1.0, factor))
    return factor, notes, factor < 0.85


def _classify_band(
    ai_prob: float,
    true_conflict: bool,
    min_dim: int,
    has_ai_provenance: bool = False,
    domain: str = "photo",
    ai_threshold: float = AI_THRESHOLD,
    human_threshold: float = HUMAN_THRESHOLD,
    low_reliability: bool = False,
) -> tuple[str, str]:
    if ai_prob >= ai_threshold:
        verdict = "Likely AI-generated"
    elif ai_prob <= human_threshold:
        verdict = "Human / Software-Made" if domain == "graphic_text" else "Likely Human"
    else:
        verdict = "Uncertain"

    if has_ai_provenance:
        signal_level = "high"
    elif verdict == "Uncertain":
        signal_level = "low" if (abs(ai_prob - 0.5) < 0.08 or true_conflict or low_reliability) else "medium"
    elif min_dim < 128 or true_conflict or low_reliability:
        signal_level = "medium"
    else:
        signal_level = "high"

    return verdict, signal_level


def _compute_edit_signal(
    *,
    domain: str,
    ai_prob: float,
    raw_ai_prob: float,
    smaug_prob: float | None,
    provenance: dict[str, Any],
    pixel_stats: dict[str, Any],
    regional_composite_note: str | None,
    pixel_splice_anomaly: bool,
    max_view_spread: float,
    max_flip_delta: float,
) -> tuple[float, list[str], dict[str, Any]]:
    """
    Compute the 3rd independent forensic meter: post-capture edit / manipulation signal (0..1).
    Grounded in verifiable pixel and metadata forensic signals rather than guessed softmax weights.
    """
    ai_tags = provenance.get("ai_tags") or []
    ai_edit_tags = provenance.get("ai_edit_tags") or []
    editor_software = provenance.get("editor_software") or []
    camera_fields = provenance.get("camera_fields") or []
    modified_after_capture = bool(provenance.get("modified_after_capture"))

    mean_noise = float(pixel_stats.get("mean_noise", 10.0)) if pixel_stats else 10.0
    noise_spread = float(pixel_stats.get("noise_spread", 0.0)) if pixel_stats else 0.0
    noise_iqr = float(pixel_stats.get("noise_iqr", 0.0)) if pixel_stats else 0.0
    hf_ratio = float(pixel_stats.get("high_freq_energy_ratio", 1.0)) if pixel_stats else 1.0
    ela_ratio = float(pixel_stats.get("ela_anomaly_ratio", 0.0)) if pixel_stats else 0.0
    clip_bw = float(pixel_stats.get("tone_clip_ratio", 0.0)) if pixel_stats else 0.0
    extreme_sat = float(pixel_stats.get("saturation_push_ratio", 0.0)) if pixel_stats else 0.0
    clone_matches = int(pixel_stats.get("clone_shift_matches", 0)) if pixel_stats else 0

    retained_camera_texture = bool(pixel_stats) and (mean_noise >= 3.2 and hf_ratio >= 0.022)
    strong_synthetic_dominance = (
        raw_ai_prob >= 0.90
        or (smaug_prob is not None and smaug_prob >= 0.94)
        or (ai_prob >= 0.86 and not retained_camera_texture)
    )

    score = 0.03
    evidence: list[str] = []

    if editor_software:
        if camera_fields or modified_after_capture:
            score += 0.58
            evidence.append(f"Camera capture + editing software metadata ({', '.join(editor_software)})")
        else:
            score += 0.46
            evidence.append(f"Editing software trace ({', '.join(editor_software)})")

    if modified_after_capture:
        score += 0.30
        evidence.append("EXIF/XMP post-capture modification history or timestamp change")

    if ai_edit_tags or any("Composite AI" in t for t in ai_tags):
        score += 0.56
        tool_str = ", ".join(ai_edit_tags) if ai_edit_tags else "IPTC Composite AI Media"
        evidence.append(f"Hybrid AI retouch tool trace ({tool_str})")

    if clone_matches >= 6:
        score += 0.60
        evidence.append(f"Copy-move cloned texture regions detected ({clone_matches} aligned patch matches)")
    elif clone_matches >= 3:
        score += 0.36
        evidence.append(f"Possible copy-move duplicated texture patches ({clone_matches} matches)")

    if (clip_bw >= 0.06 and extreme_sat >= 0.12) or (clip_bw >= 0.12 and noise_iqr >= 13.5):
        score += 0.42
        evidence.append(f"Heavy tone curves / contrast clipping ({clip_bw:.0%} clipped, {extreme_sat:.0%} high saturation)")
    elif clip_bw >= 0.035 or extreme_sat >= 0.12:
        score += 0.18
        evidence.append("Moderate contrast/color-saturation boost")

    if not strong_synthetic_dominance:
        if pixel_splice_anomaly or ela_ratio >= 2.4:
            score += 0.36
            evidence.append(f"Localized JPEG compression/ELA block mismatch ({ela_ratio:.1f}x)")
        elif ela_ratio >= 1.9:
            score += 0.16
            evidence.append(f"Elevated regional ELA variance ({ela_ratio:.1f}x)")
        elif ela_ratio > 1.1:
            score += min(0.10, (ela_ratio - 1.1) * 0.11)

        if regional_composite_note:
            score += 0.48
            evidence.append("Strong spatial AI divergence between cropped regions")
        elif max_view_spread >= 0.35 or max_flip_delta >= 0.18:
            score += 0.18
            evidence.append(f"View/crop stability tension ({max(max_view_spread, max_flip_delta):.0%})")

        if domain == "photo" and ai_prob >= 0.58 and (retained_camera_texture or camera_fields) and not ai_tags:
            score += 0.42
            evidence.append("Generative smoothing/inpainting signature over photographic micro-texture")
    elif camera_fields and not ai_tags:
        score += 0.45
        evidence.append("Camera hardware EXIF paired with strong synthetic/filter signal")

    edit_score = round(min(0.97, max(0.03, score)), 4)
    breakdown = {
        "clone_shift_matches": clone_matches,
        "tone_clip_ratio": round(clip_bw, 4),
        "saturation_push_ratio": round(extreme_sat, 4),
        "noise_iqr": round(noise_iqr, 2),
        "modified_after_capture": modified_after_capture,
    }
    return edit_score, evidence, breakdown


def _classify_verdict_and_edit(
    *,
    ai_prob: float,
    raw_ai_prob: float,
    smaug_prob: float | None,
    edit_score: float,
    edit_evidence: list[str],
    true_conflict: bool,
    min_dim: int,
    domain: str,
    ai_threshold: float,
    human_threshold: float,
    low_reliability: bool,
    provenance: dict[str, Any],
    pixel_stats: dict[str, Any],
    regional_composite_note: str | None,
    pixel_splice_anomaly: bool,
    max_view_spread: float,
) -> tuple[str, str, str, str | None, str | None]:
    """
    Distinguish authentic human photos, non-AI heavy software/manual edits, hybrid AI-retouched
    real photos (object erasure/partial inpaint), and fully AI-generated images.
    Returns (verdict, signal_level, edit_classification, edit_note, edit_candidate).
    """
    ai_tags = provenance.get("ai_tags") or []
    ai_edit_tags = provenance.get("ai_edit_tags") or []
    editor_software = provenance.get("editor_software") or []
    camera_fields = provenance.get("camera_fields") or []

    mean_noise = float(pixel_stats.get("mean_noise", 10.0)) if pixel_stats else 10.0
    noise_spread = float(pixel_stats.get("noise_spread", 0.0)) if pixel_stats else 0.0
    hf_ratio = float(pixel_stats.get("high_freq_energy_ratio", 1.0)) if pixel_stats else 1.0
    ela_ratio = float(pixel_stats.get("ela_anomaly_ratio", 0.0)) if pixel_stats else 0.0
    clone_matches = int(pixel_stats.get("clone_shift_matches", 0)) if pixel_stats else 0

    retained_camera_texture = bool(pixel_stats) and (mean_noise >= 3.2 and hf_ratio >= 0.022)
    strong_synthetic_dominance = (
        raw_ai_prob >= 0.90
        or (smaug_prob is not None and smaug_prob >= 0.94)
        or (ai_prob >= 0.86 and not retained_camera_texture)
    )
    has_composite_tag = any("Composite AI" in tag for tag in ai_tags)

    edit_note: str | None = None
    edit_candidate: str | None = None

    if ai_tags:
        if has_composite_tag or (regional_composite_note and not strong_synthetic_dominance):
            verdict = "Likely AI-Edited (Retouched Real)"
            edit_classification = "hybrid_ai_provenance"
            edit_note = "Composite AI editing metadata combined with preserved scene signals."
            edit_candidate = ai_tags[0]
        else:
            verdict = "Likely AI-generated"
            edit_classification = "full_ai_provenance"
    elif domain == "photo" and regional_composite_note and not strong_synthetic_dominance and ai_prob >= 0.42:
        verdict = "Likely AI-Edited (Retouched Real)"
        edit_classification = "partial_ai_composite"
        edit_candidate = "Partial AI Edit / Object Removal"
    elif domain == "photo" and ai_edit_tags and ai_prob >= 0.42 and not strong_synthetic_dominance:
        verdict = "Likely AI-Edited (Retouched Real)"
        edit_classification = "ai_enhancer_metadata"
        edit_note = f"AI retouching tool signature ({', '.join(ai_edit_tags)}) on photographic scene."
        edit_candidate = ai_edit_tags[0]
    elif (
        domain == "photo"
        and ai_prob >= ai_threshold
        and (
            camera_fields
            or (
                not strong_synthetic_dominance
                and (editor_software or (retained_camera_texture and ai_prob < 0.86))
            )
        )
    ):
        verdict = "Likely AI-Edited (Retouched Real)"
        edit_classification = "hybrid_ai_retouch"
        if camera_fields and strong_synthetic_dominance:
            edit_note = (
                "Camera EXIF metadata is present alongside strong synthetic pixel signals — likely AI retouching or heavy HDR/smoothing edits on a real camera photo."
            )
        else:
            edit_note = (
                "Generative retouching or partial AI editing detected while camera-grade micro-texture remains intact."
            )
        edit_candidate = (
            f"Retouched Real ({', '.join(editor_software)})"
            if editor_software
            else ("Camera Photo + AI/Heavy Retouch" if camera_fields else "Hybrid Real + AI Retouch")
        )
    elif ai_prob >= ai_threshold:
        verdict = "Likely AI-generated"
        edit_classification = "full_ai_synthesis"
    elif domain == "photo" and (
        editor_software
        or provenance.get("modified_after_capture")
        or clone_matches >= 6
        or edit_score >= 0.45
        or pixel_splice_anomaly
        or (ela_ratio >= 2.4 and ai_prob <= 0.55)
        or (ela_ratio >= 2.0 and noise_spread >= 16.0 and ai_prob <= 0.55)
        or (max_view_spread >= 0.35 and ai_prob >= 0.42)
    ):
        verdict = "Real Photo (Heavily Edited)"
        edit_classification = "software_or_manual_edit"
        if clone_matches >= 6:
            edit_note = f"Photographic pixels remain dominant with copy-move cloned regions ({clone_matches} aligned patch matches)."
            edit_candidate = "Clone / Retouch Tamper"
        elif editor_software:
            edit_note = (
                f"Photographic pixels remain dominant with editing software trace ({', '.join(editor_software)})."
            )
            edit_candidate = f"Edited Real ({', '.join(editor_software)})"
        elif edit_evidence:
            edit_note = f"Photographic pixels remain dominant: {edit_evidence[0]}."
            edit_candidate = "Heavily Edited Real Photo"
        else:
            edit_note = (
                f"Photographic pixels remain dominant, with localized retouch/compression anomaly (ELA {ela_ratio:.1f}x)."
            )
            edit_candidate = "Heavily Retouched Real Photo"
    elif ai_prob <= human_threshold:
        verdict = "Human / Software-Made" if domain == "graphic_text" else "Likely Human"
        edit_classification = "authentic_camera_photo" if domain == "photo" else "non_ai_domain"
    else:
        verdict = "Uncertain"
        edit_classification = "ambiguous"

    if ai_tags:
        signal_level = "high"
    elif verdict == "Uncertain":
        signal_level = "low" if (abs(ai_prob - 0.5) < 0.08 or true_conflict or low_reliability) else "medium"
    elif min_dim < 128 or true_conflict or low_reliability:
        signal_level = "medium"
    else:
        signal_level = "high"

    return verdict, signal_level, edit_classification, edit_note, edit_candidate


# --------------------------------------------------------------------------------------
# Main detection pipeline
# --------------------------------------------------------------------------------------
def _run_ai_detection_impl(
    image_bytes: bytes,
    progress_cb: Any,
    result_token: str,
) -> dict:
    """
    Domain-aware AI image detection for CPU laptops (Intel Core Ultra 5 225H).
    Forensics and the optional cloud call run in a helper pool while models run.
    Heatmaps are NOT rendered here; the caller renders them (now or later).
    """
    start_time = time.perf_counter()

    def _emit(step: int, title: str, detail: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(step, title, detail)
        except Exception:
            pass

    t0 = time.perf_counter()
    _emit(1, "Inspecting Metadata & Pixel ELA", "Checking EXIF provenance, JPEG quantization, and ELA blocks...")
    provenance = _inspect_provenance(image_bytes)
    compression_info = _inspect_jpeg_quality(image_bytes)
    rgb_img = _decode_rgb_image(image_bytes)
    width, height = rgb_img.size
    min_dim = min(width, height)

    # Overlap CPU-light forensics and the network call with neural inference.
    forensic_future = _AUX_POOL.submit(_compute_forensics_base, rgb_img)
    sightengine_future = _AUX_POOL.submit(_query_sightengine, image_bytes)

    if max(width, height) > 1024:
        model_img = rgb_img.copy()
        model_img.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    else:
        model_img = rgb_img

    t1 = time.perf_counter()
    _emit(2, "Routing Visual Domain", "Classifying Photo vs Illustration vs Document vs UI via CLIP...")
    domain, domain_scores = _classify_visual_domain(model_img)
    logger.info("CLIP domain routing took %d ms (domain=%s)", int((time.perf_counter() - t1) * 1000), domain)

    forensic_base = forensic_future.result()
    pixel_stats = forensic_base.get("pixel_stats", {})
    logger.info("Prep + forensics base ready after %d ms", int((time.perf_counter() - t0) * 1000))

    ela_anomaly_spike = domain == "photo" and pixel_stats.get("ela_anomaly_ratio", 0.0) >= 2.2
    smooth_ai_texture = (
        domain == "photo"
        and bool(pixel_stats)
        and (
            pixel_stats.get("mean_noise", 10.0) < 2.6
            or pixel_stats.get("high_freq_energy_ratio", 1.0) < 0.020
        )
    )
    ensemble = _select_ensemble_for_domain(domain)
    views, view_weights, view_names = _build_tta_views(model_img)
    active_names = ", ".join(d["model_id"].split("/")[-1] for d, _ in ensemble)
    _emit(3, "Running Neural Ensemble", f"Domain: {domain.replace('_', ' ').title()} — scoring {active_names}...")

    model_scores: list[dict[str, Any]] = []
    ai_probs_by_model: list[float] = []
    local_ai_sum = 0.0
    regional_composite_note: str | None = None
    smaug_prob_hint: float | None = None
    max_view_spread = 0.0
    max_flip_delta = 0.0

    def _score_and_record(det: dict[str, Any], weight: float) -> float:
        nonlocal local_ai_sum, regional_composite_note, smaug_prob_hint, max_view_spread, max_flip_delta
        is_onnx_splice = False
        if det["kind"] == "smaug":
            model_ai_prob, per_view_probs = _score_smaug_detector(det, model_img)
            smaug_prob_hint = model_ai_prob
            used_views = ["smaug_multicrop"]
        elif det["kind"] == "onnx_dual":
            model_ai_prob, per_view_probs = _score_onnx_dual_detector(
                det,
                model_img,
                smaug_prob_hint,
                force_regional_crops=ela_anomaly_spike,
            )
            used_views = ["onnx_global", "onnx_region_a", "onnx_region_b"][: len(per_view_probs)]
            if (
                len(per_view_probs) > 1
                and max(per_view_probs) >= 0.72
                and (max(per_view_probs) - min(per_view_probs)) >= 0.45
            ):
                is_onnx_splice = True
                regional_composite_note = (
                    f"Partial/composite AI edit suspected (regional AI peak {max(per_view_probs):.0%} "
                    f"vs {min(per_view_probs):.0%})."
                )
        else:
            model_ai_prob, per_view_probs = _score_hf_detector(det, views, view_weights)
            used_views = view_names

        view_spread = (max(per_view_probs) - min(per_view_probs)) if len(per_view_probs) > 1 else 0.0
        if not is_onnx_splice:
            max_view_spread = max(max_view_spread, view_spread)
        if len(per_view_probs) >= 2 and used_views[:2] == ["center_square", "center_square_hflip"]:
            max_flip_delta = max(max_flip_delta, abs(per_view_probs[0] - per_view_probs[1]))

        ai_probs_by_model.append(model_ai_prob)
        local_ai_sum += weight * model_ai_prob
        model_scores.append(
            {
                "model": det["model_id"],
                "weight": float(weight),
                "ai_probability": round(model_ai_prob, 4),
                "view_spread": round(view_spread, 4),
                "views": {n: round(s, 4) for n, s in zip(used_views, per_view_probs)},
            }
        )
        return model_ai_prob

    t2 = time.perf_counter()
    for det, weight in ensemble:
        _score_and_record(det, weight)
    logger.info(
        "Primary ensemble took %d ms (domain=%s, local_ai=%.3f)",
        int((time.perf_counter() - t2) * 1000),
        domain,
        local_ai_sum,
    )

    # Confidence-gated escalation: skip heavy ONNX if provenance tag already confirms AI
    if (
        FAST_CASCADE
        and DETECTOR_PROFILE == "max"
        and not provenance["ai_tags"]
        and domain in {"photo", "illustration", "graphic_text"}
    ):
        has_onnx = any(m["model"] == ONNX_DUAL_MODEL_ID for m in model_scores)
        spread = (max(ai_probs_by_model) - min(ai_probs_by_model)) if len(ai_probs_by_model) > 1 else 0.0
        need_escalation = (
            ela_anomaly_spike
            or smooth_ai_texture
            or spread > 0.35
            or (0.08 <= local_ai_sum <= 0.92)
            or (domain == "illustration" and len(model_scores) < 2)
        )
        if need_escalation and not has_onnx:
            t_onnx = time.perf_counter()
            _emit(3, "Deep Cascade Verification", "Borderline or subtle edit check — escalating to SigLIP2 + DINOv2-Large...")
            onnx_dual = _load_optional_onnx_dual()
            if onnx_dual is not None:
                esc_w = 0.25 if domain == "illustration" else (0.30 if domain == "graphic_text" else 0.45)
                keep_scale = 1.0 - esc_w
                for m in model_scores:
                    m["weight"] = float(m["weight"]) * keep_scale
                local_ai_sum *= keep_scale
                _score_and_record(onnx_dual, esc_w)
                logger.info("ONNX escalation took %d ms", int((time.perf_counter() - t_onnx) * 1000))

    for m in model_scores:
        m["weight"] = round(float(m["weight"]), 2)

    sightengine_prob = sightengine_future.result()
    if sightengine_prob is not None:
        ai_probs_by_model.append(sightengine_prob)
        model_scores.insert(
            0,
            {
                "model": "sightengine/genai",
                "weight": 0.65,
                "ai_probability": round(sightengine_prob, 4),
                "views": {"cloud_full": round(sightengine_prob, 4)},
            },
        )
        raw_synthetic_prob = 0.65 * sightengine_prob + 0.35 * local_ai_sum
    else:
        raw_synthetic_prob = local_ai_sum

    cal_temp, cal_bias, ai_thresh, human_thresh, is_calibrated = _load_calibration_params(domain)
    calibrated_prob = _calibrate_ensemble_prob(raw_synthetic_prob, cal_temp, cal_bias)

    disagreement, true_conflict, had_outlier = _assess_model_consensus(ai_probs_by_model)

    pixel_splice_anomaly = (
        domain == "photo"
        and pixel_stats.get("ela_anomaly_ratio", 0.0) >= 3.5
        and pixel_stats.get("noise_spread", 0.0) >= 2.5
        and calibrated_prob >= 0.20
    )

    reliability_factor, quality_notes, low_reliability = _compute_reliability_adjustment(
        min_dim=min_dim,
        compression_info=compression_info,
        disagreement=disagreement,
        true_conflict=true_conflict,
        has_regional_composite=bool(regional_composite_note),
        max_view_spread=max_view_spread,
        max_flip_delta=max_flip_delta,
        pixel_splice_anomaly=pixel_splice_anomaly,
        pixel_stats=pixel_stats,
    )
    synthetic_prob = 0.5 + (calibrated_prob - 0.5) * reliability_factor

    limits: list[str] = []
    if provenance["ai_tags"]:
        synthetic_prob = max(synthetic_prob, 0.96)
        limits.append("Confirmed embedded AI provenance metadata combined with visual model analysis.")
    elif regional_composite_note:
        limits.append(regional_composite_note)
    elif true_conflict:
        limits.append(
            f"Models showed mixed signals (spread {disagreement:.0%}); confidence dampened toward uncertain."
        )
    elif had_outlier:
        limits.append(
            f"Majority detectors agreed within {disagreement:.0%}; single outlier score tempered."
        )

    limits.extend(quality_notes)

    if domain == "graphic_text":
        limits.append("UI screenshot or graphic layout detected; non-photographic pixels affect scoring.")
    elif domain == "document":
        limits.append("Document/notebook photo detected; routed away from art/SDXL detectors.")
    elif domain == "illustration":
        limits.append("2D artwork/illustration detected; routed to illustration-aware detectors.")

    if not limits:
        if len(ai_probs_by_model) > 1:
            limits.append("All active detectors agreed on this classification.")
        elif synthetic_prob >= 0.85:
            limits.append("High-confidence synthetic texture and generative lighting patterns detected.")
        elif synthetic_prob <= 0.15:
            limits.append("Consistent optical camera textures detected with minimal AI synthesis signal.")
        else:
            limits.append("Heavy JPEG recompression, cropping, or filters can reduce pixel reliability.")

    real_prob = 1.0 - synthetic_prob
    edit_score, edit_evidence, edit_forensics = _compute_edit_signal(
        domain=domain,
        ai_prob=synthetic_prob,
        raw_ai_prob=raw_synthetic_prob,
        smaug_prob=smaug_prob_hint,
        provenance=provenance,
        pixel_stats=pixel_stats,
        regional_composite_note=regional_composite_note,
        pixel_splice_anomaly=pixel_splice_anomaly,
        max_view_spread=max_view_spread,
        max_flip_delta=max_flip_delta,
    )
    verdict, signal_level, edit_classification, edit_note, edit_candidate = _classify_verdict_and_edit(
        ai_prob=synthetic_prob,
        raw_ai_prob=raw_synthetic_prob,
        smaug_prob=smaug_prob_hint,
        edit_score=edit_score,
        edit_evidence=edit_evidence,
        true_conflict=true_conflict,
        min_dim=min_dim,
        domain=domain,
        ai_threshold=ai_thresh,
        human_threshold=human_thresh,
        low_reliability=low_reliability,
        provenance=provenance,
        pixel_stats=pixel_stats,
        regional_composite_note=regional_composite_note,
        pixel_splice_anomaly=pixel_splice_anomaly,
        max_view_spread=max_view_spread,
    )
    if edit_note and edit_note not in limits:
        if limits and limits[0].startswith((
            "All active detectors agreed",
            "Heavy JPEG recompression",
            "High-confidence synthetic",
            "Consistent optical camera",
        )):
            limits[0] = edit_note
        else:
            limits.insert(0, edit_note)

    confidence_score = max(real_prob, synthetic_prob)

    _emit(4, "Calibrating & Building Heatmaps", "Applying domain calibration and preparing forensic overlays...")
    _store_heatmap_state(result_token, forensic_base, model_scores)

    inference_time_ms = int((time.perf_counter() - start_time) * 1000)
    logger.info("Detection (without heatmaps) took %d ms (threads=%d)", inference_time_ms, _CPU_THREADS)

    arch_label = " + ".join(m["model"].split("/")[-1] for m in model_scores)
    top_candidate = (
        edit_candidate
        or (provenance["ai_tags"][0] if provenance["ai_tags"] else f"Domain: {domain.replace('_', ' ').title()}")
    )

    return {
        "verdict": verdict,
        "confidence_score": round(confidence_score, 4),
        "ai_likelihood": round(synthetic_prob, 4),
        "edit_likelihood": edit_score,
        "signal_level": signal_level,
        "probabilities": {
            "real": round(real_prob, 4),
            "edited": edit_score,
            "synthetic": round(synthetic_prob, 4),
        },
        "attribution": {
            "top_candidate": top_candidate,
            "candidates": [],
        },
        "heatmaps": {},
        "heatmap_token": result_token,
        "forensics": {
            "detected_domain": domain,
            "edit_classification": edit_classification,
            "edit_evidence": edit_evidence,
            "edit_forensics": edit_forensics,
            "domain_scores": domain_scores,
            "image_dimensions": f"{width}x{height}",
            "raw_ai_likelihood": round(raw_synthetic_prob, 4),
            "applied_thresholds": {
                "human_threshold": round(human_thresh, 2),
                "ai_threshold": round(ai_thresh, 2),
            },
            "reliability_factor": round(reliability_factor, 4),
            "agreement_strength": (
                "strong"
                if (
                    len(ai_probs_by_model) >= 2
                    and reliability_factor >= 0.99
                    and disagreement <= 0.15
                    and max_view_spread <= 0.15
                )
                else ("mixed" if (true_conflict or reliability_factor < 0.85) else "moderate")
            ),
            "compression": compression_info,
            "pixel_forensics": pixel_stats,
            "view_instability": {
                "max_view_spread": round(max_view_spread, 4),
                "max_flip_delta": round(max_flip_delta, 4),
            },
            "model_disagreement": round(disagreement, 4),
            "model_breakdown": model_scores,
            "metadata_signals": {
                "ai_provenance_tags": provenance["ai_tags"],
                "ai_edit_tags": provenance["ai_edit_tags"],
                "editor_software": provenance["editor_software"],
                "camera_exif": provenance["camera_fields"],
                "modified_after_capture": provenance["modified_after_capture"],
            },
            "loader_warnings": list(_LOAD_WARNINGS),
            "limits": limits,
        },
        "model_info": {
            "architecture": f"Domain-Aware Ensemble ({arch_label}, CPU)",
            "calibrated": is_calibrated,
            "calibration_mode": "empirical_platt" if is_calibrated else "prior_temperature",
            "temperature": round(cal_temp, 4),
            "inference_time_ms": inference_time_ms,
        },
    }


# --------------------------------------------------------------------------------------
# Public API: caching, serialization, heatmap handling
# --------------------------------------------------------------------------------------
def _config_fingerprint() -> str:
    """Anything that can change a score goes here, so cached results never go stale."""
    try:
        cal_mtime = CALIBRATION_PATH.stat().st_mtime_ns
    except OSError:
        cal_mtime = 0
    parts = [
        RESULT_VERSION,
        SMAUG_MODEL_ID, ONNX_DUAL_MODEL_ID, SIGLIP_MODEL_ID, SWINV2_MODEL_ID, SWIN_MODEL_ID,
        ART_VIT_MODEL_ID, CLIP_DOMAIN_MODEL_ID,
        str(ENABLE_DOMAIN_ROUTING), DETECTOR_PROFILE, str(FAST_CASCADE), str(FULL_TTA),
        str(TEMPERATURE), str(ENSEMBLE_TEMPERATURE), str(ENSEMBLE_BIAS), _SMAUG_CROPS,
        "se1" if (SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET) else "se0",
        str(cal_mtime),
    ]
    return "|".join(parts)


def _cache_get(key: str) -> dict[str, Any] | None:
    if RESULT_CACHE_SIZE <= 0:
        return None
    with _RESULT_LOCK:
        hit = _RESULT_CACHE.get(key)
        if hit is None:
            return None
        _RESULT_CACHE.move_to_end(key)
        return copy.deepcopy(hit)


def _cache_put(key: str, result: dict[str, Any]) -> None:
    if RESULT_CACHE_SIZE <= 0:
        return
    # Do not cache results produced while a model was unavailable: they would hide a later recovery.
    if any(v is None for v in _LOADED_POOL.values()):
        return
    with _RESULT_LOCK:
        _RESULT_CACHE[key] = copy.deepcopy(result)
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > RESULT_CACHE_SIZE:
            _RESULT_CACHE.popitem(last=False)


def clear_result_cache() -> None:
    with _RESULT_LOCK:
        _RESULT_CACHE.clear()
    with _HEATMAP_LOCK:
        _HEATMAP_STATE.clear()


def run_ai_detection(image_bytes: bytes, progress_cb: Any = None, include_heatmaps: bool = True) -> dict:
    """
    Public entry point (same signature as before, plus include_heatmaps).

    include_heatmaps=True  : behaves like the original (heatmaps inside the result).
    include_heatmaps=False : returns the verdict sooner; fetch overlays later with
                             render_heatmaps(result["heatmap_token"]).
    """
    t_call = time.perf_counter()
    token = hashlib.sha256(image_bytes).hexdigest() + "|" + _config_fingerprint()

    def _attach_heatmaps(res: dict[str, Any]) -> None:
        if not include_heatmaps:
            return
        t_hm = time.perf_counter()
        res["heatmaps"] = render_heatmaps(token) or _rebuild_heatmaps(
            token, image_bytes, (res.get("forensics") or {}).get("model_breakdown", [])
        )
        res["model_info"]["inference_time_ms"] += int((time.perf_counter() - t_hm) * 1000)

    cached = _cache_get(token)
    if cached is not None:
        cached["model_info"]["inference_time_ms"] = int((time.perf_counter() - t_call) * 1000)
        cached["model_info"]["cache_hit"] = True
        _attach_heatmaps(cached)
        return cached

    with _DETECT_SEM:
        # Another request for the same image may have finished while this one was waiting.
        cached = _cache_get(token)
        if cached is not None:
            cached["model_info"]["inference_time_ms"] = int((time.perf_counter() - t_call) * 1000)
            cached["model_info"]["cache_hit"] = True
            _attach_heatmaps(cached)
            return cached

        result = _run_ai_detection_impl(image_bytes, progress_cb, token)

    _cache_put(token, result)
    _attach_heatmaps(result)
    return result


# --------------------------------------------------------------------------------------
# Warm-up
# --------------------------------------------------------------------------------------
def warmup_detectors() -> None:
    """
    Preload core router and primary detectors, then run one dummy inference on each.
    Loading happens outside the detection semaphore (it is mostly disk I/O); the dummy
    inferences take it, so they never overlap with a real analysis on the CPU.
    """
    try:
        dummy = Image.new("RGB", (256, 256), (128, 128, 128))

        clip = (
            _get_or_load("clip_router", _load_clip_router, CLIP_DOMAIN_MODEL_ID)
            if ENABLE_DOMAIN_ROUTING
            else None
        )
        smaug = onnx_dual = siglip = None
        if DETECTOR_PROFILE == "max":
            smaug = _get_or_load("smaug", _load_smaug_detector, SMAUG_MODEL_ID)
            onnx_dual = _load_optional_onnx_dual()
            if onnx_dual is None:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)

        with _DETECT_SEM:
            if clip is not None:
                try:
                    _classify_visual_domain(dummy)
                except Exception as exc:
                    logger.warning("CLIP dummy inference skipped: %s", exc)
            if smaug is not None:
                try:
                    _score_smaug_detector(smaug, dummy)
                except Exception as exc:
                    logger.warning("Smaug dummy inference skipped: %s", exc)
            if onnx_dual is not None:
                try:
                    _score_onnx_dual_detector(onnx_dual, dummy)
                except Exception as exc:
                    logger.warning("ONNX dual dummy inference skipped: %s", exc)
            if siglip is not None:
                try:
                    views, weights, _ = _build_tta_views(dummy)
                    _score_hf_detector(siglip, views, weights)
                except Exception as exc:
                    logger.warning("SigLIP dummy inference skipped: %s", exc)
    except Exception as exc:
        logger.warning("Background detector warmup skipped: %s", exc)


def trigger_background_warmup() -> None:
    """Kick off background warmup once (call it after login or on the first upload)."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True
    threading.Thread(target=warmup_detectors, daemon=True).start()
