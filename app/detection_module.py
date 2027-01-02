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

def _cpu_threads(env_file: Path) -> int:
    # main loads dotenv after this import. Keep unrelated settings out of os.environ.
    value = os.getenv("APAT_CPU_THREADS")
    if value is None and env_file.is_file():
        from dotenv import dotenv_values
        value = dotenv_values(env_file, interpolate=False).get("APAT_CPU_THREADS")
    return int(value or "4")


_CPU_THREADS = _cpu_threads(Path(__file__).resolve().parents[1] / ".env")
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Set APAT_OFFLINE=true once all models are downloaded: removes Hub network checks.
if os.getenv("APAT_OFFLINE", "false").lower() in {"1", "true", "yes"}:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import ExifTags, Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    CLIPModel,
    CLIPProcessor,
)

logger = logging.getLogger(__name__)

try:
    import forensic_visualization as _fv
except ImportError:  # pragma: no cover
    from . import forensic_visualization as _fv

try:
    import model_attribution as _ma
except ImportError:  # pragma: no cover
    from . import model_attribution as _ma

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
CLIP_OOD_COSINE_THRESHOLD = float(os.getenv("APAT_OOD_COSINE_THRESHOLD", "0.155"))

# Optional commercial boost (Sightengine free tier: 2,000 checks/month)
SIGHTENGINE_API_USER = os.getenv("SIGHTENGINE_API_USER", "").strip()
SIGHTENGINE_API_SECRET = os.getenv("SIGHTENGINE_API_SECRET", "").strip()

DETECTOR_PROFILE = os.getenv("AI_DETECTOR_PROFILE", "max").strip().lower()
FAST_CASCADE = os.getenv("AI_DETECTOR_FAST_CASCADE", "true").lower() in {"1", "true", "yes"}
FULL_TTA = os.getenv("AI_DETECTOR_FULL_TTA", "false").lower() in {"1", "true", "yes"}
TEMPERATURE = max(0.5, float(os.getenv("DETECTOR_TEMPERATURE", "1.25")))
ENSEMBLE_TEMPERATURE = max(0.5, float(os.getenv("DETECTOR_ENSEMBLE_TEMP", "1.25")))
ENSEMBLE_BIAS = float(os.getenv("DETECTOR_ENSEMBLE_BIAS", "0.0"))
CALIBRATION_PATH = Path(
    os.getenv("DETECTOR_CALIBRATION_FILE", str(Path(__file__).resolve().with_name("calibration.json")))
)

# "auto" runs 3 crops on portrait/landscape photos (aspect >= 1.25) so background bokeh isn't missed; set "1" or "3" to override
_SMAUG_CROPS = os.getenv("AI_DETECTOR_SMAUG_CROPS", "auto").strip().lower()

# Performance / caching settings
RESULT_CACHE_SIZE = max(0, int(os.getenv("APAT_RESULT_CACHE_SIZE", "64")))
HEATMAP_STATE_SIZE = max(1, int(os.getenv("APAT_HEATMAP_STATE_SIZE", "24")))
LOAD_RETRY_SECONDS = max(0, int(os.getenv("APAT_LOAD_RETRY_SECONDS", "300")))
RESULT_VERSION = os.getenv("APAT_RESULT_VERSION", "14")  # bump manually to invalidate cached results
PHASE5C_DETECTION = os.getenv("APAT_PHASE5C_DETECTION", "true").lower() in {"1", "true", "yes"}
ENHANCED_FORENSIC_VIZ = os.getenv("APAT_ENHANCED_FORENSIC_VIZ", "true").lower() in {"1", "true", "yes"}
ELA_DISPLAY_GAIN = min(8.0, max(1.0, float(os.getenv("APAT_ELA_DISPLAY_GAIN", "1.0"))))
ENABLE_DEEP_ATTRIBUTION = os.getenv("APAT_ENABLE_DEEP_ATTRIBUTION", "true").lower() in {"1", "true", "yes"}
DEEP_ATTRIBUTION_BATCH_SIZE = max(1, min(10, int(os.getenv("APAT_ATTRIBUTION_BATCH_SIZE", "10"))))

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
_LOAD_WARNINGS: dict[str, str] = {}
_SUBSYSTEM_ERRORS: dict[str, str] = {}
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False

# One detection at a time: concurrent runs would share the same few CPU threads and all slow down.
_DETECT_SEM = threading.BoundedSemaphore(1)
# Helper pool for work that overlaps with neural inference (forensics, network call).
_AUX_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apat-aux")

_RESULT_CACHE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_RESULT_LOCK = threading.Lock()
_CACHE_HITS = 0
_CACHE_MISSES = 0
_HEATMAP_STATE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_HEATMAP_LOCK = threading.Lock()
_ATTR_CACHE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_ATTR_LOCK = threading.Lock()
_CAL_CACHE: dict[str, Any] = {"mtime": None, "cfg": None}

_AI_METADATA_MARKERS = {
    "trainedalgorithmicmedia": "IPTC DigitalSourceType: Trained Algorithmic Media",
    "compositewithtrainedalgorithmicmedia": "IPTC DigitalSourceType: Composite AI Media",
    "made with google ai": "Google AI (Gemini / Imagen) metadata",
    "google generative ai": "Google Generative AI metadata",
    "imagen": "Google Imagen metadata tag",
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

_EXPLICIT_AI_TAG_PREFIXES = (
    "IPTC DigitalSourceType:",
    "C2PA Signed AI",
    "Google AI",
    "Google Generative AI",
    "Google Imagen",
    "Visible Gemini corner watermark",
    "ComfyUI",
    "AUTOMATIC1111",
    "Stable Diffusion",
    "Midjourney",
    "DALL-E",
    "OpenAI GPT-Image",
    "Adobe Firefly",
    "SynthID",
    "NovelAI",
)

_GEMINI_ASTROID_KERNELS: dict[int, Any] = {}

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


def _compile_marker_patterns(markers: dict[str, str]) -> list[tuple[re.Pattern[str], str]]:
    """Compile word-boundary patterns so markers never match inside binary noise or words like canvas/canva."""
    return [(re.compile(rf"\b{re.escape(marker)}\b", re.IGNORECASE), label) for marker, label in markers.items()]


_AI_METADATA_PATTERNS = _compile_marker_patterns(_AI_METADATA_MARKERS)
_EDITOR_SOFTWARE_PATTERNS = _compile_marker_patterns(_EDITOR_SOFTWARE_MARKERS)
_AI_EDIT_PATTERNS = _compile_marker_patterns(_AI_EDIT_MARKERS)
_XMP_PACKET_RE = re.compile(
    r"<(?:x:xmpmeta|rdf:RDF)\b[\s\S]*?(?:</(?:x:xmpmeta|rdf:RDF)>|$)|<\?xpacket\b[\s\S]*?\?>",
    re.IGNORECASE,
)
_XMP_PHOTOSHOP_HISTORY_RE = re.compile(r"\bphotoshop:history\b", re.IGNORECASE)
_XMP_MM_HISTORY_RE = re.compile(r"\bxmpmm:history\b", re.IGNORECASE)
_XMP_MM_ACTION_RE = re.compile(r"\b(?:stevt:action|saved)\b", re.IGNORECASE)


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
            _LOAD_WARNINGS.pop(cache_key, None)
            if cache_key == "onnx_dual":
                _SUBSYSTEM_ERRORS.pop("onnxruntime", None)
            return loaded
        except Exception as exc:
            msg = f"{model_id} skipped ({type(exc).__name__}: {exc})"
            logger.warning(msg)
            _LOAD_WARNINGS[cache_key] = msg
            if cache_key == "onnx_dual":
                _SUBSYSTEM_ERRORS["onnxruntime"] = f"{type(exc).__name__}: {exc}"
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
    max_cosine: float | None = None
    if text_emb is not None:
        pixel_values = router["processor"](images=center_sq, return_tensors="pt")["pixel_values"].to(DEVICE)
        with torch.inference_mode():
            img_emb = router["model"].get_image_features(pixel_values=pixel_values)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            cosine_sims = (img_emb @ text_emb.T)[0]
            max_cosine = float(cosine_sims.max().item())
            logits = router["model"].logit_scale.exp() * cosine_sims
            probs = torch.softmax(logits, dim=-1)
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
            try:
                scale = float(router["model"].logit_scale.exp().item())
                if scale > 0:
                    max_cosine = float((logits / scale).max().item())
            except Exception as exc:
                logger.debug("CLIP logit_scale unavailable for OOD check (%s)", exc)

    domain_scores = {
        key: round(float(probs[i].item()), 4) for i, key in enumerate(_DOMAIN_KEYS)
    }
    photo_score = domain_scores["photo"]
    ill_thresh = 0.75 if PHASE5C_DETECTION else 0.55
    ill_margin = 0.30 if PHASE5C_DETECTION else 0.20
    if domain_scores["illustration"] >= ill_thresh and (domain_scores["illustration"] - photo_score) >= ill_margin:
        best_domain = "illustration"
    elif domain_scores["document"] >= 0.60 and (domain_scores["document"] - photo_score) >= 0.25:
        best_domain = "document"
    elif domain_scores["graphic_text"] >= 0.55 and (domain_scores["graphic_text"] - photo_score) >= 0.18:
        best_domain = "graphic_text"
    else:
        best_domain = "photo"
    if max_cosine is not None:
        domain_scores["_clip_max_cosine"] = round(max_cosine, 4)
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

    if PHASE5C_DETECTION and DETECTOR_PROFILE == "max":
        swinv2 = _get_or_load("swinv2", _load_hf_classifier, SWINV2_MODEL_ID)
        onnx_dual = None if FAST_CASCADE else _load_optional_onnx_dual()
        if domain == "illustration":
            art_vit = _get_or_load("art_vit", _load_hf_classifier, ART_VIT_MODEL_ID)
            for det, w in ((smaug, 0.50), (art_vit, 0.35), (swinv2, 0.15), (onnx_dual, 0.23)):
                if det is not None:
                    weighted_models.append((det, w))
            if FAST_CASCADE and onnx_dual is None and len(weighted_models) < 2:
                onnx_dual = _load_optional_onnx_dual()
                if onnx_dual is not None:
                    weighted_models.append((onnx_dual, 0.25))
        elif smaug is not None:
            weighted_models.append((smaug, 0.50))
            if onnx_dual is not None:
                weighted_models.append((onnx_dual, 0.30))
            if swinv2 is not None:
                weighted_models.append((swinv2, 0.20))
            if onnx_dual is None and swinv2 is None:
                siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
                if siglip is not None:
                    weighted_models.append((siglip, 0.30))
        else:
            onnx_dual = _load_optional_onnx_dual()
            siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
            if onnx_dual is not None:
                weighted_models.append((onnx_dual, 0.55))
            if swinv2 is not None:
                weighted_models.append((swinv2, 0.30))
            if siglip is not None:
                weighted_models.append((siglip, 0.15))

        if not weighted_models:
            raise RuntimeError("No AI detection models could be loaded. Check Python dependencies and network cache.")
        total_w = sum(w for _, w in weighted_models)
        return [(det, w / total_w) for det, w in weighted_models]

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


def _inspect_c2pa_manifest(image_bytes: bytes, mime_hint: str) -> dict[str, Any]:
    """Verify signed C2PA Content Credentials via optional c2pa-python when installed."""
    out = {"c2pa_verified": False, "ai_tags": [], "ai_edit_tags": [], "editor_software": [], "camera_fields": [], "modified": False}
    if importlib.util.find_spec("c2pa") is None:
        return out
    try:
        import c2pa  # type: ignore[import-not-found]

        manifest_json = None
        stream = io.BytesIO(image_bytes)
        if hasattr(c2pa, "Reader"):
            try:
                with c2pa.Reader(mime_hint, stream) as reader:
                    manifest_json = reader.json()
            except TypeError:
                stream.seek(0)
                reader = c2pa.Reader(mime_hint, stream)
                manifest_json = reader.json()
        with _MODEL_LOCK:
            _SUBSYSTEM_ERRORS.pop("c2pa", None)
        if not manifest_json:
            return out

        store = json.loads(manifest_json) if isinstance(manifest_json, str) else manifest_json
        active_id = store.get("active_manifest")
        active = (store.get("manifests") or {}).get(active_id) or {}
        if not active:
            return out

        out["c2pa_verified"] = True
        generator = str(active.get("claim_generator") or active.get("claim_generator_info", [{}])[0].get("name", "") or "Content Credentials").split("/")[0].strip()
        raw_manifest = json.dumps(active).lower()

        if "compositewithtrainedalgorithmicmedia" in raw_manifest:
            out["ai_edit_tags"].append(f"C2PA Composite AI ({generator})")
            out["modified"] = True
        elif "trainedalgorithmicmedia" in raw_manifest or any(k in raw_manifest for k in ("openai", "gpt-image", "dall-e", "firefly", "imagen", "midjourney")):
            out["ai_tags"].append(f"C2PA Signed AI ({generator})")
        elif "digitalcapture" in raw_manifest:
            out["camera_fields"].append(f"C2PA Camera={generator}")

        if "c2pa.edited" in raw_manifest:
            out["modified"] = True
            for pattern, label in _EDITOR_SOFTWARE_PATTERNS:
                if pattern.search(raw_manifest) and label not in out["editor_software"]:
                    out["editor_software"].append(label)
    except Exception as exc:
        err_l = f"{type(exc).__name__} {exc}".lower()
        if any(tok in err_l for tok in ("manifestnotfound", "jumbfnotfound", "no active", "not found")):
            logger.debug("No C2PA manifest in image (%s: %s)", type(exc).__name__, exc)
            with _MODEL_LOCK:
                _SUBSYSTEM_ERRORS.pop("c2pa", None)
        else:
            logger.warning("C2PA manifest verification failed (%s: %s)", type(exc).__name__, exc)
            with _MODEL_LOCK:
                _SUBSYSTEM_ERRORS["c2pa"] = f"{type(exc).__name__}: {exc}"
    return out


def _inspect_provenance(image_bytes: bytes) -> dict[str, Any]:
    """Inspect C2PA Content Credentials, EXIF, PNG chunks, and extracted XMP XML."""
    ai_tags: list[str] = []
    verified_ai_tags: list[str] = []
    ai_edit_tags: list[str] = []
    verified_ai_edit_tags: list[str] = []
    editor_software: list[str] = []
    camera_fields: list[str] = []
    verified_camera_fields: list[str] = []
    modified_after_capture = False
    c2pa_present = False
    c2pa_verified = False

    try:
        fmt_upper = ""
        structured_parts: list[str] = []
        provenance_parts: list[str] = []
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt_upper = (img.format or "JPEG").upper()
            for key, val in (img.info or {}).items():
                key_l = str(key).lower()
                if isinstance(val, (bytes, bytearray)):
                    # Decode structured XMP packets from img.info while skipping binary ICC/EXIF blobs.
                    if "xmp" in key_l:
                        xmp_str = bytes(val).decode("utf-8", errors="ignore")[:80000]
                        if xmp_str:
                            structured_parts.append(xmp_str)
                            provenance_parts.append(xmp_str)
                    continue
                if key_l in {"parameters", "prompt", "workflow"} and val:
                    ai_tags.append(f"Embedded generation chunk: {key}")
                info_entry = f"{key}:{str(val)[:40000]}"
                structured_parts.append(info_entry)
                provenance_parts.append(info_entry)

            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif.items()}
                for hw_key in ("Make", "Model", "LensModel"):
                    if tag_map.get(hw_key):
                        camera_fields.append(f"{hw_key}={tag_map[hw_key].strip()}")
                for sw_key in ("Software", "ProcessingSoftware"):
                    if tag_map.get(sw_key):
                        structured_parts.append(tag_map[sw_key])
                        provenance_parts.append(tag_map[sw_key])
                for meta_key in ("ImageDescription", "Artist", "UserComment"):
                    if tag_map.get(meta_key):
                        provenance_parts.append(tag_map[meta_key])
                t_orig = _parse_exif_dt(tag_map.get("DateTimeOriginal") or exif.get(36867))
                t_mod = _parse_exif_dt(tag_map.get("DateTime") or exif.get(306))
                if t_orig is not None and t_mod is not None and (t_mod - t_orig) > 120.0:
                    modified_after_capture = True

        mime_map = {"JPEG": "image/jpeg", "JPG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
        c2pa_res = _inspect_c2pa_manifest(image_bytes, mime_map.get(fmt_upper, "image/jpeg"))
        if c2pa_res["c2pa_verified"]:
            c2pa_verified = True
            c2pa_present = True
            verified_ai_tags = list(c2pa_res["ai_tags"])
            verified_ai_edit_tags = list(c2pa_res["ai_edit_tags"])
            verified_camera_fields = list(c2pa_res["camera_fields"])
            ai_tags.extend(t for t in c2pa_res["ai_tags"] if t not in ai_tags)
            ai_edit_tags.extend(t for t in c2pa_res["ai_edit_tags"] if t not in ai_edit_tags)
            editor_software.extend(t for t in c2pa_res["editor_software"] if t not in editor_software)
            camera_fields.extend(t for t in c2pa_res["camera_fields"] if t not in camera_fields)
            modified_after_capture = modified_after_capture or c2pa_res["modified"]

        scan_slice = image_bytes[:524288]
        if b"c2pa" in scan_slice or b"caBX" in scan_slice:
            c2pa_present = True

        # Extract XMP XML packets cleanly for software/edit inspection instead of scanning raw binary bytes.
        raw_header_str = scan_slice.decode("utf-8", errors="ignore")
        for xmp_pkt in _XMP_PACKET_RE.findall(raw_header_str):
            pkt = xmp_pkt[:100000]
            structured_parts.append(pkt)
            provenance_parts.append(pkt)

        # Scan only printable pre-pixel header strings (before JPEG SOS / PNG IDAT) for AI provenance URIs/tags.
        pre_pixel_slice = scan_slice
        if fmt_upper in {"JPEG", "JPG"} and b"\xff\xda" in scan_slice:
            pre_pixel_slice = scan_slice.split(b"\xff\xda", 1)[0]
        elif fmt_upper == "PNG" and b"IDAT" in scan_slice:
            pre_pixel_slice = scan_slice.split(b"IDAT", 1)[0]
        ascii_runs = [run.decode("ascii", errors="ignore") for run in re.findall(rb"[ -~]{8,}", pre_pixel_slice)]
        if ascii_runs:
            provenance_parts.append(" ".join(ascii_runs))

        structured_text = " ".join(structured_parts)
        provenance_text = " ".join(provenance_parts)

        if _XMP_PHOTOSHOP_HISTORY_RE.search(structured_text) or (
            _XMP_MM_HISTORY_RE.search(structured_text) and _XMP_MM_ACTION_RE.search(structured_text)
        ):
            modified_after_capture = True

        for pattern, label in _AI_METADATA_PATTERNS:
            if pattern.search(provenance_text) and label not in ai_tags:
                ai_tags.append(label)
        for pattern, label in _AI_EDIT_PATTERNS:
            if pattern.search(structured_text) and label not in ai_edit_tags:
                ai_edit_tags.append(label)
        for pattern, label in _EDITOR_SOFTWARE_PATTERNS:
            if pattern.search(structured_text) and label not in editor_software:
                editor_software.append(label)
    except Exception as exc:
        logger.warning("Metadata provenance inspection failed (%s: %s)", type(exc).__name__, exc)

    return {
        "ai_tags": ai_tags,
        "verified_ai_tags": verified_ai_tags,
        "ai_edit_tags": ai_edit_tags,
        "verified_ai_edit_tags": verified_ai_edit_tags,
        "editor_software": editor_software,
        "camera_fields": camera_fields,
        "verified_camera_fields": verified_camera_fields,
        "modified_after_capture": modified_after_capture,
        "c2pa_present": c2pa_present,
        "c2pa_verified": c2pa_verified,
    }


def _get_gemini_astroid_kernel(size: int):
    """Build and cache zero-mean unit-norm 4-point astroid star kernel matching Gemini's corner badge."""
    kern = _GEMINI_ASTROID_KERNELS.get(size)
    if kern is not None:
        return kern
    import numpy as np

    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    nx = np.abs((xx - c) / max(1.0, c * 0.92))
    ny = np.abs((yy - c) / max(1.0, c * 0.92))
    dist = np.power(nx, 0.62) + np.power(ny, 0.62)
    star = np.clip(1.0 - (dist - 0.92) / 0.16, 0.0, 1.0)
    k = star - float(np.mean(star))
    norm = float(np.sqrt(np.sum(k * k))) + 1e-6
    kern = (k / norm).astype(np.float32)
    _GEMINI_ASTROID_KERNELS[size] = kern
    return kern


def _detect_gemini_corner_watermark(rgb_img: Image.Image) -> dict[str, Any]:
    """Detect visible 4-pointed Gemini sparkle watermark in the bottom-right corner."""
    w, h = rgb_img.size
    if min(w, h) < 200:
        return {"detected": False, "corr": 0.0}
    try:
        import numpy as np

        box = max(48, int(round(min(w, h) * 0.14)))
        crop = rgb_img.crop((w - box, h - box, w, h)).resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32)
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        sat = (np.max(arr, axis=2) - np.min(arr, axis=2)) / np.maximum(1.0, np.max(arr, axis=2))

        best_r = 0.0
        best_info: dict[str, Any] = {}
        for ksz in (27, 37, 47, 57):
            kern = _get_gemini_astroid_kernel(ksz)
            half = ksz // 2
            y_lo = max(half + 4, 34)
            y_hi = min(116 - half, 102)
            x_lo = max(half + 4, 34)
            x_hi = min(116 - half, 102)
            if y_hi <= y_lo or x_hi <= x_lo:
                continue
            for cy in range(y_lo, y_hi, 2):
                for cx in range(x_lo, x_hi, 2):
                    patch = gray[cy - half:cy + half + 1, cx - half:cx + half + 1]
                    if float(np.std(patch)) < 12.0:
                        continue
                    centered = patch - float(np.mean(patch))
                    p_norm = centered / (float(np.sqrt(np.sum(centered * centered))) + 1e-6)
                    corr = float(np.sum(p_norm * kern))
                    if corr > best_r:
                        core_sat = float(np.mean(sat[cy - 2:cy + 3, cx - 2:cx + 3]))
                        center_diff = float(np.mean(patch[half - 2:half + 3, half - 2:half + 3])) - float(np.percentile(patch, 25))
                        best_r = corr
                        best_info = {
                            "corr": round(corr, 3),
                            "core_sat": round(core_sat, 3),
                            "center_diff": round(center_diff, 1),
                        }

        detected = (
            best_r >= 0.78
            and best_info.get("center_diff", 0.0) >= 26.0
            and best_info.get("core_sat", 1.0) <= 0.22
        )
        return {"detected": detected, **best_info}
    except Exception as exc:
        logger.debug("Gemini corner watermark check skipped (%s: %s)", type(exc).__name__, exc)
        return {"detected": False, "corr": 0.0}


def _decode_rgb_image(image_bytes: bytes) -> Image.Image:
    """Decode bytes in RAM, fix EXIF orientation, and composite alpha cleanly."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        # exif_transpose returns a detached image even for orientation 1.
        if img.mode == "RGB":
            return img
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
    if _SMAUG_CROPS == "auto":
        if PHASE5C_DETECTION:
            n_crops: int | None = 3
        else:
            w, h = rgb_img.size
            aspect = max(w, h) / max(1, min(w, h))
            n_crops = 3 if aspect >= 1.25 else 1
    elif _SMAUG_CROPS.isdigit():
        n_crops = 3 if int(_SMAUG_CROPS) >= 2 else 1
    else:
        n_crops = None

    if n_crops is not None:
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
    native_rgb: Image.Image | None = None,
) -> tuple[float, list[float]]:
    import numpy as np

    w, h = rgb_img.size
    min_dim = min(w, h)
    max_dim = max(w, h)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    if PHASE5C_DETECTION:
        # Official whole-image resize (no center-crop distortion, no 1:1 DSLR false-positive injection)
        global_input = native_rgb if native_rgb is not None else rgb_img
        global_prob = _run_onnx_crop(det, global_input, mean, std)
        region_probs: list[float] = []
        if min_dim >= 320 and force_regional_crops:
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
            region_probs = [_run_onnx_crop(det, c, mean, std) for c in extra]
        crop_probs = [global_prob] + region_probs
        return global_prob, crop_probs

    if max_dim / max(1, min_dim) >= 1.65:
        cx0 = (w - min_dim) // 2
        cy0 = (h - min_dim) // 2
        first_crop = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))
    else:
        first_crop = rgb_img

    global_prob = _run_onnx_crop(det, first_crop, mean, std)
    region_probs: list[float] = []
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
        region_probs = [_run_onnx_crop(det, c, mean, std) for c in extra]

    native_probs: list[float] = []
    # Native 1:1 unresized detail pass for high-resolution photos (>1024px) where global thumbnailing wipes sensor grain
    if native_rgb is not None:
        nw, nh = native_rgb.size
        if max(nw, nh) > 1024 and min(nw, nh) >= 512:
            side = min(448, min(nw, nh))
            nx0, ny0 = (nw - side) // 2, (nh - side) // 2
            native_patch = native_rgb.crop((nx0, ny0, nx0 + side, ny0 + side))
            native_probs.append(_run_onnx_crop(det, native_patch, mean, std))

    crop_probs = [global_prob] + region_probs + native_probs
    mean_prob = sum(crop_probs) / len(crop_probs)

    # Spatial splice check compares only spatially distinct regional crops (onnx_region_a vs. onnx_region_b),
    # never the centered 1:1 native detail crop.
    if len(region_probs) >= 2:
        peak_region = max(region_probs)
        min_region = min(region_probs)
        if peak_region >= 0.72 and (peak_region - min_region) >= 0.45:
            return 0.45 * mean_prob + 0.55 * peak_region, crop_probs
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
        active_cfg = (
            cfg["legacy_phase1"]
            if (not PHASE5C_DETECTION and isinstance(cfg.get("legacy_phase1"), dict))
            else cfg
        )
        try:
            temp = float(active_cfg["ensemble_temperature"])
            bias = float(active_cfg.get("ensemble_bias", 0.0))

            domain_cfg = (active_cfg.get("domain_thresholds") or {}).get(domain)
            if isinstance(domain_cfg, dict):
                ai_thresh = float(domain_cfg.get("ai_threshold", default_ai))
                human_thresh = float(domain_cfg.get("human_threshold", default_human))
            else:
                base_ai = float(active_cfg.get("ai_threshold", AI_THRESHOLD))
                base_hu = float(active_cfg.get("human_threshold", HUMAN_THRESHOLD))
                ai_thresh = min(0.95, max(0.55, base_ai + (default_ai - AI_THRESHOLD)))
                human_thresh = max(0.05, min(0.45, base_hu + (default_human - HUMAN_THRESHOLD)))

            if 0.25 <= temp <= 5.0 and 0.05 <= human_thresh < ai_thresh <= 0.95:
                return temp, bias, ai_thresh, human_thresh, True
        except Exception as exc:
            logger.warning("Invalid values in %s (%s); using prior calibration.", CALIBRATION_PATH, exc)

    return ENSEMBLE_TEMPERATURE, ENSEMBLE_BIAS, default_ai, default_human, False


def _fuse_log_odds(weighted_probs: list[tuple[float, float]]) -> float:
    """Fuse multiple independent detectors in Bayesian log-odds space instead of linear averaging."""
    if not weighted_probs:
        return 0.5
    eps = 5e-4 if PHASE5C_DETECTION else 0.012
    total_w = sum(max(0.0, float(w)) for _, w in weighted_probs)
    if total_w <= 0:
        return 0.5
    z = 0.0
    for prob, weight in weighted_probs:
        w_norm = max(0.0, float(weight)) / total_w
        pc = min(1.0 - eps, max(eps, float(prob)))
        z += w_norm * math.log(pc / (1.0 - pc))
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _calibrate_ensemble_prob(raw_prob: float, temp: float, bias: float) -> float:
    """Apply logit-space Platt / temperature scaling to the combined ensemble probability."""
    eps = 5e-4 if PHASE5C_DETECTION else 2e-3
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
    except Exception as exc:
        logger.warning("JPEG quality inspection failed (%s: %s)", type(exc).__name__, exc)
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


_ZONE_COLS = ("A", "B", "C", "D")
_ZONE_ROWS = ("1", "2", "3", "4")
_ZONE_POS_MAP = {
    (0, 0): "Top-Left",      (0, 1): "Upper-Center-L", (0, 2): "Upper-Center-R", (0, 3): "Top-Right",
    (1, 0): "Upper-Left",    (1, 1): "Inner Upper-L",  (1, 2): "Inner Upper-R",  (1, 3): "Upper-Right",
    (2, 0): "Lower-Left",    (2, 1): "Inner Lower-L",  (2, 2): "Inner Lower-R",  (2, 3): "Lower-Right",
    (3, 0): "Bottom-Left",   (3, 1): "Bottom-Center-L",(3, 2): "Bottom-Center-R",(3, 3): "Bottom-Right",
}


def _compute_crop_zone_analysis(
    model_scores: list[dict[str, Any]],
    width: int,
    height: int,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Build a 4x4 spatial AI prior and plain-English directional summary from detector crop views."""
    left_vals: list[float] = []
    right_vals: list[float] = []
    top_vals: list[float] = []
    bottom_vals: list[float] = []
    center_vals: list[float] = []
    native_vals: list[float] = []
    all_view_vals: list[float] = []

    for entry in model_scores or []:
        views = entry.get("views") or {}
        for k, v in views.items():
            try:
                all_view_vals.append(float(v))
            except (TypeError, ValueError):
                continue
        if "left_square" in views and "right_square" in views:
            left_vals.append(float(views["left_square"]))
            right_vals.append(float(views["right_square"]))
        if "top_square" in views and "bottom_square" in views:
            top_vals.append(float(views["top_square"]))
            bottom_vals.append(float(views["bottom_square"]))
        if "onnx_region_a" in views and "onnx_region_b" in views:
            va = float(views["onnx_region_a"])
            vb = float(views["onnx_region_b"])
            if width >= height:
                left_vals.append(va)
                right_vals.append(vb)
            else:
                top_vals.append(va)
                bottom_vals.append(vb)
        if "center_square" in views:
            center_vals.append(float(views["center_square"]))
        if "native_center_crop" in views:
            native_vals.append(float(views["native_center_crop"]))

    base_ai = (
        sum(all_view_vals) / len(all_view_vals)
        if all_view_vals
        else (
            sum(float(m.get("ai_probability", 0.5)) for m in model_scores) / max(1, len(model_scores))
            if model_scores
            else 0.5
        )
    )

    h_delta = (sum(right_vals) / len(right_vals) - sum(left_vals) / len(left_vals)) if (left_vals and right_vals) else 0.0
    v_delta = (sum(bottom_vals) / len(bottom_vals) - sum(top_vals) / len(top_vals)) if (top_vals and bottom_vals) else 0.0
    mid_vals = center_vals + native_vals
    center_delta = ((sum(mid_vals) / len(mid_vals)) - base_ai) if mid_vals else 0.0

    grid: list[list[float]] = []
    col_weights = (-0.5, -0.18, 0.18, 0.5)
    row_weights = (-0.5, -0.18, 0.18, 0.5)
    for r in range(4):
        row_arr: list[float] = []
        for c in range(4):
            val = base_ai + col_weights[c] * h_delta + row_weights[r] * v_delta
            if r in (1, 2) and c in (1, 2):
                val += 0.65 * center_delta
            row_arr.append(round(max(0.0, min(1.0, val)), 4))
        grid.append(row_arr)

    notes: list[str] = []
    if abs(v_delta) >= 0.10:
        side = "lower frame" if v_delta > 0 else "upper frame"
        notes.append(f"{side} +{abs(v_delta) * 100:.0f}% stronger AI signal")
    if abs(h_delta) >= 0.10:
        side = "right side" if h_delta > 0 else "left side"
        notes.append(f"{side} +{abs(h_delta) * 100:.0f}% stronger AI signal")
    if abs(center_delta) >= 0.10 and center_delta > 0:
        notes.append(f"center subject +{center_delta * 100:.0f}% above frame mean")

    if notes:
        notes[0] = notes[0][:1].upper() + notes[0][1:]
        summary = "; ".join(notes)
    else:
        summary = "Even detector response across frame crops"
    return grid, {
        "summary": summary,
        "h_delta": round(h_delta, 4),
        "v_delta": round(v_delta, 4),
        "center_delta": round(center_delta, 4),
    }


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
    except Exception as exc:
        logger.warning("Copy-move forensics failed (%s: %s)", type(exc).__name__, exc)
        return 0


def _compute_native_channel_forensics(rgb_img: Image.Image) -> dict[str, float]:
    """Inspect native 1:1 non-edge RGB and YCbCr noise residuals without bilinear blur."""
    try:
        import numpy as np

        w, h = rgb_img.size
        if min(w, h) < 48:
            return {}
        cw, ch = min(w, 512), min(h, 512)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        crop = rgb_img.crop((x0, y0, x0 + cw, y0 + ch))
        arr = np.asarray(crop, dtype=np.float32)

        hp = arr[1:-1, 1:-1] - 0.25 * (arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:])
        luma = arr[1:-1, 1:-1].mean(axis=2)
        grad = np.abs(arr[1:-1, 2:] - arr[1:-1, :-2]).mean(axis=2) + np.abs(arr[2:, 1:-1] - arr[:-2, 1:-1]).mean(axis=2)
        mask = (grad < 12.0) & (luma > 18.0) & (luma < 238.0)
        if int(mask.sum()) < 200:
            return {}

        r, g, b = hp[:, :, 0][mask], hp[:, :, 1][mask], hp[:, :, 2][mask]
        c_rg = float(np.corrcoef(r, g)[0, 1]) if r.std() > 1e-4 and g.std() > 1e-4 else 0.0
        c_bg = float(np.corrcoef(b, g)[0, 1]) if b.std() > 1e-4 and g.std() > 1e-4 else 0.0
        flat_noise = float((np.abs(r) + np.abs(g) + np.abs(b)).mean() / 3.0)

        ycbcr = np.asarray(crop.convert("YCbCr"), dtype=np.float32)
        hp_c = np.abs(ycbcr[1:-1, 1:-1] - 0.25 * (ycbcr[:-2, 1:-1] + ycbcr[2:, 1:-1] + ycbcr[1:-1, :-2] + ycbcr[1:-1, 2:]))
        cy_rat = float(0.5 * (hp_c[:, :, 1][mask].mean() + hp_c[:, :, 2][mask].mean()) / (hp_c[:, :, 0][mask].mean() + 1e-5))

        return {
            "native_flat_noise": round(flat_noise, 3),
            "native_chroma_ratio": round(cy_rat, 3),
            "native_rgb_corr": round(0.5 * (c_rg + c_bg), 3),
        }
    except Exception as exc:
        logger.warning("Native channel forensics failed (%s: %s)", type(exc).__name__, exc)
        return {}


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

        luma = (
            small_arr[:, :, 0] * 0.299
            + small_arr[:, :, 1] * 0.587
            + small_arr[:, :, 2] * 0.114
        )
        grad_map = np.zeros_like(luma, dtype=np.float32)
        if min(luma.shape) >= 4:
            gx_l = np.abs(luma[:, 1:] - luma[:, :-1])
            gy_l = np.abs(luma[1:, :] - luma[:-1, :])
            grad_map[:, :-1] += 0.5 * gx_l
            grad_map[:, 1:] += 0.5 * gx_l
            grad_map[:-1, :] += 0.5 * gy_l
            grad_map[1:, :] += 0.5 * gy_l

        # Build 4x4 forensic zone metrics (columns A-D, rows 1-4) for explainable localization
        raw_zones: list[dict[str, Any]] = []
        rh, rw = ela_mag.shape
        for r in range(4):
            y0, y1 = (r * rh) // 4, ((r + 1) * rh) // 4
            for c in range(4):
                x0, x1 = (c * rw) // 4, ((c + 1) * rw) // 4
                if y1 <= y0 or x1 <= x0:
                    continue
                z_ela = float(ela_mag[y0:y1, x0:x1].mean())
                z_noise_patch = noise_mag[y0:y1, x0:x1]
                z_noise = float(z_noise_patch.mean())
                z_noise_std = float(z_noise_patch.std())
                z_grad = float(grad_map[y0:y1, x0:x1].mean())
                z_luma = float(luma[y0:y1, x0:x1].mean())
                raw_zones.append({
                    "id": f"{_ZONE_COLS[c]}{_ZONE_ROWS[r]}",
                    "r": r,
                    "c": c,
                    "pos": _ZONE_POS_MAP[(r, c)],
                    "ela": z_ela,
                    "noise": z_noise,
                    "noise_std": z_noise_std,
                    "grad": z_grad,
                    "luma": z_luma,
                    "textured": (z_grad >= 3.8 and 18.0 <= z_luma <= 240.0),
                    "edge_ela": z_ela / (1.0 + 0.045 * z_grad),
                })

        tex_zones = [z for z in raw_zones if z["textured"]]
        ref_pool = tex_zones if len(tex_zones) >= 4 else raw_zones
        med_edge_ela = float(np.median([z["edge_ela"] for z in ref_pool])) if ref_pool else 0.5
        ref_grain = float(np.percentile([z["noise"] for z in ref_pool], 75)) if ref_pool else 2.5

        zone_blocks: list[dict[str, Any]] = []
        for z in raw_zones:
            ela_rel = z["ela"] / max(0.25, med_ela)
            ela_excess = z["edge_ela"] / max(0.15, med_edge_ela)
            smooth_def = (
                max(0.0, (ref_grain - z["noise"]) / max(1.0, ref_grain))
                if z["textured"]
                else 0.0
            )
            zone_blocks.append({
                "id": z["id"],
                "r": z["r"],
                "c": z["c"],
                "pos": z["pos"],
                "ela": round(z["ela"], 2),
                "ela_rel": round(ela_rel, 2),
                "ela_excess": round(ela_excess, 2),
                "noise": round(z["noise"], 2),
                "noise_std": round(z["noise_std"], 2),
                "grad": round(z["grad"], 1),
                "textured": bool(z["textured"]),
                "smooth_deficit": round(smooth_def, 3),
            })

        # Check off-axis outer-ring FFT for periodic GAN upsampling spikes (ignore natural +/- axis lines)
        f_h, f_w = fft_norm.shape
        f_yy, f_xx = np.ogrid[:f_h, :f_w]
        f_dist = np.sqrt((f_yy - f_h // 2) ** 2 + (f_xx - f_w // 2) ** 2)
        off_axis_mask = (
            (f_dist > 0.35 * 0.5 * min(f_h, f_w))
            & (np.abs(f_yy - f_h // 2) > max(6, f_h // 24))
            & (np.abs(f_xx - f_w // 2) > max(6, f_w // 24))
        )
        outer_vals = fft_norm[off_axis_mask]
        outer_fft_spike = (
            float(np.percentile(outer_vals, 99.85) - np.median(outer_vals))
            if outer_vals.size > 16
            else 0.0
        )

        if min(luma.shape) >= 6:
            lap = (
                np.abs(
                    4.0 * luma[1:-1, 1:-1]
                    - luma[:-2, 1:-1]
                    - luma[2:, 1:-1]
                    - luma[1:-1, :-2]
                    - luma[1:-1, 2:]
                )
                / 4.0
            )
            lap_p95 = round(float(np.percentile(lap, 95.0)), 2)
            lap_mean = round(float(lap.mean()), 2)
        else:
            lap_p95 = 0.0
            lap_mean = 0.0

        pixel_stats = {
            "ela_anomaly_ratio": round(ela_ratio, 2),
            "ela8_ratio": round(ela8_ratio, 2),
            "mean_noise": round(float(noise_mag.mean()), 3),
            "noise_spread": round(noise_spread, 3),
            "noise_iqr": round(noise_iqr, 2),
            "high_freq_energy_ratio": round(hf_ratio, 4),
            "fft_outer_spike": round(outer_fft_spike, 3),
            "laplacian_p95": lap_p95,
            "laplacian_mean": lap_mean,
            "tone_clip_ratio": round(clip_bw, 4),
            "saturation_push_ratio": round(extreme_sat, 4),
            "clone_shift_matches": int(clone_matches),
            **_compute_native_channel_forensics(rgb_img),
        }

        return {
            "width": w,
            "height": h,
            "ela_mag": ela_mag,
            "noise_mag": noise_mag,
            "grad_map": grad_map,
            "luma_map": luma.astype(np.float32),
            "fft_norm": fft_norm,
            "ref_grain": round(ref_grain, 3),
            "med_ela": round(med_ela, 3),
            "zone_blocks": zone_blocks,
            "pixel_stats": pixel_stats,
        }
    except Exception as exc:
        logger.warning("Forensic base computation failed (%s: %s)", type(exc).__name__, exc)
        return {}


def _apply_noise_lut(norm_f32):
    """Map [0..1] noise energy: dark slate (smooth/denoised) -> teal (natural grain) -> mint (high texture)."""
    import numpy as np

    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.05 + (t ** 1.4) * 0.62, 0.0, 1.0)
    g = np.clip(0.08 + t * 0.84, 0.0, 1.0)
    b = np.clip(0.16 + np.where(t < 0.55, t * 1.05, 0.58 + (t - 0.55) * 0.55), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _apply_hotspot_lut(norm_f32):
    """Map thresholded [0..1] anomaly values to warm gold-amber -> vivid coral-red."""
    import numpy as np

    t = np.clip(norm_f32, 0.0, 1.0)
    r = np.clip(0.95 + t * 0.05, 0.0, 1.0)
    g = np.clip(0.76 - t * 0.55, 0.0, 1.0)
    b = np.clip(0.12 - t * 0.04, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _load_mono_font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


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
    """Draw crisp viewfinder corner brackets around a 4x4 target zone."""
    a = min(arm, max(6, (x1 - x0) // 3), max(6, (y1 - y0) // 3))
    pts = [
        [(x0, y0 + a), (x0, y0), (x0 + a, y0)],
        [(x1 - a, y0), (x1, y0), (x1, y0 + a)],
        [(x0, y1 - a), (x0, y1), (x0 + a, y1)],
        [(x1 - a, y1), (x1, y1), (x1, y1 - a)],
    ]
    for seg in pts:
        draw.line(seg, fill=color, width=width)


def _draw_hud_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font,
    fill_bg: tuple[int, int, int, int],
    fill_fg: tuple[int, int, int, int],
    border: tuple[int, int, int, int] | None = None,
    pad_x: int = 8,
    pad_y: int = 4,
    canvas_size: tuple[int, int] | None = None,
    placed: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int]:
    """Draw a crisp compact pill badge clamped inside bounds and shifted away from existing pills."""
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    w_box = tw + 2 * pad_x
    h_box = th + 2 * pad_y

    if canvas_size is not None:
        cw, ch = canvas_size
        x = max(6, min(cw - w_box - 6, x))
        y = max(6, min(ch - h_box - 6, y))

    if placed is not None:
        def _overlaps(px0: int, py0: int) -> bool:
            px1, py1 = px0 + w_box, py0 + h_box
            for rx0, ry0, rx1, ry1 in placed:
                if px0 < rx1 + 4 and px1 + 4 > rx0 and py0 < ry1 + 4 and py1 + 4 > ry0:
                    return True
            return False

        if _overlaps(x, y):
            ch_lim = canvas_size[1] if canvas_size is not None else 2000
            for dy in (-(h_box + 6), (h_box + 6), -2 * (h_box + 6), 2 * (h_box + 6)):
                ny = max(6, min(ch_lim - h_box - 6, y + dy))
                if not _overlaps(x, ny):
                    y = ny
                    break

    draw.rectangle([(x, y), (x + w_box, y + h_box)], fill=fill_bg, outline=border)
    draw.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, fill=fill_fg, font=font)
    if placed is not None:
        placed.append((x, y, x + w_box, y + h_box))
    return w_box, h_box


def _draw_zone_grid(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    font,
    line_alpha: int = 48,
    show_coords: bool = True,
) -> None:
    """Draw subtle 4x4 forensic coordinate grid lines (columns A-D, rows 1-4)."""
    line_col = (237, 242, 255, line_alpha)
    for k in range(1, 4):
        xk = (k * w) // 4
        yk = (k * h) // 4
        draw.line([(xk, 0), (xk, h - 1)], fill=line_col, width=1)
        draw.line([(0, yk), (w - 1, yk)], fill=line_col, width=1)

    if show_coords:
        for c in range(4):
            cx = (c * w) // 4 + 6
            _draw_hud_pill(
                draw, cx, 6, _ZONE_COLS[c], font,
                fill_bg=(7, 19, 51, 165), fill_fg=(203, 213, 225, 220), pad_x=5, pad_y=2,
            )
        for r in range(1, 4):
            ry = (r * h) // 4 + 6
            _draw_hud_pill(
                draw, 6, ry, _ZONE_ROWS[r], font,
                fill_bg=(7, 19, 51, 165), fill_fg=(203, 213, 225, 220), pad_x=5, pad_y=2,
            )


def _build_heatmap_analysis(
    base: dict[str, Any],
    model_scores: list[dict[str, Any]],
    verdict_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine pixel grid metrics, multi-crop detector bias, and verdict state into explainable findings."""
    zone_blocks = base.get("zone_blocks") or []
    px = base.get("pixel_stats") or {}
    w = int(base.get("width") or 512)
    h = int(base.get("height") or 512)
    ctx = verdict_context or {}

    crop_grid, regional_bias = _compute_crop_zone_analysis(model_scores, w, h)
    crop_vals = [v for row in crop_grid for v in row]
    med_crop = float(sorted(crop_vals)[len(crop_vals) // 2]) if crop_vals else 0.5
    crop_spread = (max(crop_vals) - min(crop_vals)) if crop_vals else 0.0

    ai_prob = float(ctx.get("ai_prob", med_crop))
    edit_score = float(ctx.get("edit_score", 0.0))
    edit_cls = str(ctx.get("edit_classification", ""))
    verdict = str(ctx.get("verdict", ""))
    ela_ratio = float(px.get("ela_anomaly_ratio", 1.0))
    clones = int(px.get("clone_shift_matches", 0))
    hf_ratio = float(px.get("high_freq_energy_ratio", 0.0))
    outer_spike = float(px.get("fft_outer_spike", 0.0))

    is_clean_human = (
        ai_prob < 0.35
        and edit_score < 0.28
        and ela_ratio < 2.2
        and clones < 6
        and edit_cls in {"", "authentic_camera_photo", "non_ai_domain"}
    )
    is_partial_edit = edit_cls in {"hybrid_ai_retouch", "partial_ai_composite", "ai_enhancer_metadata", "hybrid_ai_provenance", "software_or_manual_edit"}
    is_full_ai = (not is_partial_edit) and (ai_prob >= 0.55 or "ai-generated" in verdict.lower() or "synthetic" in verdict.lower())

    enriched_blocks: list[dict[str, Any]] = []
    for z in zone_blocks:
        r, c = z["r"], z["c"]
        crop_ai = crop_grid[r][c]
        ela_comp = min(1.0, max(0.0, (z["ela_excess"] - 1.32) / 0.90))
        smooth_w = 0.88 if (is_partial_edit or is_full_ai or ai_prob >= 0.42) else 0.28
        smooth_comp = smooth_w * min(1.0, max(0.0, (z["smooth_deficit"] - 0.16) / 0.52))
        crop_comp = min(1.0, max(0.0, (crop_ai - med_crop - 0.05) / 0.22)) if crop_spread >= 0.08 else 0.0

        anomaly = min(1.0, 0.55 * ela_comp + 0.55 * smooth_comp + 0.45 * crop_comp)
        if is_clean_human and ela_comp < 0.55:
            anomaly = min(anomaly, 0.24)
        elif is_full_ai and anomaly < 0.42:
            anomaly = max(anomaly, 0.38 + 0.28 * z["smooth_deficit"])

        reasons: list[str] = []
        if ela_comp >= 0.35:
            reasons.append(f"ELA spike {z['ela_rel']:.1f}x")
        if smooth_comp >= 0.28:
            reasons.append(f"Smooth grain (-{z['smooth_deficit'] * 100:.0f}%)")
        if crop_comp >= 0.30:
            reasons.append(f"AI crop bias ({crop_ai * 100:.0f}%)")
        if not reasons and is_full_ai and z["textured"]:
            reasons.append("Uniform synthetic texture")

        enriched_blocks.append({
            "id": z["id"],
            "r": r,
            "c": c,
            "pos": z["pos"],
            "ela": z["ela"],
            "ela_rel": z["ela_rel"],
            "ela_excess": z["ela_excess"],
            "noise": z["noise"],
            "grad": z["grad"],
            "textured": z["textured"],
            "smooth_deficit_pct": int(round(z["smooth_deficit"] * 100)),
            "crop_ai": round(crop_ai, 3),
            "anomaly": round(anomaly, 3),
            "reason": "; ".join(reasons) if reasons else "Consistent optical baseline",
        })

    peak_ela_zone = max(enriched_blocks, key=lambda b: b["ela"], default=None)
    tex_enriched = [b for b in enriched_blocks if b["textured"]] or enriched_blocks
    smoothest_zone = min(tex_enriched, key=lambda b: b["noise"], default=None)
    highest_grain_zone = max(enriched_blocks, key=lambda b: b["noise"], default=None)

    suspect_zones: list[dict[str, Any]] = []
    if not is_clean_human:
        ranked = sorted(enriched_blocks, key=lambda b: b["anomaly"], reverse=True)
        for b in ranked:
            if len(suspect_zones) >= 3:
                break
            if b["anomaly"] >= 0.32 or (is_full_ai and b["textured"] and b["anomaly"] >= 0.28):
                suspect_zones.append({
                    "id": b["id"],
                    "r": b["r"],
                    "c": b["c"],
                    "pos": b["pos"],
                    "anomaly": b["anomaly"],
                    "reason": b["reason"],
                })
        # Ensure partial/hybrid AI edits surface the top contrasting zone even if subtle
        if (is_partial_edit or clones >= 6) and not suspect_zones and ranked:
            top_b = ranked[0]
            fallback_reason = (
                f"Low sensor grain (-{top_b['smooth_deficit_pct']}%)"
                if top_b["smooth_deficit_pct"] >= 15
                else f"Top local divergence ({top_b['crop_ai'] * 100:.0f}% crop AI)"
            )
            suspect_zones.append({
                "id": top_b["id"],
                "r": top_b["r"],
                "c": top_b["c"],
                "pos": top_b["pos"],
                "anomaly": max(0.36, top_b["anomaly"]),
                "reason": fallback_reason,
            })

    if outer_spike >= 0.30:
        fft_status = "PERIODIC SPIKE"
    elif hf_ratio < 0.020:
        fft_status = "SMOOTH HF DROP"
    else:
        fft_status = "NATURAL ROLLOFF"

    return {
        "mode": "clean_baseline" if is_clean_human else ("partial_edit" if is_partial_edit else ("full_ai" if is_full_ai else "ambiguous")),
        "is_clean_human": is_clean_human,
        "blocks": enriched_blocks,
        "crop_ai_grid": crop_grid,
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
            "noise": smoothest_zone["noise"],
            "deficit_pct": smoothest_zone["smooth_deficit_pct"],
        } if smoothest_zone else None,
        "highest_grain_zone": {
            "id": highest_grain_zone["id"],
            "r": highest_grain_zone["r"],
            "c": highest_grain_zone["c"],
            "pos": highest_grain_zone["pos"],
            "noise": highest_grain_zone["noise"],
        } if highest_grain_zone else None,
        "suspect_zones": suspect_zones,
        "regional_bias": regional_bias,
        "fft_summary": {
            "hf_pct": round(hf_ratio * 100.0, 2),
            "status": fft_status,
            "outer_spike": round(outer_spike, 3),
        },
    }


def _annotate_fft_spectrum(fft_img: Image.Image, hf_ratio: float, outer_spike: float = 0.0) -> Image.Image:
    """Upscale FFT map and overlay clear Low-Freq / High-Freq ring guides and HF energy readout."""
    side = 520
    canvas = fft_img.resize((side, side), Image.Resampling.BICUBIC).convert("RGBA")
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

    font_sm = _load_mono_font(13)
    font_xs = _load_mono_font(11)

    if outer_spike >= 0.30:
        status_label, status_col = "GRID SPIKE", (255, 107, 74, 250)
    elif hf_ratio < 0.020:
        status_label, status_col = "SMOOTH HF DROP", (251, 191, 36, 250)
    else:
        status_label, status_col = "NATURAL ROLLOFF", (74, 222, 128, 250)

    draw.rectangle([(10, 10), (side - 10, 38)], fill=(7, 19, 51, 225), outline=(255, 255, 255, 60))
    draw.text((18, 17), f"2D FFT  |  HF OUTER RING: {hf_ratio * 100:.2f}%", fill=(237, 242, 255, 250), font=font_sm)
    draw.text((side - 135, 18), status_label, fill=status_col, font=font_xs)

    draw.rectangle([(c - 64, c - hf_radius - 24), (c + 64, c - hf_radius - 4)], fill=(7, 19, 51, 220))
    draw.text((c - 54, c - hf_radius - 20), "0.35 HF CUTOFF", fill=(251, 191, 36, 250), font=font_xs)

    draw.rectangle([(10, side - 34), (side - 10, side - 10)], fill=(7, 19, 51, 225), outline=(255, 255, 255, 48))
    draw.text((18, side - 28), "CORE: STRUCTURE   |   OUTER RING: CAMERA GRAIN / AI GRID", fill=(226, 232, 240, 245), font=font_xs)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def _render_forensic_heatmaps(
    base: dict[str, Any],
    model_scores: list[dict[str, Any]],
    verdict_context: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Render annotated, verdict-aware AI Overlay, ELA, Sensor Noise, and 2D FFT maps."""
    if not base:
        return {}
    try:
        import numpy as np

        orig_w = int(base["width"])
        orig_h = int(base["height"])
        ela_mag = base["ela_mag"]
        noise_mag = base["noise_mag"]
        grad_map = base.get("grad_map")
        luma_map = base.get("luma_map")
        fft_norm = base["fft_norm"]
        px = base.get("pixel_stats") or {}
        hf_ratio = float(px.get("high_freq_energy_ratio", 0.0))
        outer_spike = float(px.get("fft_outer_spike", 0.0))
        ela_ratio_val = float(px.get("ela_anomaly_ratio", 1.0))

        analysis = _build_heatmap_analysis(base, model_scores, verdict_context)
        is_clean_human = bool(analysis["is_clean_human"])
        mode = str(analysis["mode"])
        suspect_zones = analysis.get("suspect_zones") or []

        # Upscale spatial outputs cleanly (max side 760px, exact aspect ratio) for crisp brackets & grid labels
        disp_scale = 760.0 / float(max(orig_w, orig_h))
        disp_w = max(240, int(round(orig_w * disp_scale)))
        disp_h = max(240, int(round(orig_h * disp_scale)))
        font_sm = _load_mono_font(13)
        font_xs = _load_mono_font(11)

        # 1) Spatial Save History (ELA) map — clean grid & brackets, zero opaque jargon banners
        p99_ela = float(np.percentile(ela_mag, 99.0))
        ela_norm = np.clip(ela_mag / max(6.0, p99_ela), 0.0, 1.0)
        ela_base = Image.fromarray((_apply_thermal_lut(ela_norm) * 255.0).astype(np.uint8), mode="RGB").resize(
            (disp_w, disp_h), Image.Resampling.BICUBIC
        ).convert("RGBA")
        ela_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
        ela_draw = ImageDraw.Draw(ela_hud)
        _draw_zone_grid(ela_draw, disp_w, disp_h, font_xs, line_alpha=44, show_coords=True)

        pk_ela = analysis.get("peak_ela_zone")
        if pk_ela and ela_ratio_val >= 1.7:
            x0, x1 = (pk_ela["c"] * disp_w) // 4, ((pk_ela["c"] + 1) * disp_w) // 4 - 1
            y0, y1 = (pk_ela["r"] * disp_h) // 4, ((pk_ela["r"] + 1) * disp_h) // 4 - 1
            col = (255, 107, 74, 240) if ela_ratio_val >= 2.0 else (251, 191, 36, 225)
            _draw_corner_brackets(ela_draw, x0 + 3, y0 + 3, x1 - 3, y1 - 3, col, arm=18, width=2)
        ela_img = Image.alpha_composite(ela_base, ela_hud).convert("RGB")

        # 2) Spatial Camera Grain map — clean grid & brackets around smoothest/richest zones
        p10_n = float(np.percentile(noise_mag, 10.0))
        p98_n = float(np.percentile(noise_mag, 98.5))
        noise_norm = np.clip((noise_mag - p10_n * 0.5) / max(4.5, p98_n - p10_n * 0.5), 0.0, 1.0)
        noise_base = Image.fromarray((_apply_noise_lut(noise_norm) * 255.0).astype(np.uint8), mode="RGB").resize(
            (disp_w, disp_h), Image.Resampling.BICUBIC
        ).convert("RGBA")
        noise_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
        noise_draw = ImageDraw.Draw(noise_hud)
        _draw_zone_grid(noise_draw, disp_w, disp_h, font_xs, line_alpha=44, show_coords=True)

        sm_z = analysis.get("smoothest_zone")
        hi_z = analysis.get("highest_grain_zone")
        if sm_z and (sm_z["deficit_pct"] >= 18 or mode != "clean_baseline"):
            x0, x1 = (sm_z["c"] * disp_w) // 4, ((sm_z["c"] + 1) * disp_w) // 4 - 1
            y0, y1 = (sm_z["r"] * disp_h) // 4, ((sm_z["r"] + 1) * disp_h) // 4 - 1
            s_col = (251, 191, 36, 235) if sm_z["deficit_pct"] >= 20 else (148, 163, 184, 215)
            _draw_corner_brackets(noise_draw, x0 + 3, y0 + 3, x1 - 3, y1 - 3, s_col, arm=18, width=2)
        if hi_z and (not sm_z or hi_z["id"] != sm_z["id"]):
            x0, x1 = (hi_z["c"] * disp_w) // 4, ((hi_z["c"] + 1) * disp_w) // 4 - 1
            y0, y1 = (hi_z["r"] * disp_h) // 4, ((hi_z["r"] + 1) * disp_h) // 4 - 1
            _draw_corner_brackets(noise_draw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, (94, 234, 212, 210), arm=14, width=2)
        noise_img = Image.alpha_composite(noise_base, noise_hud).convert("RGB")

        # 3) Forensic AI Overlay & Tiny-Detail Sharpness fields (edge-compensated; works cleanly on the photo)
        smooth_ela = (
            np.asarray(
                Image.fromarray((ela_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)),
                dtype=np.float32,
            )
            / 255.0
        )
        if grad_map is not None:
            grad_norm = np.clip(grad_map / max(10.0, float(np.percentile(grad_map, 95.0))), 0.0, 1.0)
            grad_smooth = (
                np.asarray(
                    Image.fromarray((grad_norm * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=5)),
                    dtype=np.float32,
                )
                / 255.0
            )
        else:
            grad_smooth = np.zeros_like(smooth_ela, dtype=np.float32)

        if luma_map is not None:
            luma_norm = np.clip(luma_map / 255.0, 0.0, 1.0)
        else:
            luma_norm = np.full_like(smooth_ela, 0.5, dtype=np.float32)

        # Edge-compensated ELA excess ignores ordinary leaf/hair outlines
        ela_edge_rel = smooth_ela / (0.16 + 0.55 * grad_smooth)
        ela_med = float(np.median(ela_edge_rel))
        ela_mad = float(np.median(np.abs(ela_edge_rel - ela_med))) + 0.08
        ela_excess_px = np.clip((ela_edge_rel - (ela_med + 2.4 * ela_mad)) / max(0.35, ela_med * 1.4), 0.0, 1.0)

        # Continuous smooth texture mask avoids hard jagged holes inside shadows or dark hair
        noise_u8 = (noise_norm * 255.0).astype(np.uint8)
        smooth_noise = (
            np.asarray(
                Image.fromarray(noise_u8).filter(ImageFilter.GaussianBlur(radius=7)),
                dtype=np.float32,
            )
            / 255.0
        )
        tex_mask = (grad_smooth >= 0.08) & (luma_norm >= 0.07) & (luma_norm <= 0.93)
        tex_weight = (
            np.clip(grad_smooth / 0.14, 0.0, 1.0)
            * np.clip(luma_norm / 0.12, 0.0, 1.0)
            * np.clip((1.0 - luma_norm) / 0.12, 0.0, 1.0)
        )
        ref_n = float(np.percentile(smooth_noise[tex_mask], 75)) if int(tex_mask.sum()) >= 64 else float(np.percentile(smooth_noise, 75))
        smooth_deficit_px = tex_weight * np.clip((ref_n - smooth_noise) / max(0.14, ref_n * 0.85), 0.0, 1.0)

        # Smooth 4x4 crop prior field upsampled over image dimensions
        crop_arr = np.asarray(analysis["crop_ai_grid"], dtype=np.float32)
        crop_field = (
            np.asarray(
                Image.fromarray(np.clip(crop_arr * 255.0, 0.0, 255.0).astype(np.uint8)).resize(
                    (ela_norm.shape[1], ela_norm.shape[0]), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )
        crop_dev = np.clip((crop_field - float(np.median(crop_field)) - 0.04) / 0.24, 0.0, 1.0)

        if is_clean_human:
            # Clean camera baseline: only light up if there is an unmistakable severe statistical outlier
            raw_heat = np.clip((ela_excess_px - 0.65) / 0.35, 0.0, 1.0) * 0.50
        elif mode == "partial_edit":
            raw_mix = np.clip(0.50 * ela_excess_px + 0.62 * smooth_deficit_px + 0.52 * crop_dev, 0.0, 1.0)
            raw_heat = np.clip((raw_mix - 0.30) / 0.70, 0.0, 1.0)
        elif mode == "full_ai":
            raw_mix = np.clip(0.65 * smooth_deficit_px + 0.42 * ela_excess_px + 0.38 * crop_dev, 0.0, 1.0)
            raw_heat = np.clip((raw_mix - 0.22) / 0.78, 0.0, 1.0) * 0.92
        else:
            raw_mix = np.clip(0.52 * ela_excess_px + 0.45 * smooth_deficit_px + 0.35 * crop_dev, 0.0, 1.0)
            raw_heat = np.clip((raw_mix - 0.38) / 0.62, 0.0, 1.0) * 0.70

        # Spatial Gaussian feathering eliminates sharp cutouts and yields smooth iso-contours
        heat_hot = (
            np.asarray(
                Image.fromarray(np.clip(raw_heat * 255.0, 0.0, 255.0).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(radius=11)
                ),
                dtype=np.float32,
            )
            / 255.0
        )

        heat_rgb = _apply_hotspot_lut(heat_hot)
        alpha = np.where(heat_hot <= 0.06, 0.0, np.clip(0.10 + 0.64 * (heat_hot ** 0.9), 0.0, 0.72))[..., None]
        overlay_rgba = np.clip(np.concatenate([heat_rgb, alpha], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)
        overlay_img = Image.fromarray(overlay_rgba, mode="RGBA").resize((disp_w, disp_h), Image.Resampling.BILINEAR)

        hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
        hud_draw = ImageDraw.Draw(hud)

        if is_clean_human and not suspect_zones:
            _draw_corner_brackets(hud_draw, 10, 10, disp_w - 11, disp_h - 11, (74, 222, 128, 175), arm=22, width=2)
        else:
            _draw_zone_grid(hud_draw, disp_w, disp_h, font_xs, line_alpha=28, show_coords=True)
            for idx, sz in enumerate(suspect_zones[:2]):
                x0, x1 = (sz["c"] * disp_w) // 4, ((sz["c"] + 1) * disp_w) // 4 - 1
                y0, y1 = (sz["r"] * disp_h) // 4, ((sz["r"] + 1) * disp_h) // 4 - 1
                col = (255, 84, 54, 235) if idx == 0 else (251, 191, 36, 220)
                _draw_corner_brackets(hud_draw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, col, arm=18, width=2)

        overlay_img = Image.alpha_composite(overlay_img, hud)

        # 4) Spatial Tiny-Details & Sharpness overlay directly aligned to the photo
        # Crisp natural lens micro-detail glows cool aqua; smoothed/airbrushed or AI grid areas glow amber/coral.
        detail_energy = np.clip(0.58 * smooth_noise + 0.42 * grad_smooth, 0.0, 1.0)
        soft_loss = np.clip((smooth_deficit_px - 0.16) / 0.84, 0.0, 1.0)
        crisp_keep = np.clip((detail_energy - 0.30) / 0.70, 0.0, 1.0) * (1.0 - soft_loss)
        if outer_spike >= 0.30:
            soft_loss = np.maximum(soft_loss, np.clip(crop_dev * 0.85, 0.0, 0.85))

        detail_rgb = np.zeros((ela_norm.shape[0], ela_norm.shape[1], 3), dtype=np.float32)
        detail_rgb[..., 0] = np.clip(45.0 * crisp_keep + 255.0 * soft_loss, 0.0, 255.0)
        detail_rgb[..., 1] = np.clip(212.0 * crisp_keep + 158.0 * soft_loss, 0.0, 255.0)
        detail_rgb[..., 2] = np.clip(191.0 * crisp_keep + 68.0 * soft_loss, 0.0, 255.0)
        detail_alpha = np.clip(
            np.maximum(crisp_keep * 0.56, soft_loss * 0.72),
            0.0,
            0.74,
        )[..., None] * 255.0
        detail_rgba = np.clip(np.concatenate([detail_rgb, detail_alpha], axis=-1), 0.0, 255.0).astype(np.uint8)
        detail_img = Image.fromarray(detail_rgba, mode="RGBA").resize((disp_w, disp_h), Image.Resampling.BILINEAR)
        detail_hud = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
        detail_draw = ImageDraw.Draw(detail_hud)
        _draw_zone_grid(detail_draw, disp_w, disp_h, font_xs, line_alpha=28, show_coords=True)
        if sm_z and sm_z["deficit_pct"] >= 18 and mode != "clean_baseline":
            x0, x1 = (sm_z["c"] * disp_w) // 4, ((sm_z["c"] + 1) * disp_w) // 4 - 1
            y0, y1 = (sm_z["r"] * disp_h) // 4, ((sm_z["r"] + 1) * disp_h) // 4 - 1
            _draw_corner_brackets(detail_draw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, (251, 191, 36, 235), arm=18, width=2)
        if hi_z:
            x0, x1 = (hi_z["c"] * disp_w) // 4, ((hi_z["c"] + 1) * disp_w) // 4 - 1
            y0, y1 = (hi_z["r"] * disp_h) // 4, ((hi_z["r"] + 1) * disp_h) // 4 - 1
            _draw_corner_brackets(detail_draw, x0 + 4, y0 + 4, x1 - 4, y1 - 4, (45, 212, 191, 225), arm=14, width=2)
        fft_img = Image.alpha_composite(detail_img, detail_hud)

        return {
            "overlay": _encode_png_data_url(overlay_img, compress_level=3),
            "ela": _encode_jpeg_data_url(ela_img),
            "noise": _encode_jpeg_data_url(noise_img),
            "fft": _encode_png_data_url(fft_img, compress_level=3),
        }
    except Exception as exc:
        logger.warning("Forensic heatmap rendering failed (%s: %s)", type(exc).__name__, exc)
        return {}


# --------------------------------------------------------------------------------------
# Lazy heatmaps (optional): keep the arrays briefly so the UI can request them later
# --------------------------------------------------------------------------------------
def _store_heatmap_state(
    token: str,
    base: dict[str, Any],
    model_scores: list[dict[str, Any]],
    verdict_context: dict[str, Any] | None = None,
) -> None:
    if not base:
        return
    with _HEATMAP_LOCK:
        _HEATMAP_STATE[token] = {
            "base": base,
            "scores": copy.deepcopy(model_scores),
            "context": copy.deepcopy(verdict_context) if verdict_context else None,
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
        base, scores, ctx = state["base"], state["scores"], state.get("context")

    if isinstance(base, dict) and base.get("enhanced") and ENHANCED_FORENSIC_VIZ:
        rendered = _fv.render_unbiased_heatmaps(base, scores, ela_gain=ELA_DISPLAY_GAIN)
    else:
        rendered = _render_forensic_heatmaps(base, scores, ctx)

    with _HEATMAP_LOCK:
        state = _HEATMAP_STATE.get(token)
        if state is not None:
            state["rendered"] = rendered
    return dict(rendered)


def _rebuild_heatmaps(
    token: str,
    image_bytes: bytes,
    model_scores: list[dict[str, Any]],
    verdict_context: dict[str, Any] | None = None,
) -> dict[str, str]:
    """
    Fallback for a cache hit whose heatmap state was evicted: recompute the forensic arrays
    from the original bytes (no neural models involved) and render again. The output is
    identical to the first run because the decode and the forensics are deterministic.
    """
    try:
        decoded = _decode_rgb_image(image_bytes)
        if ENHANCED_FORENSIC_VIZ:
            base = _fv.compute_viz_evidence(image_bytes, decoded, model_scores=model_scores)
            ctx_to_store = None
        else:
            base = _compute_forensics_base(decoded)
            ctx_to_store = verdict_context
    except Exception as exc:
        logger.warning("Heatmap rebuild failed (%s)", exc)
        return {}
    if not base:
        return {}
    _store_heatmap_state(token, base, model_scores, ctx_to_store)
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
            majority_cluster = s_probs[:-1] if gap_low <= gap_high else s_probs[1:]
            has_ai_vote = any(p >= 0.55 for p in majority_cluster)
            has_real_vote = any(p <= 0.45 for p in majority_cluster)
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


def _compute_uncertainty_split(
    weighted_votes: list[tuple[float, float]],
    *,
    min_dim: int,
    compression_info: dict[str, Any],
    max_flip_delta: float = 0.0,
    max_view_spread: float = 0.0,
    pixel_stats: dict[str, float] | None = None,
    single_model_only: bool = False,
) -> dict[str, Any]:
    """Separate Epistemic (model disagreement via weighted JSD) from Aleatoric (data/pixel degradation) uncertainty."""
    eps = 1e-6

    def _bin_entropy(p: float) -> float:
        pc = min(1.0 - eps, max(eps, float(p)))
        return -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))

    # --- 1. Epistemic Uncertainty (Weighted Jensen-Shannon Divergence) ---
    total_w = sum(max(0.0, float(w)) for _, w in weighted_votes)
    if single_model_only or len(weighted_votes) <= 1 or total_w <= 0.0:
        # M=1 gives H(p) - H(p) = 0 mathematically; mark coverage as incomplete instead.
        u_epistemic = None
        epistemic_note = "single_model_incomplete_coverage"
    else:
        norm_votes = [(float(p), max(0.0, float(w)) / total_w) for p, w in weighted_votes]
        p_mean = sum(w * p for p, w in norm_votes)
        h_mean = _bin_entropy(p_mean)
        h_expected = sum(w * _bin_entropy(p) for p, w in norm_votes)
        u_epistemic = round(min(1.0, max(0.0, (h_mean - h_expected) / math.log(2.0))), 4)
        epistemic_note = (
            "high_disagreement" if u_epistemic >= 0.25
            else ("moderate_disagreement" if u_epistemic >= 0.10 else "consensus")
        )

    # --- 2. Aleatoric Uncertainty (Irrecoverable Pixel / Data Loss) ---
    aleatoric = 0.0
    if min_dim < 128:
        aleatoric += 0.45
    elif min_dim < 224:
        aleatoric += 0.20

    tier = compression_info.get("compression_tier")
    if tier == "very_heavy":
        aleatoric += 0.35
    elif tier == "heavy":
        aleatoric += 0.18

    if pixel_stats:
        lap_p95 = float(pixel_stats.get("laplacian_p95", 10.0))
        lap_mean = float(pixel_stats.get("laplacian_mean", 2.0))
        if 0.0 < lap_p95 < 2.8 and lap_mean < 0.85:
            aleatoric += 0.25

    if max_flip_delta >= 0.18:
        aleatoric += min(0.25, (max_flip_delta - 0.15) * 0.8)
    elif max_view_spread >= 0.35:
        aleatoric += min(0.20, (max_view_spread - 0.30) * 0.6)

    u_aleatoric = round(min(1.0, max(0.0, aleatoric)), 4)
    return {
        "epistemic_jsd": u_epistemic,
        "epistemic_status": epistemic_note,
        "aleatoric_score": u_aleatoric,
    }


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
    ood_unseen_domain: bool = False,
    clip_max_cosine: float | None = None,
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

        lap_p95 = float((pixel_stats or {}).get("laplacian_p95", 10.0))
        lap_mean = float((pixel_stats or {}).get("laplacian_mean", 2.0))
        if 0.0 < lap_p95 < 2.8 and lap_mean < 0.85:
            factor *= 0.84
            notes.append("Low optical sharpness or atmospheric blur detected; fine pixel confidence tempered.")

    if ood_unseen_domain:
        factor *= 0.65
        cos_hint = f" (CLIP similarity {clip_max_cosine:.2f})" if clip_max_cosine is not None else ""
        notes.append(
            f"Out-of-distribution visual domain detected{cos_hint}; confidence capped and signal marked low."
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
    verified_ai_tags = provenance.get("verified_ai_tags") or []
    ai_edit_tags = provenance.get("ai_edit_tags") or []
    verified_ai_edit_tags = provenance.get("verified_ai_edit_tags") or []
    editor_software = provenance.get("editor_software") or []
    camera_fields = provenance.get("camera_fields") or []
    verified_camera_fields = provenance.get("verified_camera_fields") or []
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
        raw_ai_prob >= 0.94
        or (smaug_prob is not None and smaug_prob >= 0.94)
        or (ai_prob >= 0.86 and not retained_camera_texture)
    )
    camera_exif_credible = bool(verified_camera_fields) or (
        bool(camera_fields) and (retained_camera_texture or not strong_synthetic_dominance)
    )

    score = 0.03
    evidence: list[str] = []

    if editor_software:
        if camera_exif_credible or modified_after_capture:
            score += 0.58
            suffix = " + post-capture modification history" if modified_after_capture else ""
            evidence.append(f"Camera capture + editing software metadata ({', '.join(editor_software)}){suffix}")
        else:
            score += 0.46
            evidence.append(f"Editing software trace ({', '.join(editor_software)})")
    elif modified_after_capture:
        score += 0.30
        evidence.append("EXIF/XMP post-capture modification history or timestamp change")

    has_composite_provenance = (
        bool(verified_ai_edit_tags)
        or any("Composite AI" in t for t in verified_ai_tags)
        or (any("Composite AI" in t for t in ai_tags) and ai_prob >= 0.35)
    )
    if ai_edit_tags or has_composite_provenance:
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

        has_explicit_full_ai = (
            any(t.startswith(_EXPLICIT_AI_TAG_PREFIXES) and "Composite AI" not in t for t in ai_tags)
            and not camera_fields
        )
        if domain == "photo" and ai_prob >= 0.58 and (retained_camera_texture or camera_exif_credible) and not verified_ai_tags and not has_explicit_full_ai:
            score += 0.42
            evidence.append("Generative smoothing/inpainting signature over photographic micro-texture")
    elif camera_exif_credible and not verified_ai_tags:
        score += 0.45
        evidence.append("Verified/texture-consistent camera EXIF paired with strong synthetic/filter signal")
    elif camera_fields and not verified_ai_tags:
        score += 0.08
        evidence.append("Unverified camera EXIF conflicts with strongly synthetic pixels (possible EXIF spoofing)")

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
    ood_unseen_domain: bool = False,
) -> tuple[str, str, str, str | None, str | None]:
    """
    Distinguish authentic human photos, non-AI heavy software/manual edits, hybrid AI-retouched
    real photos (object erasure/partial inpaint), and fully AI-generated images.
    Returns (verdict, signal_level, edit_classification, edit_note, edit_candidate).
    """
    ai_tags = provenance.get("ai_tags") or []
    verified_ai_tags = provenance.get("verified_ai_tags") or []
    c2pa_verified = bool(provenance.get("c2pa_verified"))
    ai_edit_tags = provenance.get("ai_edit_tags") or []
    editor_software = provenance.get("editor_software") or []
    camera_fields = provenance.get("camera_fields") or []
    verified_camera_fields = provenance.get("verified_camera_fields") or []

    mean_noise = float(pixel_stats.get("mean_noise", 10.0)) if pixel_stats else 10.0
    noise_spread = float(pixel_stats.get("noise_spread", 0.0)) if pixel_stats else 0.0
    hf_ratio = float(pixel_stats.get("high_freq_energy_ratio", 1.0)) if pixel_stats else 1.0
    ela_ratio = float(pixel_stats.get("ela_anomaly_ratio", 0.0)) if pixel_stats else 0.0
    clone_matches = int(pixel_stats.get("clone_shift_matches", 0)) if pixel_stats else 0

    retained_camera_texture = bool(pixel_stats) and (mean_noise >= 3.2 and hf_ratio >= 0.022)
    strong_synthetic_dominance = (
        raw_ai_prob >= 0.94
        or (smaug_prob is not None and smaug_prob >= 0.94)
        or (ai_prob >= 0.86 and not retained_camera_texture)
    )
    has_verified_ai = c2pa_verified and bool(verified_ai_tags)
    has_composite_tag = any("Composite AI" in tag for tag in verified_ai_tags)
    camera_exif_credible = bool(verified_camera_fields) or (
        bool(camera_fields) and (retained_camera_texture or not strong_synthetic_dominance)
    )

    edit_note: str | None = None
    edit_candidate: str | None = None

    if has_verified_ai:
        if has_composite_tag or (regional_composite_note and not strong_synthetic_dominance):
            verdict = "Likely AI-Edited (Retouched Real)"
            edit_classification = "hybrid_ai_provenance"
            edit_note = "Cryptographically verified C2PA composite AI credentials with preserved scene signals."
            edit_candidate = verified_ai_tags[0]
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
        and not (
            any(tag.startswith(_EXPLICIT_AI_TAG_PREFIXES) and "Composite AI" not in tag for tag in ai_tags)
            and not camera_exif_credible
        )
        and (
            camera_exif_credible
            or (
                not strong_synthetic_dominance
                and (editor_software or (retained_camera_texture and ai_prob < 0.86))
            )
        )
    ):
        verdict = "Likely AI-Edited (Retouched Real)"
        edit_classification = "hybrid_ai_retouch"
        if camera_exif_credible and strong_synthetic_dominance:
            edit_note = (
                "Verified or texture-consistent camera EXIF alongside synthetic pixel signals — likely heavy AI retouching on a real photo."
            )
        else:
            edit_note = (
                "Generative retouching or partial AI editing detected while camera-grade micro-texture remains intact."
            )
        edit_candidate = (
            f"Retouched Real ({', '.join(editor_software)})"
            if editor_software
            else ("Camera Photo + AI/Heavy Retouch" if camera_exif_credible else "Hybrid Real + AI Retouch")
        )
    elif ai_prob >= ai_threshold:
        verdict = "Likely AI-generated"
        edit_classification = "full_ai_synthesis"
        if camera_fields and not camera_exif_credible:
            edit_note = "Strongly synthetic pixel signals override unverified camera EXIF metadata (possible EXIF spoofing)."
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
        if ai_tags and not has_verified_ai:
            edit_note = "Authentic pixel signals contradict unverified AI metadata tags (possible metadata spoofing)."
    else:
        verdict = "Uncertain"
        edit_classification = "ambiguous"

    if has_verified_ai:
        signal_level = "high"
    elif ood_unseen_domain:
        signal_level = "low"
    elif verdict == "Uncertain":
        signal_level = "low" if (abs(ai_prob - 0.5) < 0.08 or true_conflict or low_reliability) else "medium"
    elif min_dim < 128 or true_conflict or low_reliability or (ai_tags and ai_prob <= human_threshold):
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

    gemini_wm = _detect_gemini_corner_watermark(rgb_img)
    gemini_watermark_detected = bool(gemini_wm.get("detected"))
    if gemini_watermark_detected and "Visible Gemini corner watermark (\u2726)" not in provenance["ai_tags"]:
        provenance["ai_tags"].append("Visible Gemini corner watermark (\u2726)")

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
    clip_max_cosine = domain_scores.pop("_clip_max_cosine", None)
    ood_unseen_domain = (
        ENABLE_DOMAIN_ROUTING
        and clip_max_cosine is not None
        and clip_max_cosine < CLIP_OOD_COSINE_THRESHOLD
    )
    logger.info("CLIP domain routing took %d ms (domain=%s, ood=%s)", int((time.perf_counter() - t1) * 1000), domain, ood_unseen_domain)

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
            or pixel_stats.get("native_flat_noise", 10.0) < 0.58
        )
    )
    retained_grain_early = (
        domain == "photo"
        and bool(pixel_stats)
        and pixel_stats.get("mean_noise", 0.0) >= 3.2
        and pixel_stats.get("high_freq_energy_ratio", 0.0) >= 0.022
    )
    low_sharpness_blur = (
        domain == "photo"
        and bool(pixel_stats)
        and 0.0 < pixel_stats.get("laplacian_p95", 10.0) < 2.8
        and pixel_stats.get("laplacian_mean", 2.0) < 0.85
    )
    synthetic_noise_evasion = (
        domain == "photo"
        and bool(pixel_stats)
        and pixel_stats.get("high_freq_energy_ratio", 0.0) >= 0.35
    )
    has_verified_ai_provenance = bool(provenance.get("c2pa_verified") and provenance.get("verified_ai_tags"))
    ensemble = _select_ensemble_for_domain(domain)
    views, view_weights, view_names = _build_tta_views(model_img)
    active_names = ", ".join(d["model_id"].split("/")[-1] for d, _ in ensemble)
    _emit(3, "Running Neural Ensemble", f"Domain: {domain.replace('_', ' ').title()} — scoring {active_names}...")

    model_scores: list[dict[str, Any]] = []
    ai_probs_by_model: list[float] = []
    local_votes: list[tuple[float, float]] = []
    regional_composite_note: str | None = None
    smaug_prob_hint: float | None = None
    max_view_spread = 0.0
    max_flip_delta = 0.0
    grey_zone_flip_view: Image.Image | None = None

    def _score_and_record(det: dict[str, Any], weight: float) -> float:
        nonlocal regional_composite_note, smaug_prob_hint, max_view_spread, max_flip_delta, grey_zone_flip_view
        is_onnx_splice = False
        if det["kind"] == "smaug":
            smaug_in = rgb_img if PHASE5C_DETECTION else model_img
            model_ai_prob, per_view_probs = _score_smaug_detector(det, smaug_in)
            smaug_prob_hint = model_ai_prob
            used_views = ["smaug_multicrop"]
        elif det["kind"] == "onnx_dual":
            model_ai_prob, per_view_probs = _score_onnx_dual_detector(
                det,
                model_img,
                smaug_prob_hint,
                force_regional_crops=ela_anomaly_spike,
                native_rgb=rgb_img,
            )
            has_native_pass = (not PHASE5C_DETECTION) and max(width, height) > 1024 and min(width, height) >= 512
            base_names = ["onnx_whole" if PHASE5C_DETECTION else "onnx_global", "onnx_region_a", "onnx_region_b"]
            if has_native_pass and len(per_view_probs) >= 2:
                reg_count = max(0, len(per_view_probs) - 2)
                used_views = ["onnx_global"] + ["onnx_region_a", "onnx_region_b"][:reg_count] + ["onnx_native_1x1"]
            else:
                used_views = base_names[: len(per_view_probs)]
            view_map = dict(zip(used_views, per_view_probs))
            if "onnx_region_a" in view_map and "onnx_region_b" in view_map:
                reg_pair = (view_map["onnx_region_a"], view_map["onnx_region_b"])
                if max(reg_pair) >= 0.72 and (max(reg_pair) - min(reg_pair)) >= 0.45:
                    is_onnx_splice = True
                    regional_composite_note = (
                        f"Partial/composite AI edit suspected (regional AI peak {max(reg_pair):.0%} "
                        f"vs {min(reg_pair):.0%})."
                    )
        else:
            if PHASE5C_DETECTION and not FULL_TTA:
                model_ai_prob, per_view_probs = _score_hf_detector(det, [model_img], [1.0])
                used_views = ["whole_image"]
                if 0.25 <= model_ai_prob <= 0.75:
                    if grey_zone_flip_view is None:
                        grey_zone_flip_view = ImageOps.mirror(model_img)
                    flip_prob, _ = _score_hf_detector(det, [grey_zone_flip_view], [1.0])
                    base_prob = per_view_probs[0]
                    per_view_probs = [base_prob, flip_prob]
                    used_views = ["whole_image", "whole_image_hflip"]
                    model_ai_prob = 0.65 * base_prob + 0.35 * flip_prob
            else:
                model_ai_prob, per_view_probs = _score_hf_detector(det, views, view_weights)
                used_views = list(view_names)
                # Lightweight horizontal-flip stability check on single-crop grey-zone HF predictions
                if not FULL_TTA and len(per_view_probs) == 1 and 0.25 <= model_ai_prob <= 0.75:
                    if grey_zone_flip_view is None:
                        grey_zone_flip_view = ImageOps.mirror(views[0])
                    flip_prob, _ = _score_hf_detector(det, [grey_zone_flip_view], [1.0])
                    base_prob = per_view_probs[0]
                    per_view_probs = [base_prob, flip_prob]
                    used_views = ["center_square", "center_square_hflip"]
                    model_ai_prob = 0.65 * base_prob + 0.35 * flip_prob

        view_spread = (max(per_view_probs) - min(per_view_probs)) if len(per_view_probs) > 1 else 0.0
        if not is_onnx_splice and not (PHASE5C_DETECTION and det["kind"] == "onnx_dual"):
            max_view_spread = max(max_view_spread, view_spread)
        if len(per_view_probs) >= 2 and used_views[:2] in (
            ["center_square", "center_square_hflip"],
            ["whole_image", "whole_image_hflip"],
        ):
            max_flip_delta = max(max_flip_delta, abs(per_view_probs[0] - per_view_probs[1]))

        ai_probs_by_model.append(model_ai_prob)
        local_votes.append((model_ai_prob, float(weight)))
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
    local_ai_prob = _fuse_log_odds(local_votes)
    logger.info(
        "Primary ensemble took %d ms (domain=%s, local_ai_logodds=%.3f)",
        int((time.perf_counter() - t2) * 1000),
        domain,
        local_ai_prob,
    )

    # Confidence-gated escalation: skip heavy ONNX only when cryptographically verified C2PA confirms AI
    if (
        FAST_CASCADE
        and DETECTOR_PROFILE == "max"
        and not has_verified_ai_provenance
        and domain in {"photo", "illustration", "graphic_text", "document"}
    ):
        has_onnx = any(m["model"] == ONNX_DUAL_MODEL_ID for m in model_scores)
        spread = (max(ai_probs_by_model) - min(ai_probs_by_model)) if len(ai_probs_by_model) > 1 else 0.0
        if PHASE5C_DETECTION:
            swinv2_prob = next((m["ai_probability"] for m in model_scores if m["model"] == SWINV2_MODEL_ID), None)
            consensus_sure_real = (smaug_prob_hint is not None and smaug_prob_hint <= 0.004) and (
                swinv2_prob is None or swinv2_prob <= 0.15
            )
            consensus_sure_ai = (smaug_prob_hint is not None and smaug_prob_hint >= 0.96) and (
                swinv2_prob is None or swinv2_prob >= 0.60
            )
            need_escalation = (
                ela_anomaly_spike
                or smooth_ai_texture
                or low_sharpness_blur
                or synthetic_noise_evasion
                or spread > 0.30
                or not (consensus_sure_real or consensus_sure_ai)
                or (domain == "illustration")
            )
            esc_w = 0.23 if domain == "illustration" else 0.30
        else:
            need_escalation = (
                domain != "document"
                and (
                    ela_anomaly_spike
                    or smooth_ai_texture
                    or low_sharpness_blur
                    or synthetic_noise_evasion
                    or spread > 0.35
                    or (0.08 <= local_ai_prob <= 0.92)
                    or (retained_grain_early and 0.92 < local_ai_prob < 0.975)
                    or (domain == "illustration" and len(model_scores) < 2)
                )
            )
            esc_w = 0.25 if domain == "illustration" else (0.30 if domain == "graphic_text" else 0.45)

        if need_escalation and not has_onnx:
            t_onnx = time.perf_counter()
            _emit(3, "Deep Cascade Verification", "Borderline or subtle edit check — escalating to SigLIP2 + DINOv2-Large...")
            onnx_dual = _load_optional_onnx_dual()
            if onnx_dual is not None:
                keep_scale = 1.0 - esc_w
                for m in model_scores:
                    m["weight"] = float(m["weight"]) * keep_scale
                local_votes = [(p, w * keep_scale) for p, w in local_votes]
                _score_and_record(onnx_dual, esc_w)
                local_ai_prob = _fuse_log_odds(local_votes)
                logger.info("ONNX escalation took %d ms", int((time.perf_counter() - t_onnx) * 1000))

    for m in model_scores:
        m["weight"] = round(float(m["weight"]), 2)

    sightengine_prob = sightengine_future.result()
    all_votes: list[tuple[float, float]] | None = None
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
        all_votes = [(sightengine_prob, 0.65)] + [(p, w * 0.35) for p, w in local_votes]
        raw_synthetic_prob = _fuse_log_odds(all_votes)
    else:
        raw_synthetic_prob = local_ai_prob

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
        ood_unseen_domain=ood_unseen_domain,
        clip_max_cosine=clip_max_cosine,
    )
    # Multi-backbone corroboration: single-model fast mode caps extreme certainty around ~92-94%
    # unless a second model architecture, Sightengine, or cryptographically verified AI provenance agrees.
    single_model_only = (len(ai_probs_by_model) == 1) and not has_verified_ai_provenance
    active_votes = all_votes if all_votes is not None else local_votes
    uncertainty = _compute_uncertainty_split(
        active_votes,
        min_dim=min_dim,
        compression_info=compression_info,
        max_flip_delta=max_flip_delta,
        max_view_spread=max_view_spread,
        pixel_stats=pixel_stats,
        single_model_only=single_model_only,
    )
    corroboration_factor = 0.90 if single_model_only else 1.0
    effective_reliability = reliability_factor * corroboration_factor
    synthetic_prob = 0.5 + (calibrated_prob - 0.5) * effective_reliability
    if ood_unseen_domain and not has_verified_ai_provenance:
        synthetic_prob = 0.5 + min(0.22, max(-0.22, synthetic_prob - 0.5))

    has_explicit_ai_tag = any(t.startswith(_EXPLICIT_AI_TAG_PREFIXES) for t in provenance["ai_tags"])
    has_composite_ai_tag = any("Composite AI" in t for t in provenance["ai_tags"])
    has_camera_hw_exif = bool(provenance["camera_fields"])
    strong_unsigned_ai_provenance = (
        not has_verified_ai_provenance
        and has_explicit_ai_tag
        and (not has_camera_hw_exif or provenance["c2pa_present"] or gemini_watermark_detected)
    )

    limits: list[str] = []
    if has_verified_ai_provenance:
        synthetic_prob = max(synthetic_prob, 0.96)
        limits.append("Cryptographically verified C2PA AI provenance combined with visual model analysis.")
    elif strong_unsigned_ai_provenance:
        if has_composite_ai_tag:
            synthetic_prob = max(synthetic_prob, 0.68)
            limits.append("IPTC Composite AI provenance indicates generative edits combined with a photo.")
        else:
            boost_floor = (
                0.92
                if (gemini_watermark_detected and len(provenance["ai_tags"]) >= 2)
                else (0.90 if (provenance["c2pa_present"] or gemini_watermark_detected) else 0.88)
            )
            synthetic_prob = max(synthetic_prob, boost_floor)
            if gemini_watermark_detected and len(provenance["ai_tags"]) >= 2:
                limits.append(
                    "Confirmed by IPTC/XMP AI provenance and visible Gemini corner watermark — modern generative photos can closely mimic optical blur and camera grain."
                )
            elif gemini_watermark_detected:
                limits.append(
                    "Visible Gemini corner watermark detected — modern generative photos can closely mimic natural camera textures."
                )
            else:
                limits.append(
                    "Confirmed by embedded AI provenance metadata (without camera EXIF) — modern AI photos can mimic natural lens grain closely."
                )
    elif provenance["ai_tags"]:
        if calibrated_prob >= 0.35:
            # Unsigned EXIF/XMP/IPTC tags act only as soft corroboration when camera EXIF is also present.
            synthetic_prob = min(0.95, synthetic_prob + 0.08 * (1.0 - synthetic_prob))
            limits.append("Unsigned AI metadata noted as soft corroborating evidence (no verified C2PA signature).")
        else:
            limits.append("Unverified AI metadata tag contradicted camera hardware EXIF and authentic pixels (possible metadata spoofing).")
    if regional_composite_note:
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
        ood_unseen_domain=ood_unseen_domain,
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

    if verdict in {"Real Photo (Heavily Edited)", "Likely AI-Edited (Retouched Real)", "Uncertain"}:
        confidence_score = max(real_prob, synthetic_prob)
    elif "ai-generated" in verdict.lower() or "synthetic" in verdict.lower():
        confidence_score = synthetic_prob
    else:
        confidence_score = real_prob

    _emit(4, "Calibrating & Building Heatmaps", "Applying domain calibration and preparing forensic overlays...")
    verdict_context = {
        "ai_prob": round(synthetic_prob, 4),
        "edit_score": edit_score,
        "edit_classification": edit_classification,
        "verdict": verdict,
    }
    if ENHANCED_FORENSIC_VIZ:
        viz_base = _fv.compute_viz_evidence(
            image_bytes,
            rgb_img,
            forensic_base=forensic_base,
            model_scores=model_scores,
        )
        heatmap_analysis = _fv.build_unbiased_heatmap_analysis(viz_base, model_scores) if viz_base else {}
        _store_heatmap_state(result_token, viz_base, model_scores, None)
    else:
        heatmap_analysis = _build_heatmap_analysis(forensic_base, model_scores, verdict_context) if forensic_base else {}
        _store_heatmap_state(result_token, forensic_base, model_scores, verdict_context)

    inference_time_ms = int((time.perf_counter() - start_time) * 1000)
    logger.info("Detection (without heatmaps) took %d ms (threads=%d)", inference_time_ms, _CPU_THREADS)

    arch_label = " + ".join(m["model"].split("/")[-1] for m in model_scores)
    top_candidate = (
        edit_candidate
        or (provenance["ai_tags"][0] if provenance["ai_tags"] else f"Domain: {domain.replace('_', ' ').title()}")
    )

    with _MODEL_LOCK:
        loader_warnings = list(_LOAD_WARNINGS.values())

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
            "domain_ood": ood_unseen_domain,
            "clip_max_cosine": clip_max_cosine,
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
            "uncertainty": uncertainty,
            "corroboration_mode": "single_model_fast" if single_model_only else "multi_model_consensus",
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
            "heatmap_analysis": heatmap_analysis,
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
                "c2pa_present": provenance["c2pa_present"],
                "c2pa_verified": provenance["c2pa_verified"],
                "verified_ai_provenance": has_verified_ai_provenance,
            },
            "loader_warnings": loader_warnings,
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
def _active_failed_keys() -> list[str]:
    """Return cache keys currently inside the failure retry cooldown window."""
    now = time.time()
    with _MODEL_LOCK:
        return sorted(
            k for k, v in _LOADED_POOL.items()
            if v is None and (now - _FAILED_AT.get(k, 0.0)) < LOAD_RETRY_SECONDS
        )


def _config_fingerprint() -> str:
    """Anything that can change a score goes here, so cached results never go stale."""
    try:
        cal_mtime = CALIBRATION_PATH.stat().st_mtime_ns
    except OSError:
        cal_mtime = 0
    degraded = ",".join(_active_failed_keys())
    parts = [
        RESULT_VERSION,
        f"torch:{DEVICE}:fp32|ort:CPUExecutionProvider:int8-encoders:fp32-head|threads:{_CPU_THREADS}",
        SMAUG_MODEL_ID, ONNX_DUAL_MODEL_ID, SIGLIP_MODEL_ID, SWINV2_MODEL_ID, SWIN_MODEL_ID,
        ART_VIT_MODEL_ID, CLIP_DOMAIN_MODEL_ID,
        str(ENABLE_DOMAIN_ROUTING), str(CLIP_OOD_COSINE_THRESHOLD), DETECTOR_PROFILE, str(FAST_CASCADE), str(FULL_TTA),
        str(TEMPERATURE), str(ENSEMBLE_TEMPERATURE), str(ENSEMBLE_BIAS), _SMAUG_CROPS,
        "se1" if (SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET) else "se0",
        str(cal_mtime),
        f"p5c:{int(PHASE5C_DETECTION)}",
        f"viz:{int(ENHANCED_FORENSIC_VIZ)}",
        *( [f"elag:{ELA_DISPLAY_GAIN}"] if ELA_DISPLAY_GAIN != 1.0 else [] ),
        f"degraded:{degraded}",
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
    forensics = result.get("forensics") or {}
    if not forensics.get("model_breakdown"):
        return
    # Skip caching only if a model required for the active domain failed (allowing caching when
    # optional/unrelated models like onnx_dual or art_vit failed and fallbacks ran cleanly).
    required_keys = ("clip_router",) if ENABLE_DOMAIN_ROUTING else ()
    with _MODEL_LOCK:
        if any(k in _LOADED_POOL and _LOADED_POOL[k] is None for k in required_keys):
            return
    with _RESULT_LOCK:
        _RESULT_CACHE[key] = copy.deepcopy(result)
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > RESULT_CACHE_SIZE:
            _RESULT_CACHE.popitem(last=False)


def clear_result_cache() -> None:
    global _CACHE_HITS, _CACHE_MISSES
    with _RESULT_LOCK:
        _RESULT_CACHE.clear()
        _CACHE_HITS = 0
        _CACHE_MISSES = 0
    with _HEATMAP_LOCK:
        _HEATMAP_STATE.clear()
    with _ATTR_LOCK:
        _ATTR_CACHE.clear()


def _probe_optional_subsystem(mod_name: str, subsystem_key: str) -> dict[str, Any]:
    """Check whether an optional binary dependency imports cleanly and report runtime failures."""
    installed = importlib.util.find_spec(mod_name) is not None
    with _MODEL_LOCK:
        runtime_err = _SUBSYSTEM_ERRORS.get(subsystem_key)
    if not installed:
        return {"installed": False, "active": False, "error": runtime_err}
    try:
        importlib.import_module(mod_name)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        logger.warning("Optional dependency %s import check failed (%s)", mod_name, err)
        return {"installed": True, "active": False, "error": err}
    return {"installed": True, "active": runtime_err is None, "error": runtime_err}


def get_detector_diagnostics() -> dict[str, Any]:
    """Lightweight observability snapshot: loaded models, C2PA/ONNX health, calibration, and cache hit rate."""
    with _MODEL_LOCK:
        loaded_models = {
            k: v.get("model_id", k) for k, v in _LOADED_POOL.items() if v is not None
        }
        failed_models = sorted(k for k, v in _LOADED_POOL.items() if v is None)
        load_warnings = dict(_LOAD_WARNINGS)
        sub_errors = dict(_SUBSYSTEM_ERRORS)

    with _RESULT_LOCK:
        cache_size = len(_RESULT_CACHE)
        hits = _CACHE_HITS
        misses = _CACHE_MISSES
    with _HEATMAP_LOCK:
        heatmap_count = len(_HEATMAP_STATE)

    total_reqs = hits + misses
    hit_rate = round(hits / total_reqs, 4) if total_reqs > 0 else 0.0
    c2pa_status = _probe_optional_subsystem("c2pa", "c2pa")
    ort_status = _probe_optional_subsystem("onnxruntime", "onnxruntime")
    ort_status["model_loaded"] = "onnx_dual" in loaded_models

    cal_temp, cal_bias, _, _, is_calibrated = _load_calibration_params("photo")
    degraded = bool(load_warnings or sub_errors or failed_models or (ort_status["installed"] and not ort_status["active"]) or (c2pa_status["installed"] and not c2pa_status["active"]))

    return {
        "status": "degraded" if degraded else "ok",
        "result_version": RESULT_VERSION,
        "detector_profile": DETECTOR_PROFILE,
        "fast_cascade": FAST_CASCADE,
        "models": {
            "loaded": loaded_models,
            "failed": failed_models,
            "warnings": load_warnings,
        },
        "subsystems": {
            "c2pa": c2pa_status,
            "onnxruntime": ort_status,
            "sightengine": {"configured": bool(SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET)},
        },
        "calibration": {
            "mode": "empirical_platt" if is_calibrated else "prior_temperature",
            "temperature": round(cal_temp, 4),
            "bias": round(cal_bias, 4),
            "calibration_file_exists": CALIBRATION_PATH.exists(),
        },
        "cache": {
            "size": cache_size,
            "max_size": RESULT_CACHE_SIZE,
            "heatmap_states": heatmap_count,
            "hits": hits,
            "misses": misses,
            "hit_rate": hit_rate,
        },
    }


def _attr_context_override(
    attr_res: dict[str, Any],
    ensemble_ai_likelihood: float | None,
) -> dict[str, Any]:
    """Attach ensemble disagreement context on cached or fresh attribution without mutating scores."""
    out = copy.deepcopy(attr_res)
    aa = out.get("attribution_analysis")
    if not isinstance(aa, dict):
        return out
    base_ai = float(aa.get("baseline_ai_score", 0.0))
    if ensemble_ai_likelihood is not None and base_ai < 0.25 and ensemble_ai_likelihood >= 0.50:
        short_name = aa.get("model_short_name", "swinv2")
        aa["status"] = "weak_detector_signal"
        aa["caveat"] = (
            f"Single lightweight detector ({short_name}) scored {base_ai * 100:.1f}% AI on full-frame input, "
            f"even though the full ensemble scored {ensemble_ai_likelihood * 100:.1f}% AI. "
            "Occlusion attribution explains only this single detector's response and does not explain the primary detectors."
        )
    return out


def compute_deep_attribution(
    image_bytes: bytes,
    progress_cb: Any = None,
    *,
    ensemble_ai_likelihood: float | None = None,
) -> dict[str, Any]:
    """Run optional CPU-bounded 3x3 occlusion attribution on one lightweight existing detector."""
    if not ENABLE_DEEP_ATTRIBUTION:
        return {
            "available": False,
            "reason": "Deep occlusion attribution is disabled (APAT_ENABLE_DEEP_ATTRIBUTION=false).",
        }

    digest = hashlib.sha256(image_bytes).hexdigest()
    attr_key = f"{digest}|{SWINV2_MODEL_ID}|t:{TEMPERATURE}|bs:{DEEP_ATTRIBUTION_BATCH_SIZE}|g3"

    with _ATTR_LOCK:
        hit = _ATTR_CACHE.get(attr_key)
        if hit is not None:
            _ATTR_CACHE.move_to_end(attr_key)
            cached_out = _attr_context_override(hit, ensemble_ai_likelihood)
            if isinstance(cached_out.get("attribution_analysis"), dict):
                cached_out["attribution_analysis"]["cache_hit"] = True
            return cached_out

    with _DETECT_SEM:
        with _ATTR_LOCK:
            hit = _ATTR_CACHE.get(attr_key)
            if hit is not None:
                _ATTR_CACHE.move_to_end(attr_key)
                cached_out = _attr_context_override(hit, ensemble_ai_likelihood)
                if isinstance(cached_out.get("attribution_analysis"), dict):
                    cached_out["attribution_analysis"]["cache_hit"] = True
                return cached_out

        rgb_img = _decode_rgb_image(image_bytes)
        res = _ma.compute_occlusion_attribution(
            rgb_img,
            detector_loader=lambda: _get_or_load("swinv2", _load_hf_classifier, SWINV2_MODEL_ID),
            score_batch_fn=lambda det, imgs: _score_hf_detector(det, imgs, [1.0] * len(imgs))[1],
            ensemble_ai_likelihood=ensemble_ai_likelihood,
            batch_size=DEEP_ATTRIBUTION_BATCH_SIZE,
            progress_cb=progress_cb,
        )

    if res.get("available") and isinstance(res.get("attribution_analysis"), dict):
        res["attribution_analysis"]["cache_hit"] = False
        max_attr_entries = max(1, min(24, HEATMAP_STATE_SIZE))
        with _ATTR_LOCK:
            _ATTR_CACHE[attr_key] = copy.deepcopy(res)
            _ATTR_CACHE.move_to_end(attr_key)
            while len(_ATTR_CACHE) > max_attr_entries:
                _ATTR_CACHE.popitem(last=False)
    return _attr_context_override(res, ensemble_ai_likelihood)


def run_ai_detection(
    image_bytes: bytes,
    progress_cb: Any = None,
    include_heatmaps: bool = True,
    include_attribution: bool = False,
) -> dict:
    """
    Public entry point (same signature as before, plus include_heatmaps / include_attribution).

    include_heatmaps=True     : behaves like the original (heatmaps inside the result).
    include_heatmaps=False    : returns the verdict sooner; fetch overlays later with
                                render_heatmaps(result["heatmap_token"]).
    include_attribution=True  : additionally runs optional deep-scan 3x3 occlusion attribution
                                without modifying classification scores or fast-scan defaults.
    """
    global _CACHE_HITS, _CACHE_MISSES
    t_call = time.perf_counter()
    digest = hashlib.sha256(image_bytes).hexdigest()
    token = digest + "|" + _config_fingerprint()

    def _attach_heatmaps(res: dict[str, Any]) -> None:
        if not include_heatmaps:
            return
        t_hm = time.perf_counter()
        hm_token = res.get("heatmap_token") or token
        fx_block = res.get("forensics") or {}
        hm_ctx = {
            "ai_prob": float(res.get("ai_likelihood", 0.5)),
            "edit_score": float(res.get("edit_likelihood", 0.0)),
            "edit_classification": str(fx_block.get("edit_classification", "")),
            "verdict": str(res.get("verdict", "")),
        }
        res["heatmaps"] = render_heatmaps(hm_token) or _rebuild_heatmaps(
            hm_token, image_bytes, fx_block.get("model_breakdown", []), hm_ctx
        )
        res["model_info"]["inference_time_ms"] += int((time.perf_counter() - t_hm) * 1000)

    def _attach_attribution(res: dict[str, Any]) -> None:
        if not include_attribution:
            return
        attr_res = compute_deep_attribution(
            image_bytes,
            progress_cb=progress_cb,
            ensemble_ai_likelihood=float(res.get("ai_likelihood", 0.5)),
        )
        if attr_res.get("available"):
            res.setdefault("forensics", {})["model_attribution"] = attr_res["attribution_analysis"]
            if include_heatmaps and isinstance(res.get("heatmaps"), dict) and attr_res.get("heatmap"):
                res["heatmaps"]["attribution"] = attr_res["heatmap"]
        else:
            res.setdefault("forensics", {})["model_attribution"] = attr_res

    cached = _cache_get(token)
    if cached is not None:
        with _RESULT_LOCK:
            _CACHE_HITS += 1
        cached["model_info"]["inference_time_ms"] = int((time.perf_counter() - t_call) * 1000)
        cached["model_info"]["cache_hit"] = True
        _attach_heatmaps(cached)
        _attach_attribution(cached)
        return cached

    with _DETECT_SEM:
        # Another request for the same image may have finished while this one was waiting.
        cached = _cache_get(token)
        if cached is not None:
            with _RESULT_LOCK:
                _CACHE_HITS += 1
            cached["model_info"]["inference_time_ms"] = int((time.perf_counter() - t_call) * 1000)
            cached["model_info"]["cache_hit"] = True
            _attach_heatmaps(cached)
            _attach_attribution(cached)
            return cached

        with _RESULT_LOCK:
            _CACHE_MISSES += 1
        result = _run_ai_detection_impl(image_bytes, progress_cb, token)
        store_token = digest + "|" + _config_fingerprint()

    _cache_put(store_token, result)
    _attach_heatmaps(result)
    _attach_attribution(result)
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
