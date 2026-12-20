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
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Configure P-core thread count & Hub defaults before importing PyTorch/Transformers
_CPU_THREADS = int(os.getenv("APAT_CPU_THREADS", "4"))
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Optional offline mode once all models are downloaded (removes Hub network checks)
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
_SMAUG_CROPS = os.getenv("AI_DETECTOR_SMAUG_CROPS", "1").strip()

RESULT_CACHE_SIZE = max(0, int(os.getenv("APAT_RESULT_CACHE_SIZE", "64")))
HEATMAP_STATE_SIZE = max(1, int(os.getenv("APAT_HEATMAP_STATE_SIZE", "24")))
LOAD_RETRY_SECONDS = max(0, int(os.getenv("APAT_LOAD_RETRY_SECONDS", "300")))
RESULT_VERSION = os.getenv("APAT_RESULT_VERSION", "1")

AI_THRESHOLD = 0.68
HUMAN_THRESHOLD = 0.32
DOMAIN_THRESHOLDS: dict[str, tuple[float, float]] = {
    "photo": (HUMAN_THRESHOLD, AI_THRESHOLD),
    "illustration": (0.34, 0.70),
    "document": (0.36, 0.72),
    "graphic_text": (0.38, 0.74),
}

_DOMAIN_PROMPTS = [
    "a camera photograph of people, indoor room, outdoor street, animals, or real-world objects",
    "a close-up photograph of a handwritten paper notebook page, textbook, or printed form",
    "a 2D anime, cartoon, manga, or digital illustration painting",
    "a computer desktop, mobile app, or web browser user interface screenshot",
]
_DOMAIN_KEYS = ("photo", "document", "illustration", "graphic_text")

_MODEL_LOCK = threading.Lock()
_LOADED_POOL: dict[str, Any] = {}
_FAILED_AT: dict[str, float] = {}
_LOAD_WARNINGS: list[str] = []
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False

# Serialize neural CPU runs and overlap light I/O + forensics in a helper pool
_DETECT_SEM = threading.BoundedSemaphore(1)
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

    # Pre-encode static domain prompts once instead of repeating on every upload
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
    """Thread-safe lazy cache; retries transiently failed loads after LOAD_RETRY_SECONDS."""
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
    probs = None
    if text_emb is not None:
        try:
            pixel_values = router["processor"](images=center_sq, return_tensors="pt")["pixel_values"].to(DEVICE)
            with torch.inference_mode():
                img_emb = router["model"].get_image_features(pixel_values=pixel_values)
                if isinstance(img_emb, torch.Tensor) and img_emb.dim() == 2:
                    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                    logits = router["model"].logit_scale.exp() * (img_emb @ text_emb.T)
                    probs = torch.softmax(logits[0], dim=-1)
        except Exception:
            probs = None

    if probs is None:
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
    if domain_scores["illustration"] >= 0.50 and (domain_scores["illustration"] - photo_score) >= 0.15:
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
            # Start with Smaug alone on screenshots; escalate to onnx_dual only if borderline
            weighted_models.append((smaug, 1.0))
        else:
            onnx_dual = _load_optional_onnx_dual()
            if smaug is not None and onnx_dual is not None:
                # Drop Ateeqq here: legacy photo-trained ViTs false-flag OS/UI screenshots at 99%+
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
        if FAST_CASCADE and smaug is not None:
            siglip = _get_or_load("siglip", _load_hf_classifier, SIGLIP_MODEL_ID)
            if siglip is not None:
                weighted_models.append((smaug, 0.72))
                weighted_models.append((siglip, 0.28))
            else:
                onnx_dual = _load_optional_onnx_dual()
                weighted_models.append((smaug, 0.55))
                if onnx_dual is not None:
                    weighted_models.append((onnx_dual, 0.45))
        else:
            onnx_dual = _load_optional_onnx_dual()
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


def _inspect_provenance(image_bytes: bytes) -> dict[str, Any]:
    """Inspect EXIF, PNG text chunks, and XMP headers for verified AI generation tags or camera EXIF."""
    ai_tags: list[str] = []
    camera_fields: list[str] = []

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            info_blob_parts = []
            for key, val in (img.info or {}).items():
                if isinstance(val, (bytes, bytearray)):
                    continue
                key_l = str(key).lower()
                if key_l in {"parameters", "prompt", "workflow"} and val:
                    ai_tags.append(f"Embedded generation chunk: {key}")
                info_blob_parts.append(f"{key}:{str(val)[:20000]}")

            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif.items()}
                for hw_key in ("Make", "Model", "LensModel"):
                    if tag_map.get(hw_key):
                        camera_fields.append(f"{hw_key}={tag_map[hw_key].strip()}")
                for meta_key in ("Software", "ImageDescription", "Artist", "UserComment"):
                    if tag_map.get(meta_key):
                        info_blob_parts.append(tag_map[meta_key])

            header_text = image_bytes[:131072].decode("utf-8", errors="ignore").lower()
            combined_text = (" ".join(info_blob_parts)).lower() + " " + header_text

            for marker, label in _AI_METADATA_MARKERS.items():
                if marker in combined_text and label not in ai_tags:
                    ai_tags.append(label)
    except Exception:
        pass

    return {"ai_tags": ai_tags, "camera_fields": camera_fields}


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
    Build distortion-free (1:1 square) Test-Time Augmentation views so widescreen
    16:9 / 4:3 camera photos are never squashed when resized to 224x224.
    """
    w, h = rgb_img.size
    min_dim = min(w, h)
    max_dim = max(w, h)

    cx0 = (w - min_dim) // 2
    cy0 = (h - min_dim) // 2
    center_sq = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))
    center_flip = ImageOps.mirror(center_sq)

    views: list[Image.Image] = [center_sq, center_flip]
    weights: list[float] = [0.65, 0.35]
    names: list[str] = ["center_square", "center_square_hflip"]

    if FULL_TTA and max_dim / max(1, min_dim) >= 1.35:
        if w > h:
            views.append(rgb_img.crop((0, 0, min_dim, min_dim)))
            views.append(rgb_img.crop((w - min_dim, 0, w, min_dim)))
            names.extend(["left_square", "right_square"])
        else:
            views.append(rgb_img.crop((0, 0, min_dim, min_dim)))
            views.append(rgb_img.crop((0, h - min_dim, min_dim, h)))
            names.extend(["top_square", "bottom_square"])
        weights = [0.40, 0.20, 0.20, 0.20]

    if FULL_TTA and min_dim >= 448:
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
        # SmaugImageDetect explicitly asserts crops in (1, 3)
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

    # Always run 1 centered/global crop first; only run extra regional passes if genuinely borderline or ELA spike
    if max_dim / max(1, min_dim) >= 1.65:
        cx0 = (w - min_dim) // 2
        cy0 = (h - min_dim) // 2
        first_crop = rgb_img.crop((cx0, cy0, cx0 + min_dim, cy0 + min_dim))
    else:
        first_crop = rgb_img

    global_prob = _run_onnx_crop(det, first_crop, mean, std)
    crop_probs = [global_prob]
    smaug_borderline = smaug_prob_hint is not None and (0.26 <= smaug_prob_hint <= 0.74)
    global_borderline = 0.26 <= global_prob <= 0.74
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


def _read_calibration_cfg() -> dict[str, Any] | None:
    """Return parsed calibration.json, re-reading only when its mtime changes."""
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
    eps = 1e-6
    p = min(1.0 - eps, max(eps, float(raw_prob)))
    logit = math.log(p / (1.0 - p))
    z = (logit + bias) / max(0.25, float(temp))
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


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


def _build_forensic_heatmaps(
    rgb_img: Image.Image,
    model_scores: list[dict[str, Any]],
) -> dict[str, str]:
    """Build full-frame overlay, ELA, noise residual, and 2D FFT heatmaps strictly in RAM."""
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
        orig_arr, ela_mag, noise_mag, fft_norm, _ = _compute_forensic_arrays(small)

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

        # Blend gentle spatial focus if directional detector crops disagreed strongly across halves
        h_bias, v_bias = _extract_regional_direction(model_scores, w, h)
        sh, sw = heat.shape
        if abs(h_bias) >= 0.20:
            ramp_x = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
            if h_bias < 0:
                ramp_x = 1.0 - ramp_x
            strength = 0.35 * min(1.0, (abs(h_bias) - 0.15) / 0.55)
            heat = np.clip(heat + ramp_x * strength, 0.0, 1.0)
        if abs(v_bias) >= 0.20:
            ramp_y = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
            if v_bias < 0:
                ramp_y = 1.0 - ramp_y
            strength = 0.35 * min(1.0, (abs(v_bias) - 0.15) / 0.55)
            heat = np.clip(heat + ramp_y * strength, 0.0, 1.0)

        heat_rgb = _apply_thermal_lut(heat)
        # Transparent RGBA overlay lets the live UI blend heatmaps seamlessly over crisp full-color originals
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


def _inspect_pixel_forensics(rgb_img: Image.Image) -> dict[str, float]:
    """Compute fast RAM-only ELA anomaly, noise spread, and 2D FFT high-frequency energy."""
    try:
        import numpy as np

        w, h = rgb_img.size
        if min(w, h) < 32:
            return {}

        # Align large crop to 8px multiples to preserve native JPEG DCT block boundaries cleanly
        if max(w, h) > 640:
            cw, ch = min(w, 640), min(h, 640)
            x0 = ((w - cw) // 2) & ~7
            y0 = ((h - ch) // 2) & ~7
            roi = rgb_img.crop((x0, y0, x0 + cw, y0 + ch))
        else:
            roi = rgb_img

        def grid_4x4(arr: np.ndarray, stat_fn) -> list[float]:
            rh, rw = arr.shape
            vals: list[float] = []
            for r in range(4):
                y_start, y_end = (r * rh) // 4, ((r + 1) * rh) // 4
                for c in range(4):
                    x_start, x_end = (c * rw) // 4, ((c + 1) * rw) // 4
                    if y_end > y_start and x_end > x_start:
                        vals.append(float(stat_fn(arr[y_start:y_end, x_start:x_end])))
            return vals

        _, ela_mag, residual, _, hf_ratio = _compute_forensic_arrays(roi)
        ela_blocks = grid_4x4(ela_mag, np.mean)
        med_ela = float(np.median(ela_blocks)) if ela_blocks else 0.0
        max_ela = max(ela_blocks) if ela_blocks else 0.0
        ela_ratio = max_ela / (med_ela + 0.25)

        noise_blocks = grid_4x4(residual, np.std)
        noise_spread = (max(noise_blocks) - min(noise_blocks)) if noise_blocks else 0.0

        return {
            "ela_anomaly_ratio": round(ela_ratio, 2),
            "mean_noise": round(float(residual.mean()), 3),
            "noise_spread": round(noise_spread, 3),
            "high_freq_energy_ratio": round(hf_ratio, 4),
        }
    except Exception:
        return {}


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

    # Skip inter-model disagreement dampening if regional crop analysis flagged a localized composite edit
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


def _store_heatmap_state(token: str, rgb_img: Image.Image, model_scores: list[dict[str, Any]]) -> None:
    """Keep a <=520px RAM copy briefly so deferred or repeated heatmap requests need no re-decode."""
    w, h = rgb_img.size
    if min(w, h) < 32:
        return
    scale = min(1.0, 520.0 / float(max(w, h)))
    rgb_small = (
        rgb_img.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR)
        if scale < 1.0
        else rgb_img.copy()
    )
    with _HEATMAP_LOCK:
        _HEATMAP_STATE[token] = {
            "rgb_small": rgb_small,
            "scores": copy.deepcopy(model_scores),
            "rendered": None,
        }
        _HEATMAP_STATE.move_to_end(token)
        while len(_HEATMAP_STATE) > HEATMAP_STATE_SIZE:
            _HEATMAP_STATE.popitem(last=False)


def render_heatmaps(token: str) -> dict[str, str]:
    """Render (or return cached) heatmaps for a result token; empty dict if expired."""
    with _HEATMAP_LOCK:
        state = _HEATMAP_STATE.get(token)
        if state is None:
            return {}
        if state["rendered"] is not None:
            _HEATMAP_STATE.move_to_end(token)
            return dict(state["rendered"])
        rgb_small, scores = state["rgb_small"], state["scores"]

    rendered = _build_forensic_heatmaps(rgb_small, scores)
    with _HEATMAP_LOCK:
        state = _HEATMAP_STATE.get(token)
        if state is not None:
            state["rendered"] = rendered
    return dict(rendered)


def _rebuild_heatmaps(token: str, image_bytes: bytes, model_scores: list[dict[str, Any]]) -> dict[str, str]:
    """Recompute overlays from bytes if a cached verdict outlived _HEATMAP_STATE."""
    try:
        rgb_img = _decode_rgb_image(image_bytes)
    except Exception as exc:
        logger.warning("Heatmap rebuild failed (%s)", exc)
        return {}
    _store_heatmap_state(token, rgb_img, model_scores)
    return render_heatmaps(token)


def _config_fingerprint() -> str:
    """Include every setting or file mtime that can affect a score."""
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


def _run_ai_detection_impl(
    image_bytes: bytes,
    progress_cb: Any,
    result_token: str,
) -> dict:
    """
    Runs domain-aware AI image detection (Photo vs 2D Art routing) + aspect-preserving TTA
    + native pixel forensics & optional Sightengine hybrid vote overlapped in _AUX_POOL.
    """
    start_time = time.perf_counter()

    def _emit(step: int, title: str, detail: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(step, title, detail)
        except Exception:
            pass

    _emit(1, "Inspecting Metadata & Pixel ELA", "Checking EXIF provenance, JPEG quantization, and ELA blocks...")
    provenance = _inspect_provenance(image_bytes)
    compression_info = _inspect_jpeg_quality(image_bytes)
    rgb_img = _decode_rgb_image(image_bytes)
    width, height = rgb_img.size
    min_dim = min(width, height)

    # Overlap native 8px-aligned pixel forensics and external network API with neural routing/scoring
    forensic_future = _AUX_POOL.submit(_inspect_pixel_forensics, rgb_img)
    sightengine_future = _AUX_POOL.submit(_query_sightengine, image_bytes)

    # Cap working neural canvas cleanly to <= 1024px so giant multi-megapixel phone photos decode fast
    if max(width, height) > 1024:
        model_img = rgb_img.copy()
        model_img.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    else:
        model_img = rgb_img

    _emit(2, "Routing Visual Domain", "Classifying Photo vs Illustration vs Document vs UI via CLIP...")
    domain, domain_scores = _classify_visual_domain(model_img)
    pixel_stats = forensic_future.result()
    ela_anomaly_spike = domain == "photo" and pixel_stats.get("ela_anomaly_ratio", 0.0) >= 2.8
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

    for det, weight in ensemble:
        _score_and_record(det, weight)

    # Confidence-gated escalation (keep calibrated 0.14..0.84 / 0.25 spread gates; skip only if provenance confirms AI)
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
            or spread > 0.25
            or (0.14 <= local_ai_sum <= 0.84)
            or (domain == "illustration" and len(model_scores) < 2)
        )
        if need_escalation and not has_onnx:
            _emit(3, "Deep Cascade Verification", "Mixed signals detected — escalating to SigLIP2 + DINOv2-Large...")
            onnx_dual = _load_optional_onnx_dual()
            if onnx_dual is not None:
                esc_w = 0.25 if domain == "illustration" else (0.30 if domain == "graphic_text" else 0.45)
                keep_scale = 1.0 - esc_w
                for m in model_scores:
                    m["weight"] = float(m["weight"]) * keep_scale
                local_ai_sum *= keep_scale
                _score_and_record(onnx_dual, esc_w)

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

    disagreement = (
        max(ai_probs_by_model) - min(ai_probs_by_model) if len(ai_probs_by_model) > 1 else 0.0
    )
    has_ai_vote = any(p >= 0.55 for p in ai_probs_by_model)
    has_real_vote = any(p <= 0.45 for p in ai_probs_by_model)
    true_conflict = (has_ai_vote and has_real_vote and disagreement > 0.30) or disagreement > 0.45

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
        else:
            limits.append("Heavy JPEG recompression, cropping, or filters can reduce pixel reliability.")

    real_prob = 1.0 - synthetic_prob
    verdict, signal_level = _classify_band(
        synthetic_prob,
        true_conflict,
        min_dim,
        has_ai_provenance=bool(provenance["ai_tags"]),
        domain=domain,
        ai_threshold=ai_thresh,
        human_threshold=human_thresh,
        low_reliability=low_reliability,
    )
    confidence_score = max(real_prob, synthetic_prob)
    _emit(4, "Calibrating & Building Heatmaps", "Applying domain calibration and rendering 4 forensic overlays...")
    _store_heatmap_state(result_token, rgb_img, model_scores)
    inference_time_ms = int((time.perf_counter() - start_time) * 1000)

    arch_label = " + ".join(m["model"].split("/")[-1] for m in model_scores)
    top_candidate = (
        provenance["ai_tags"][0]
        if provenance["ai_tags"]
        else f"Domain: {domain.replace('_', ' ').title()}"
    )

    return {
        "verdict": verdict,
        "confidence_score": round(confidence_score, 4),
        "ai_likelihood": round(synthetic_prob, 4),
        "signal_level": signal_level,
        "probabilities": {
            "real": round(real_prob, 4),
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
                "camera_exif": provenance["camera_fields"],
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


def run_ai_detection(image_bytes: bytes, progress_cb: Any = None, include_heatmaps: bool = True) -> dict:
    """
    Public entry point (backward-compatible signature plus optional include_heatmaps).

    include_heatmaps=True  : attaches all 4 forensic maps (also cached in _HEATMAP_STATE).
    include_heatmaps=False : returns verdict sooner; fetch overlays later via render_heatmaps(result["heatmap_token"]).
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


def warmup_detectors() -> None:
    """Preload router and primary detectors, then run dummy forward passes under _DETECT_SEM."""
    try:
        dummy = Image.new("RGB", (256, 256), (128, 128, 128))
        clip = (
            _get_or_load("clip_router", _load_clip_router, CLIP_DOMAIN_MODEL_ID)
            if ENABLE_DOMAIN_ROUTING
            else None
        )
        smaug = siglip = None
        if DETECTOR_PROFILE == "max":
            smaug = _get_or_load("smaug", _load_smaug_detector, SMAUG_MODEL_ID)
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
            if siglip is not None:
                try:
                    views, weights, _ = _build_tta_views(dummy)
                    _score_hf_detector(siglip, views, weights)
                except Exception as exc:
                    logger.warning("SigLIP dummy inference skipped: %s", exc)
    except Exception as exc:
        logger.warning("Background detector warmup skipped: %s", exc)


def trigger_background_warmup() -> None:
    """Kick off background warmup once when a user uploads their first image (never delays login)."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True
    threading.Thread(target=warmup_detectors, daemon=True).start()
