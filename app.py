"""Authenticity Lab - Streamlit app.

Expects a folder named `models/` next to this file (override with the MODEL_DIR environment variable) containing
clf.keras, ae.keras, fusion.joblib, and config.json.
Run with:  streamlit run app.py
"""
import base64
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import os
import re
from string import Template

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from PIL import ExifTags, Image

try:
    import c2pa
except Exception:
    c2pa = None

try:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
except Exception:
    ort = None
    hf_hub_download = None

try:
    from streamlit_back_camera_input import back_camera_input
except Exception:
    back_camera_input = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "models")
BG_DARK_PATH = os.path.join(BASE_DIR, "assets", "bg_dark.jpg")
BG_LIGHT_PATH = os.path.join(BASE_DIR, "assets", "bg_light.jpg")
CSS_PATH = os.path.join(BASE_DIR, "styles.css")
REPORT_TMPL_PATH = os.path.join(BASE_DIR, "templates", "report.html")
JS_PATH = os.path.join(BASE_DIR, "assets", "taskbar.js")

st.set_page_config(page_title="Authenticity Lab", page_icon="🔍", layout="wide")

if "dark" not in st.session_state:
    st.session_state.dark = True


# --------------------------------------------------------------------------- styling & assets
@st.cache_resource
def load_backgrounds() -> dict[str, str]:
    out = {}
    for key, path in (("dark", BG_DARK_PATH), ("light", BG_LIGHT_PATH)):
        if os.path.exists(path):
            with open(path, "rb") as f:
                out[key] = base64.b64encode(f.read()).decode("ascii")
    return out


def arr_to_b64_png(arr: np.ndarray, size: int | None = None) -> str:
    im = Image.fromarray(arr)
    if size is not None:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def inject_styles(dark: bool):
    if dark:
        theme_vars = {
            "--overlay-top": "rgba(5, 10, 25, 0.60)",
            "--overlay-bottom": "rgba(5, 10, 25, 0.60)",
            "--bg-filter": "none",
            "--glass": "rgba(255, 255, 255, 0.06)",
            "--banner-bg": "rgba(255, 255, 255, 0.06)",
            "--border": "rgba(255, 255, 255, 0.25)",
            "--text": "#f8fafc",
            "--muted": "rgba(248, 250, 252, 0.80)",
            "--glow": "0 0 30px rgba(0, 200, 255, 0.18), inset 0 0 22px rgba(255, 255, 255, 0.06)",
            "--panel-blur": "blur(8px) saturate(140%)",
            "--eyebrow": "#06b6d4",
            "--accent-teal": "#06b6d4",
            "--conic-border": (
                "conic-gradient(from var(--angle), rgba(6, 182, 212, 0.72), "
                "rgba(255, 255, 255, 0.42), rgba(225, 29, 72, 0.72), "
                "rgba(6, 182, 212, 0.18), rgba(6, 182, 212, 0.72))"
            ),
            "--mask-white": "linear-gradient(#ffffff 0 0)",
            "--uploader-bg": "rgba(255, 255, 255, 0.06)",
            "--uploader-border": "1.5px dashed rgba(255, 255, 255, 0.30)",
            "--uploader-hover-glow": "0 0 22px rgba(6, 182, 212, 0.35)",
            "--upload-btn-bg": "linear-gradient(135deg, #c2185b, #ff5e7a)",
            "--upload-btn-glow": "0 4px 18px rgba(225, 29, 72, 0.42)",
            "--upload-btn-hover-glow": "0 6px 24px rgba(255, 94, 122, 0.55)",
            "--tab-inactive-bg": "rgba(255, 255, 255, 0.04)",
            "--tab-inactive-border": "1px solid rgba(255, 255, 255, 0.28)",
            "--tab-hover-glow": "0 0 14px rgba(6, 182, 212, 0.28)",
            "--tab-active-bg": "linear-gradient(135deg, #e11d48, #ff5e7a)",
            "--tab-active-border": "rgba(255, 255, 255, 0.45)",
            "--tab-active-text": "#ffffff",
            "--tab-active-glow": "0 0 22px rgba(225, 29, 72, 0.48)",
            "--banner-border": "rgba(6, 182, 212, 0.60)",
            "--banner-glow": "0 0 24px rgba(6, 182, 212, 0.22), inset 0 0 16px rgba(6, 182, 212, 0.08)",
            "--taskbar-bg": "rgba(10, 16, 36, 0.45)",
            "--taskbar-scrolled-bg": "rgba(8, 14, 32, 0.82)",
            "--taskbar-border": "rgba(255, 255, 255, 0.30)",
            "--taskbar-shadow": "0 0 24px rgba(6, 182, 212, 0.25), inset 0 0 14px rgba(255, 255, 255, 0.08)",
            "--taskbar-scrolled-shadow": "0 8px 32px rgba(0, 0, 0, 0.32), 0 0 26px rgba(6, 182, 212, 0.30)",
            "--toggle-track": "rgba(6, 182, 212, 0.55)",
            "--thumb-bg": "#ffffff",
            "--thumb-shadow": "0 2px 6px rgba(0, 0, 0, 0.25)",
            "--card-border": "rgba(255, 255, 255, 0.35)",
            "--card-real": "linear-gradient(135deg, #0b3a5b, #0e7490)",
            "--card-fake": "linear-gradient(135deg, #7a0c2e, #e11d48)",
            "--card-real-text": "#ffffff",
            "--card-fake-text": "#ffffff",
            "--card-text-shadow": "none",
            "--card-real-shadow": "0 10px 35px rgba(0, 200, 255, 0.25)",
            "--card-real-hover-shadow": "0 16px 42px rgba(6, 182, 212, 0.42)",
            "--card-fake-shadow": "0 10px 35px rgba(225, 29, 72, 0.32)",
            "--card-fake-hover-shadow": "0 16px 42px rgba(225, 29, 72, 0.50)",
            "--img-border": "rgba(255, 255, 255, 0.55)",
            "--img-shadow": "0 0 0 1px rgba(6, 182, 212, 0.40), 0 0 18px rgba(6, 182, 212, 0.25)",
            "--img-hover-shadow": "0 0 0 1px rgba(6, 182, 212, 0.72), 0 0 28px rgba(6, 182, 212, 0.48)",
            "--slider-track-bg": "rgba(255, 255, 255, 0.16)",
            "--slider-fill-bg": "linear-gradient(90deg, #c2185b, #e11d48, #ff5e7a)",
            "--slider-thumb-border": "#ffffff",
            "--slider-thumb-glow": "0 0 14px rgba(225, 29, 72, 0.55)",
        }
    else:
        theme_vars = {
            "--overlay-top": "rgba(40, 30, 36, 0.08)",
            "--overlay-bottom": "rgba(60, 30, 42, 0.14)",
            "--bg-filter": "brightness(0.95) saturate(1)",
            "--glass": "rgba(250, 244, 246, 0.62)",
            "--banner-bg": "rgba(250, 244, 246, 0.76)",
            "--border": "rgba(225, 29, 72, 0.22)",
            "--text": "#2a1219",
            "--muted": "#54343f",
            "--glow": "0 10px 36px rgba(225, 29, 72, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.55)",
            "--panel-blur": "blur(16px) saturate(160%)",
            "--eyebrow": "#be123c",
            "--accent-teal": "rgba(225, 29, 72, 0.35)",
            "--conic-border": (
                "conic-gradient(from var(--angle), rgba(225, 29, 72, 0.22), "
                "rgba(255, 255, 255, 0.55), rgba(225, 29, 72, 0.22), "
                "rgba(42, 18, 25, 0.08), rgba(225, 29, 72, 0.22))"
            ),
            "--mask-white": "linear-gradient(#ffffff 0 0)",
            "--uploader-bg": "rgba(250, 244, 246, 0.76)",
            "--uploader-border": "1.5px dashed rgba(225, 29, 72, 0.22)",
            "--uploader-hover-glow": "0 0 18px rgba(225, 29, 72, 0.08)",
            "--upload-btn-bg": "linear-gradient(135deg, #e11d48, #ff5e7a)",
            "--upload-btn-glow": "0 4px 16px rgba(225, 29, 72, 0.24)",
            "--upload-btn-hover-glow": "0 6px 22px rgba(225, 29, 72, 0.36)",
            "--tab-inactive-bg": "rgba(255, 255, 255, 0.45)",
            "--tab-inactive-border": "1px solid rgba(42, 18, 25, 0.20)",
            "--tab-hover-glow": "0 6px 18px rgba(225, 29, 72, 0.08)",
            "--tab-active-bg": "linear-gradient(135deg, #e11d48, #ff5e7a)",
            "--tab-active-border": "rgba(255, 255, 255, 0.55)",
            "--tab-active-text": "#ffffff",
            "--tab-active-glow": "0 6px 20px rgba(225, 29, 72, 0.28)",
            "--banner-border": "rgba(225, 29, 72, 0.22)",
            "--banner-glow": "0 10px 36px rgba(225, 29, 72, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.55)",
            "--taskbar-bg": "rgba(250, 244, 246, 0.62)",
            "--taskbar-scrolled-bg": "rgba(250, 244, 246, 0.84)",
            "--taskbar-border": "rgba(225, 29, 72, 0.22)",
            "--taskbar-shadow": "0 10px 32px rgba(225, 29, 72, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.55)",
            "--taskbar-scrolled-shadow": "0 12px 36px rgba(42, 18, 25, 0.14), 0 0 18px rgba(225, 29, 72, 0.08)",
            "--toggle-track": "rgba(42, 18, 25, 0.22)",
            "--thumb-bg": "#ffffff",
            "--thumb-shadow": "0 2px 6px rgba(42, 18, 25, 0.20)",
            "--card-border": "rgba(255, 255, 255, 0.45)",
            "--card-real": "linear-gradient(135deg, #67e8f9, #06b6d4)",
            "--card-fake": "linear-gradient(135deg, #fda4af, #e11d48)",
            "--card-real-text": "#2a1219",
            "--card-fake-text": "#ffffff",
            "--card-text-shadow": "0 1px 6px rgba(42, 18, 25, 0.16)",
            "--card-real-shadow": "0 10px 30px rgba(6, 182, 212, 0.16)",
            "--card-real-hover-shadow": "0 16px 38px rgba(6, 182, 212, 0.26)",
            "--card-fake-shadow": "0 10px 30px rgba(225, 29, 72, 0.08)",
            "--card-fake-hover-shadow": "0 16px 38px rgba(225, 29, 72, 0.18)",
            "--img-border": "rgba(255, 255, 255, 0.55)",
            "--img-shadow": "0 0 0 1px rgba(225, 29, 72, 0.35), 0 0 18px rgba(225, 29, 72, 0.25)",
            "--img-hover-shadow": "0 0 0 1px rgba(225, 29, 72, 0.65), 0 0 28px rgba(225, 29, 72, 0.45)",
            "--slider-track-bg": "rgba(42, 18, 25, 0.14)",
            "--slider-fill-bg": "linear-gradient(90deg, #c2185b, #e11d48, #ff5e7a)",
            "--slider-thumb-border": "#ffffff",
            "--slider-thumb-glow": "0 0 14px rgba(225, 29, 72, 0.42)",
        }

    bgs = load_backgrounds()
    bg_b64 = bgs.get("dark" if dark else "light", "")
    if bg_b64:
        theme_vars["--app-bg"] = (
            "linear-gradient(var(--overlay-top), var(--overlay-bottom)), "
            f'url("data:image/jpeg;base64,{bg_b64}") center / cover no-repeat'
        )
    else:
        theme_vars["--app-bg"] = "linear-gradient(var(--overlay-top), var(--overlay-bottom))"

    vars_block = ":root {\n" + "\n".join(f"  {k}: {v};" for k, v in theme_vars.items()) + "\n}\n"

    css_body = ""
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            css_body = f.read()
    st.markdown(f"<style>\n{vars_block}\n{css_body}\n</style>", unsafe_allow_html=True)


inject_styles(st.session_state.dark)


# --------------------------------------------------------------------------- models
@st.cache_resource(show_spinner="Loading modern ViT detector...")
def load_modern_detector():
    if ort is None or hf_hub_download is None:
        return None
    try:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        model_path = hf_hub_download(
            repo_id="neilxxx/ai-vs-human-SigLIP-ONNX",
            filename="onnx/model.onnx",
        )
        return ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading models...")
def load_resources():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    clf = tf.keras.models.load_model(os.path.join(MODEL_DIR, "clf.keras"), compile=False)
    ae = tf.keras.models.load_model(os.path.join(MODEL_DIR, "ae.keras"), compile=False)
    fusion = joblib.load(os.path.join(MODEL_DIR, "fusion.joblib"))
    base = next(l for l in clf.layers if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower())
    head = clf.get_layer("head")
    feat_model = tf.keras.Model(base.input, [base.get_layer("top_conv").output, base.output])
    modern_sess = load_modern_detector()
    return cfg, clf, ae, fusion, feat_model, head, modern_sess


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def to_model_input(pil_img, size):
    """Same recipe as training: RGB -> bilinear resize with antialias -> uint8."""
    arr = np.array(pil_img.convert("RGB"))
    t = tf.image.resize(arr, (size, size), method="bilinear", antialias=True)
    return tf.cast(tf.round(t), tf.uint8).numpy()


def gradcam(img, feat_model, head, size):
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, feats = feat_model(x, training=False)
        tape.watch(conv)
        score = head(feats, training=False)[:, 0]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (size, size)).numpy()[..., 0]


def predict_modern_ai(pil_img, sess):
    """Run SigLIP2 ONNX detector (trained on modern GPT-4o / Imagen / Flux / Midjourney vs photos)."""
    if pil_img is None or sess is None:
        return None
    im = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = (np.asarray(im, dtype="float32") / 255.0 - 0.5) / 0.5
    x = np.transpose(arr, (2, 0, 1))[None, ...]
    inp_name = sess.get_inputs()[0].name
    logits = sess.run(None, {inp_name: x})[0][0].astype("float32")
    e = np.exp(logits - np.max(logits))
    return float((e / e.sum())[0])  # index 0 = ai


def analyze(img, res, pil_img=None, meta=None):
    cfg, clf, ae, fusion, feat_model, head = res[:6]
    modern_sess = res[6] if len(res) > 6 else None

    x = img[None].astype("float32")
    logit = float(clf(x, training=False).numpy()[0, 0])
    rec = ae(x, training=False).numpy()[0]
    err = np.abs(img / 255.0 - rec).mean(-1)
    mean_err, p95 = float(err.mean()), float(np.percentile(err, 95))
    feats = np.array([[logit, mean_err, p95]])
    p_cnn_raw = float(sigmoid(logit))
    p_tf = float(fusion.predict_proba(feats)[0, 1])

    p_sig = predict_modern_ai(pil_img, modern_sess)
    if p_sig is not None:
        # Preserve legacy StyleGAN/GRAVEX precision while catching modern ChatGPT/Gemini/Meta outputs.
        p_visual = max(p_tf, 0.35 * p_tf + 0.65 * p_sig)
        p_cnn_display = max(p_cnn_raw, p_sig) if p_sig >= 0.70 else max(p_cnn_raw, 0.35 * p_cnn_raw + 0.65 * p_sig)
    else:
        p_visual = p_tf
        p_cnn_display = p_cnn_raw

    provenance_boosted = False
    p_fused = p_visual
    if meta and meta.get("provenance_is_ai"):
        floor = 0.96 if (meta["c2pa"]["present"] and meta["ai_tags_detected"]) else 0.92
        if floor > p_fused:
            p_fused = floor
            provenance_boosted = True

    out = dict(
        logit=logit,
        p_cnn=p_cnn_display,
        p_cnn_raw=p_cnn_raw,
        p_tf=p_tf,
        p_sig=p_sig,
        p_visual=p_visual,
        provenance_boosted=provenance_boosted,
        mean_err=mean_err,
        p95=p95,
        feats=feats,
        p_fused=p_fused,
        rec=rec,
        err=err,
    )
    z = (mean_err - cfg["ae_real_mean"]) / max(cfg["ae_real_std"], 1e-8)
    out["ae_z"] = float(z)
    return out


def overlay(img, heat, alpha):
    colored = (matplotlib.colormaps["jet"](np.clip(heat, 0, 1))[..., :3] * 255).astype("uint8")
    return (img * (1 - alpha) + colored * alpha).astype("uint8")


def verdict_for(p, lo, hi):
    if p >= hi:
        return "AI-GENERATED", True
    if p <= lo:
        return "REAL", False
    return "UNCERTAIN", p >= 0.5


def rescore_variant(pil_img, size, res, jpeg_quality=None, noise_sigma=0):
    img = pil_img.convert("RGB")
    if jpeg_quality is not None:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(jpeg_quality))
        img = Image.open(io.BytesIO(buf.getvalue()))
    arr = to_model_input(img, size)
    if noise_sigma > 0:
        noise = np.random.default_rng(0).normal(0, noise_sigma, arr.shape)
        arr = np.clip(arr.astype("float32") + noise, 0, 255).round().astype("uint8")
    pil_variant = Image.fromarray(arr) if noise_sigma > 0 else img
    return arr, analyze(arr, res, pil_img=pil_variant)


AI_META_SIGNATURES = (
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "midjourney",
    "chatgpt",
    "openai",
    "dall-e",
    "dall·e",
    "gpt-4o",
    "gpt-image",
    "made with google ai",
    "google generative ai",
    "google c2pa",
    "synthid",
    "gemini",
    "imagen",
    "meta ai",
    "imagined with ai",
    "generated with meta ai",
    "imagine with meta",
    "adobe firefly",
    "firefly",
    "bing image creator",
    "microsoft designer",
    "black forest labs",
    "flux.1",
    "ideogram",
    "invokeai",
    "novelai",
    "leonardo",
    "civitai",
    "compositewithtrainedalgorithmicmedia",
    "trainedalgorithmicmedia",
    "digitalalgorithmicmedia",
    "ai generated",
    "ai-generated",
)


def _decode_meta_val(val) -> str:
    if isinstance(val, bytes):
        for prefix in (b"ASCII\x00\x00\x00", b"UNICODE\x00", b"JIS\x00\x00\x00\x00\x00"):
            if val.startswith(prefix):
                val = val[len(prefix):]
                break
        txt = val.decode("utf-8", errors="ignore").replace("\x00", "").strip()
        if not txt:
            txt = val.decode("latin-1", errors="ignore").replace("\x00", "").strip()
        return txt[:400]
    return str(val).replace("\x00", "").strip()[:400]


def _flatten_nested(obj, prefix: str = "", out: dict | None = None) -> dict:
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_nested(v, key, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _flatten_nested(v, f"{prefix}[{i}]", out)
    elif obj is not None:
        val = _decode_meta_val(obj)
        if val:
            out[prefix] = val
    return out


def _detect_prominent_ai_source(text: str, c2pa_text: str, has_algo_source: bool, c2pa_present: bool) -> tuple[str | None, str | None]:
    """Identify prominent AI generators from metadata without false-triggering on real camera makers."""
    combined = f"{c2pa_text} {text}".lower()
    src_chan = "C2PA" if c2pa_text else "XMP/IPTC"

    def _chan(needle_list):
        c2_low = c2pa_text.lower()
        return "C2PA" if any(n in c2_low for n in needle_list) else src_chan

    rules = [
        ("ChatGPT / OpenAI", ("chatgpt", "openai", "gpt-4o", "gpt-image", "dall-e", "dall·e")),
        ("Google Gemini / Imagen", ("google generative ai", "made with google ai", "google c2pa", "google ai", "gemini", "imagen", "synthid")),
        ("Meta AI", ("meta ai", "imagined with ai", "generated with meta ai", "imagine with meta")),
        ("Adobe Firefly", ("adobe firefly", "firefly")),
        ("Microsoft Designer / Bing AI", ("bing image creator", "microsoft designer")),
        ("Midjourney", ("midjourney",)),
        ("xAI Grok", ("xai",)),
        ("Black Forest Labs / FLUX", ("black forest labs", "flux.1", "flux dev", "flux pro", "flux schnell")),
        ("Stable Diffusion / ComfyUI", ("comfyui", "automatic1111", "stable diffusion", "invokeai", "novelai", "civitai")),
        ("Ideogram", ("ideogram",)),
        ("Leonardo AI", ("leonardo.ai", "leonardo")),
    ]
    for label, needles in rules:
        if any(n in combined for n in needles):
            return label, _chan(needles)

    # Secondary issuer checks gated on algorithmic provenance so Pixel/Sony/Adobe cameras stay clean.
    if has_algo_source or c2pa_present:
        c2_low = c2pa_text.lower()
        if ("google llc" in c2_low or "google media processing" in c2_low) and has_algo_source:
            return "Google Gemini / Imagen", "C2PA"
        if ("meta platforms" in combined or "facebook" in combined or "instagram" in combined) and has_algo_source:
            return "Meta AI", "C2PA" if "meta" in c2_low else "XMP/IPTC"
        if "microsoft" in c2_low and has_algo_source:
            return "Microsoft Designer / Bing AI", "C2PA"
        if "grok" in combined:
            return "xAI Grok", src_chan

    return None, None


def inspect_metadata(raw_bytes: bytes, pil_img: Image.Image, filename: str) -> dict:
    """Inspect EXIF (incl. SubIFDs), XMP, IPTC/APP segments, PNG chunks, and full C2PA store."""
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    fmt = (pil_img.format or "JPEG").upper()
    mime = {"JPEG": "image/jpeg", "JPG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(
        fmt, "image/jpeg"
    )

    exif_map = {}
    try:
        raw_exif = pil_img.getexif()
        for tag_id, val in raw_exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            decoded = _decode_meta_val(val)
            if decoded:
                exif_map[str(name)] = decoded
        for ifd_enum in (ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo, ExifTags.IFD.Interop):
            try:
                sub = raw_exif.get_ifd(ifd_enum)
                for tag_id, val in sub.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    decoded = _decode_meta_val(val)
                    if decoded and str(name) not in exif_map:
                        exif_map[str(name)] = decoded
            except Exception:
                pass
    except Exception:
        pass

    text_chunks = {}
    for k, v in (pil_img.info or {}).items():
        if isinstance(v, (str, int, float)):
            text_chunks[str(k)] = str(v)[:400]
        elif isinstance(v, bytes):
            decoded = _decode_meta_val(v)
            if decoded:
                text_chunks[str(k)] = decoded

    # Extract parsed XMP via Pillow (defusedxml) + JPEG/WEBP XMP/IPTC/COM container segments
    xmp_map = {}
    try:
        xmp_raw = pil_img.getxmp()
        if xmp_raw:
            _flatten_nested(xmp_raw, "xmp", xmp_map)
    except Exception:
        pass

    for idx, seg in enumerate(getattr(pil_img, "applist", []) or []):
        try:
            marker, payload = seg
            if marker in ("APP1", "APP13", "COM") and payload:
                s = payload.decode("utf-8", errors="ignore")
                if not s.strip():
                    s = payload.decode("latin-1", errors="ignore")
                # Keep readable metadata tokens (XMP XML / IPTC strings / comments)
                cleaned = re.sub(r"[^\x20-\x7E]+", " ", s).strip()
                if len(cleaned) >= 4:
                    text_chunks[f"{marker}_{idx}"] = cleaned[:600]
        except Exception:
            pass

    for m_idx, m in enumerate(re.finditer(rb"<x:xmpmeta\b.*?</x:xmpmeta>", raw_bytes, flags=re.S | re.I)):
        if m_idx >= 3:
            break
        xml_txt = m.group(0).decode("utf-8", errors="ignore")
        plain_txt = re.sub(r"<[^>]+>", " ", xml_txt)
        plain_txt = re.sub(r"\s+", " ", plain_txt).strip()
        if plain_txt:
            xmp_map[f"raw_xmp_{m_idx}"] = plain_txt[:800]

    # Full C2PA Content Credentials check (active + ingredient manifests)
    c2pa_info = {
        "present": False,
        "status": "Not embedded",
        "generator": None,
        "issuer": None,
        "digital_source": None,
        "validation_state": None,
    }
    c2pa_searchable = ""
    if c2pa is not None:
        reader = None
        try:
            reader = c2pa.Reader(mime, io.BytesIO(raw_bytes))
        except Exception:
            try:
                reader = c2pa.Reader(io.BytesIO(raw_bytes))
            except Exception:
                reader = None
        if reader is not None:
            try:
                with reader:
                    val_state = reader.get_validation_state() or "embedded"
                    store = json.loads(reader.json())
                    c2pa_info["present"] = True
                    c2pa_info["validation_state"] = val_state
                    c2pa_searchable = json.dumps(store).lower()

                    active_id = store.get("active_manifest")
                    manifests = store.get("manifests", {}) if isinstance(store, dict) else {}
                    ordered = []
                    if active_id and active_id in manifests:
                        ordered.append(manifests[active_id])
                    for k, m in manifests.items():
                        if k != active_id:
                            ordered.append(m)

                    gens, issuers, algo_sources = [], [], []
                    for m in ordered:
                        if not isinstance(m, dict):
                            continue
                        gi = m.get("claim_generator_info") or m.get("claim_generator")
                        if isinstance(gi, list):
                            for item in gi:
                                name = item.get("name") if isinstance(item, dict) else str(item)
                                if name and name not in gens:
                                    gens.append(name)
                        elif isinstance(gi, str) and gi not in gens:
                            gens.append(gi)
                        sig = m.get("signature_info") or {}
                        if isinstance(sig, dict):
                            iss = sig.get("issuer") or sig.get("common_name")
                            if iss and iss not in issuers:
                                issuers.append(str(iss))
                        for a in m.get("assertions", []):
                            if isinstance(a, dict):
                                a_str = json.dumps(a.get("data", {}))
                                for ds in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia"):
                                    if ds.lower() in a_str.lower() and ds not in algo_sources:
                                        algo_sources.append(ds)

                    c2pa_info["generator"] = gens[0] if gens else None
                    c2pa_info["issuer"] = issuers[0] if issuers else None
                    if algo_sources:
                        c2pa_info["digital_source"] = algo_sources[0]
                    elif "trainedalgorithmicmedia" in c2pa_searchable:
                        c2pa_info["digital_source"] = "trainedAlgorithmicMedia"

                    authority = c2pa_info["issuer"] or c2pa_info["generator"]
                    c2pa_info["status"] = f"Present ({val_state}) · {authority}" if authority else f"Present ({val_state})"
            except Exception:
                pass

    non_c2pa_searchable = " ".join(
        list(exif_map.values())
        + list(text_chunks.keys())
        + list(text_chunks.values())
        + list(xmp_map.values())
    ).lower()
    full_searchable = f"{non_c2pa_searchable} {c2pa_searchable}".strip()

    ai_hits = [sig for sig in AI_META_SIGNATURES if sig in full_searchable]
    has_algo_source = bool(
        c2pa_info["digital_source"]
        or any(t in full_searchable for t in ("trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia", "digitalalgorithmicmedia"))
    )
    if c2pa_info["digital_source"] and f"c2pa:{c2pa_info['digital_source']}" not in ai_hits:
        ai_hits.insert(0, f"c2pa:{c2pa_info['digital_source']}")

    prominent_source, source_channel = _detect_prominent_ai_source(
        non_c2pa_searchable, c2pa_searchable, has_algo_source, c2pa_info["present"]
    )

    cam_make = exif_map.get("Make", "").strip()
    cam_model = exif_map.get("Model", "").strip()
    if cam_make and cam_model and cam_model.lower().startswith(cam_make.lower()):
        camera = cam_model
    else:
        camera = " ".join(p for p in (cam_make, cam_model) if p)

    software = (
        exif_map.get("Software")
        or text_chunks.get("Software")
        or next((v for k, v in xmp_map.items() if k.endswith(("CreatorTool", "Credit", "Software"))), None)
    )

    provenance_is_ai = bool(prominent_source or has_algo_source or ai_hits)
    if prominent_source:
        provenance = f"AI: {prominent_source} ({source_channel})"
    elif has_algo_source:
        provenance = f"AI: C2PA / IPTC ({c2pa_info['digital_source'] or 'trainedAlgorithmicMedia'})"
    elif ai_hits:
        provenance = f"AI tag: {ai_hits[0]}"
    elif camera:
        provenance = f"Camera EXIF: {camera}"
    elif exif_map or xmp_map:
        provenance = f"Partial EXIF/XMP ({len(exif_map) + len(xmp_map)} tags)"
    else:
        provenance = "No EXIF / stripped"

    return {
        "filename": filename,
        "format": fmt,
        "dimensions": f"{pil_img.width}x{pil_img.height}",
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "provenance": provenance,
        "provenance_is_ai": provenance_is_ai,
        "prominent_source": prominent_source,
        "ai_tags_detected": ai_hits,
        "camera": camera or None,
        "software": software,
        "exif_count": len(exif_map),
        "exif": exif_map,
        "xmp": xmp_map,
        "text_chunks": text_chunks,
        "c2pa": c2pa_info,
    }


def build_case_report(meta: dict, res_dict: dict, verdict_text: str, conf_pct: int, cam_img, err_img: np.ndarray, cfg: dict) -> tuple[str, str]:
    """Generate machine-readable JSON and self-contained printable HTML forensic reports."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    payload = {
        "report_type": "Authenticity Lab Forensic Case Report",
        "generated_at_utc": ts,
        "file": {
            "filename": meta["filename"],
            "format": meta["format"],
            "dimensions": meta["dimensions"],
            "size_bytes": meta["size_bytes"],
            "sha256": meta["sha256"],
        },
        "model_assessment": {
            "verdict": verdict_text,
            "confidence_pct": conf_pct,
            "fused_ai_probability": round(float(res_dict["p_fused"]), 4),
            "classifier_ai_probability": round(float(res_dict["p_cnn"]), 4),
            "efficientnet_ai_probability": round(float(res_dict.get("p_cnn_raw", res_dict["p_cnn"])), 4),
            "siglip_vit_ai_probability": round(float(res_dict["p_sig"]), 4) if res_dict.get("p_sig") is not None else None,
            "tf_fusion_ai_probability": round(float(res_dict.get("p_tf", res_dict["p_fused"])), 4),
            "provenance_verified_boost": bool(res_dict.get("provenance_boosted", False)),
            "autoencoder_mean_error": round(float(res_dict["mean_err"]), 5),
            "autoencoder_p95_error": round(float(res_dict["p95"]), 5),
            "autoencoder_z_score": round(float(res_dict["ae_z"]), 3),
            "model_img_size": cfg.get("img_size"),
            "tf_version": cfg.get("tf_version"),
        },
        "metadata_provenance": {
            "summary": meta["provenance"],
            "prominent_source": meta.get("prominent_source"),
            "ai_tags_detected": meta["ai_tags_detected"],
            "camera": meta["camera"],
            "software": meta["software"],
            "exif": meta["exif"],
            "xmp": meta.get("xmp", {}),
            "text_chunks": meta["text_chunks"],
            "c2pa": meta["c2pa"],
        },
        "note": "Visual model outputs are probabilistic signals, not standalone proof; metadata can be stripped by social platforms or edited.",
    }
    json_str = json.dumps(payload, indent=2)

    cam_b64 = arr_to_b64_png(cam_img) if cam_img is not None else ""
    err_b64 = arr_to_b64_png(err_img)
    cam_tag = f'<img src="data:image/png;base64,{cam_b64}" alt="Grad-CAM"/>' if cam_b64 else "<p>Unavailable</p>"
    exif_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in list(meta["exif"].items())[:25]
    ) or "<tr><td colspan='2'>No EXIF tags present (stripped or not embedded).</td></tr>"

    with open(REPORT_TMPL_PATH, "r", encoding="utf-8") as f:
        tmpl = Template(f.read())
    html_str = tmpl.safe_substitute(
        filename=html.escape(meta["filename"]),
        ts=ts,
        dimensions=meta["dimensions"],
        format=meta["format"],
        size_bytes=f"{meta['size_bytes']:,}",
        sha256=meta["sha256"],
        verdict=html.escape(verdict_text),
        conf_pct=conf_pct,
        cnn_pct=f"{res_dict['p_cnn']*100:.0f}",
        ae_err=f"{res_dict['mean_err']:.4f}",
        cam_tag=cam_tag,
        err_b64=err_b64,
        provenance=html.escape(meta["provenance"]),
        c2pa_status=html.escape(meta["c2pa"]["status"]),
        exif_rows=exif_rows,
        note=html.escape(payload["note"]),
    )
    return json_str, html_str


# --------------------------------------------------------------------------- floating top taskbar
with st.container(key="floating_taskbar", horizontal=True, wrap=False, vertical_alignment="center", horizontal_alignment="distribute"):
    st.markdown('<span class="taskbar-logo">Authenticity Lab</span>', unsafe_allow_html=True, width="content")
    with st.container(key="theme_toggle_wrap", width="content"):
        toggled = st.toggle("Theme", value=st.session_state.dark, key="theme_switch", label_visibility="collapsed")
        if toggled != st.session_state.dark:
            st.session_state.dark = toggled
            st.rerun()

if os.path.exists(JS_PATH):
    with open(JS_PATH, "r", encoding="utf-8") as f:
        components.html(f"<script>\n{f.read()}\n</script>", height=0)


# --------------------------------------------------------------------------- main glass panel
try:
    res = load_resources()
except Exception as exc:  # missing files, version mismatch
    st.error(
        f"The models could not be loaded from the `{MODEL_DIR}` folder. Put clf.keras, ae.keras, fusion.joblib and config.json "
        f"there (they come from the notebook's models.zip), and use the same TensorFlow version as the notebook.\n\nDetails: {exc}"
    )
    st.stop()

cfg = res[0]
SIZE, LO, HI = cfg["img_size"], cfg["threshold_low"], cfg["threshold_high"]

with st.sidebar:
    st.header("Your photo")
    source = st.radio(
        "Input source",
        ["Upload", "Camera"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_source",
    )
    if source == "Upload":
        upload = st.file_uploader("Choose a face photo", type=["jpg", "jpeg", "png", "webp"])
    elif back_camera_input is not None:
        upload = back_camera_input(height=260, width=260, key="back_cam")
    else:
        upload = st.camera_input("Take a face photo")

pil = Image.open(upload) if upload else None

with st.container(key="main_glass"):
    st.markdown(
        """
<p class="lab-eyebrow">AI FACE FORENSICS</p>
<h1 class="lab-title">Authenticity Lab</h1>
<p class="lab-sub">Check whether a face photo is a real photograph or AI-generated. Three models vote: a fine-tuned image classifier, an autoencoder that has only seen real faces, and a small model that combines both.</p>
""",
        unsafe_allow_html=True,
    )

    tab_an, tab_rb = st.tabs(["Analyze", "Robustness"])

    # ----------------------------------------------------------------------- analyze
    with tab_an:
        if pil is None:
            st.markdown(
                '<div class="info-banner">Choose a photo in the sidebar to see the verdict, a map of the regions that raised suspicion, '
                "and how well the autoencoder could rebuild the image.</div>",
                unsafe_allow_html=True,
            )
        else:
            upload_name = getattr(upload, "name", "camera_photo.png")
            meta = inspect_metadata(upload.getvalue(), pil, upload_name)
            img = to_model_input(pil, SIZE)
            r = analyze(img, res, pil_img=pil, meta=meta)
            verdict_text, is_fake = verdict_for(r["p_fused"], LO, HI)
            tone_cls = "forensic-fake" if is_fake else "forensic-real"
            conf_pct = int(round((r["p_fused"] if is_fake else (1.0 - r["p_fused"])) * 100))

            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(
                f'<div class="forensic-card {tone_cls} card-d0">'
                f'<div class="forensic-val">{verdict_text}</div>'
                f'<div class="forensic-lbl">Verdict</div></div>',
                unsafe_allow_html=True,
            )
            c2.markdown(
                f'<div class="forensic-card {tone_cls} card-d1">'
                f'<div class="forensic-val count-up" style="--pct:{conf_pct};"></div>'
                f'<div class="forensic-lbl">Confidence</div></div>',
                unsafe_allow_html=True,
            )
            c3.markdown(
                f'<div class="forensic-card {tone_cls} card-d2">'
                f'<div class="forensic-val">{r["p_cnn"]*100:.0f}%</div>'
                f'<div class="forensic-lbl">Classifier score</div></div>',
                unsafe_allow_html=True,
            )
            c4.markdown(
                f'<div class="forensic-card {tone_cls} card-d3">'
                f'<div class="forensic-val">{r["mean_err"]:.4f}</div>'
                f'<div class="forensic-lbl">Autoencoder error</div></div>',
                unsafe_allow_html=True,
            )

            with st.container(key="heatmap_slider_card"):
                alpha = st.slider("Heatmap strength", 0.0, 1.0, 0.45, 0.05)
            try:
                cam = gradcam(img, res[4], res[5], SIZE)
                cam_img = overlay(img, cam, alpha)
            except Exception as exc:
                cam_img = None
                st.info(f"Grad-CAM is not available for this model ({exc}).")
            errmap = np.clip(r["err"] / (np.percentile(r["err"], 99) + 1e-8), 0, 1)
            err_img = overlay(img, errmap, alpha)

            col_cam, col_rec = st.columns(2)
            if cam_img is not None:
                col_cam.markdown(
                    f'<div class="img-frame frame-d0"><img src="data:image/png;base64,{arr_to_b64_png(cam_img, size=384)}" alt="Grad-CAM heatmap"/></div>',
                    unsafe_allow_html=True,
                )
            col_rec.markdown(
                f'<div class="img-frame frame-d1"><img src="data:image/png;base64,{arr_to_b64_png(err_img, size=384)}" alt="Autoencoder error map"/></div>',
                unsafe_allow_html=True,
            )

            prov_html = (
                f'<span class="meta-flag-ai">{html.escape(meta["provenance"])}</span>'
                if meta.get("provenance_is_ai") or meta["ai_tags_detected"]
                else html.escape(meta["provenance"])
            )
            exif_summary = (
                html.escape(meta["camera"] or meta["software"] or f'{meta["exif_count"]} tags')
                if (meta["camera"] or meta["software"] or meta["exif_count"])
                else "Stripped / none"
            )
            st.markdown(
                f"""
<div class="meta-strip">
  <div class="meta-grid">
    <div><div class="meta-item-lbl">Metadata Provenance</div><div class="meta-item-val">{prov_html}</div></div>
    <div><div class="meta-item-lbl">EXIF / Camera</div><div class="meta-item-val">{exif_summary}</div></div>
    <div><div class="meta-item-lbl">C2PA Credentials</div><div class="meta-item-val">{html.escape(meta['c2pa']['status'])}</div></div>
    <div><div class="meta-item-lbl">SHA-256</div><div class="meta-item-val">{meta['sha256'][:16]}&hellip;</div></div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            report_json, report_html = build_case_report(meta, r, verdict_text, conf_pct, cam_img, err_img, cfg)
            stem = os.path.splitext(upload_name)[0]
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Case Report (HTML)",
                data=report_html,
                file_name=f"{stem}_forensic_report.html",
                mime="text/html",
            )
            dl2.download_button(
                "Download Findings (JSON)",
                data=report_json,
                file_name=f"{stem}_forensic_report.json",
                mime="application/json",
            )

    # ----------------------------------------------------------------------- robustness
    with tab_rb:
        st.write(
            "Photos shared online get compressed and resized. Change the photo below and see whether the verdict holds."
        )
        if pil is None:
            st.markdown(
                '<div class="info-banner">Choose a photo in the sidebar first.</div>',
                unsafe_allow_html=True,
            )
        else:
            q = st.slider("JPEG quality (lower means more compression)", 10, 95, 60, 5)
            sigma = st.slider("Added noise", 0, 25, 0, 1)
            base_img, base_r = rescore_variant(pil, SIZE, res)
            var_img, var_r = rescore_variant(pil, SIZE, res, jpeg_quality=q, noise_sigma=sigma)
            t0, _ = verdict_for(base_r["p_fused"], LO, HI)
            t1, _ = verdict_for(var_r["p_fused"], LO, HI)
            x1, x2 = st.columns(2)
            x1.image(base_img, caption="Original", width="stretch")
            x2.image(var_img, caption=f"JPEG {q}, noise {sigma}", width="stretch")
            table = pd.DataFrame(
                {
                    "Original": [f"{base_r['p_fused']*100:.0f}%", f"{base_r['p_cnn']*100:.0f}%", t0],
                    "Changed": [f"{var_r['p_fused']*100:.0f}%", f"{var_r['p_cnn']*100:.0f}%", t1],
                },
                index=["Combined chance of AI-generated", "Classifier alone", "Verdict"],
            )
            st.table(table)
            if t0 != t1:
                st.warning("The verdict changed after this edit, so a single score should not be trusted on its own.")
