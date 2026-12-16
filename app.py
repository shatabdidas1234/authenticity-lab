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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "models")
BG_DARK_PATH = os.path.join(BASE_DIR, "assets", "bg_dark.jpg")
BG_LIGHT_PATH = os.path.join(BASE_DIR, "assets", "bg_light.jpg")
CSS_PATH = os.path.join(BASE_DIR, "styles.css")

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
@st.cache_resource(show_spinner="Loading models...")
def load_resources():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    clf = tf.keras.models.load_model(os.path.join(MODEL_DIR, "clf.keras"), compile=False)
    ae = tf.keras.models.load_model(os.path.join(MODEL_DIR, "ae.keras"), compile=False)
    fusion = joblib.load(os.path.join(MODEL_DIR, "fusion.joblib"))
    base = next(l for l in clf.layers if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower())
    head = clf.get_layer("head")
    feat_model = tf.keras.Model(base.input, [base.get_layer("top_conv").output, base.output])
    return cfg, clf, ae, fusion, feat_model, head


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


def analyze(img, res):
    cfg, clf, ae, fusion, feat_model, head = res
    x = img[None].astype("float32")
    logit = float(clf(x, training=False).numpy()[0, 0])
    rec = ae(x, training=False).numpy()[0]
    err = np.abs(img / 255.0 - rec).mean(-1)
    mean_err, p95 = float(err.mean()), float(np.percentile(err, 95))
    feats = np.array([[logit, mean_err, p95]])
    out = dict(
        logit=logit, p_cnn=float(sigmoid(logit)), mean_err=mean_err, p95=p95, feats=feats,
        p_fused=float(fusion.predict_proba(feats)[0, 1]), rec=rec, err=err,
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
    return arr, analyze(arr, res)


AI_META_SIGNATURES = (
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "midjourney",
    "dall-e",
    "dall·e",
    "adobe firefly",
    "firefly",
    "imagen",
    "invokeai",
    "novelai",
    "leonardo",
    "trainedalgorithmicmedia",
    "ai generated",
    "ai-generated",
)


def inspect_metadata(raw_bytes: bytes, pil_img: Image.Image, filename: str) -> dict:
    """Inspect EXIF, PNG/XMP text chunks, and C2PA Content Credentials."""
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
            exif_map[str(name)] = str(val)[:200]
    except Exception:
        pass

    text_chunks = {}
    for k, v in (pil_img.info or {}).items():
        if isinstance(v, (str, int, float)):
            text_chunks[str(k)] = str(v)[:300]
        elif isinstance(v, bytes):
            try:
                decoded = v.decode("utf-8", errors="ignore")
                if decoded.strip():
                    text_chunks[str(k)] = decoded[:300]
            except Exception:
                pass

    # Scan combined metadata text for known AI generator tags
    searchable = " ".join(
        list(exif_map.values())
        + list(text_chunks.keys())
        + list(text_chunks.values())
    ).lower()
    ai_hits = [sig for sig in AI_META_SIGNATURES if sig in searchable]

    # C2PA Content Credentials check
    c2pa_info = {"present": False, "status": "Not embedded", "generator": None, "digital_source": None}
    if c2pa is not None:
        try:
            with c2pa.Reader(mime, io.BytesIO(raw_bytes)) as reader:
                manifest = reader.get_active_manifest()
                val_state = reader.get_validation_state()
                c2pa_info["present"] = True
                c2pa_info["status"] = f"Present ({val_state})"
                if isinstance(manifest, dict):
                    gen = manifest.get("claim_generator_info") or manifest.get("claim_generator")
                    if isinstance(gen, list) and gen:
                        c2pa_info["generator"] = gen[0].get("name") if isinstance(gen[0], dict) else str(gen[0])
                    elif isinstance(gen, str):
                        c2pa_info["generator"] = gen
                    actions = []
                    for a in manifest.get("assertions", []):
                        if isinstance(a, dict) and "actions" in str(a.get("label", "")):
                            actions.append(json.dumps(a.get("data", {})))
                    joined_actions = " ".join(actions).lower()
                    if "trainedalgorithmicmedia" in joined_actions:
                        c2pa_info["digital_source"] = "trainedAlgorithmicMedia"
                        if "c2pa:trainedAlgorithmicMedia" not in ai_hits:
                            ai_hits.append("c2pa:trainedAlgorithmicMedia")
        except Exception:
            pass

    cam_make = exif_map.get("Make", "").strip()
    cam_model = exif_map.get("Model", "").strip()
    camera = " ".join(p for p in (cam_make, cam_model) if p)

    if c2pa_info["present"] and c2pa_info["digital_source"] == "trainedAlgorithmicMedia":
        provenance = "C2PA AI-generated manifest"
    elif ai_hits:
        provenance = f"AI tag: {ai_hits[0]}"
    elif camera:
        provenance = f"Camera EXIF: {camera}"
    elif exif_map:
        provenance = f"Partial EXIF ({len(exif_map)} tags)"
    else:
        provenance = "No EXIF / stripped"

    return {
        "filename": filename,
        "format": fmt,
        "dimensions": f"{pil_img.width}x{pil_img.height}",
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "provenance": provenance,
        "ai_tags_detected": ai_hits,
        "camera": camera or None,
        "software": exif_map.get("Software") or text_chunks.get("Software"),
        "exif_count": len(exif_map),
        "exif": exif_map,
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
            "autoencoder_mean_error": round(float(res_dict["mean_err"]), 5),
            "autoencoder_p95_error": round(float(res_dict["p95"]), 5),
            "autoencoder_z_score": round(float(res_dict["ae_z"]), 3),
            "model_img_size": cfg.get("img_size"),
            "tf_version": cfg.get("tf_version"),
        },
        "metadata_provenance": {
            "summary": meta["provenance"],
            "ai_tags_detected": meta["ai_tags_detected"],
            "camera": meta["camera"],
            "software": meta["software"],
            "exif": meta["exif"],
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

    html_str = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Authenticity Lab Report - {html.escape(meta['filename'])}</title>
<style>
  body {{ font-family: Inter, Segoe UI, sans-serif; background:#050a19; color:#f8fafc; margin:0; padding:32px; }}
  .wrap {{ max-width:900px; margin:0 auto; background:#0b1428; border:1px solid rgba(255,255,255,0.2); border-radius:20px; padding:28px; }}
  h1 {{ margin:0 0 4px 0; font-size:26px; }}
  .eyebrow {{ color:#06b6d4; font-family:monospace; font-size:12px; letter-spacing:0.18em; text-transform:uppercase; }}
  .meta {{ color:#cbd5e1; font-size:13px; margin-bottom:20px; font-family:monospace; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:22px; }}
  .card {{ background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.2); border-radius:14px; padding:14px; }}
  .val {{ font-family:monospace; font-size:20px; font-weight:700; }}
  .lbl {{ font-size:11px; letter-spacing:0.12em; text-transform:uppercase; color:#94a3b8; margin-top:6px; }}
  .imgs {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:22px; }}
  .imgs div {{ background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.18); border-radius:14px; padding:14px; text-align:center; }}
  .imgs img {{ width:240px; border-radius:12px; border:1px solid rgba(255,255,255,0.45); }}
  table {{ width:100%; border-collapse:collapse; font-family:monospace; font-size:12px; margin-top:8px; }}
  td {{ border-bottom:1px solid rgba(255,255,255,0.12); padding:6px 8px; vertical-align:top; }}
  .note {{ margin-top:18px; font-size:12px; color:#94a3b8; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Authenticity Lab &middot; Forensic Case Report</div>
  <h1>{html.escape(meta['filename'])}</h1>
  <div class="meta">Generated: {ts} &middot; {meta['dimensions']} ({meta['format']}, {meta['size_bytes']:,} bytes)<br/>SHA-256: {meta['sha256']}</div>
  <div class="cards">
    <div class="card"><div class="val">{html.escape(verdict_text)}</div><div class="lbl">Verdict</div></div>
    <div class="card"><div class="val">{conf_pct}%</div><div class="lbl">Confidence</div></div>
    <div class="card"><div class="val">{res_dict['p_cnn']*100:.0f}%</div><div class="lbl">Classifier Score</div></div>
    <div class="card"><div class="val">{res_dict['mean_err']:.4f}</div><div class="lbl">Autoencoder Error</div></div>
  </div>
  <div class="imgs">
    <div>{cam_tag}<div class="lbl">Grad-CAM Attention</div></div>
    <div><img src="data:image/png;base64,{err_b64}" alt="AE Error"/><div class="lbl">Autoencoder Error Map</div></div>
  </div>
  <h3>Metadata &amp; Provenance</h3>
  <div class="meta">Summary: {html.escape(meta['provenance'])} &middot; C2PA: {html.escape(meta['c2pa']['status'])}</div>
  <table>{exif_rows}</table>
  <p class="note">{html.escape(payload['note'])}</p>
</div>
</body>
</html>"""
    return json_str, html_str


# --------------------------------------------------------------------------- floating top taskbar
with st.container(key="floating_taskbar", horizontal=True, wrap=False, vertical_alignment="center", horizontal_alignment="distribute"):
    st.markdown('<span class="taskbar-logo">Authenticity Lab</span>', unsafe_allow_html=True, width="content")
    with st.container(key="theme_toggle_wrap", width="content"):
        toggled = st.toggle("Theme", value=st.session_state.dark, key="theme_switch", label_visibility="collapsed")
        if toggled != st.session_state.dark:
            st.session_state.dark = toggled
            st.rerun()

components.html(
    """
<script>
(function() {
  const doc = window.parent.document;
  const win = window.parent;
  function updateScroll() {
    const bar = doc.querySelector('.st-key-floating_taskbar');
    if (!bar) return;
    const scroller = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('[data-testid="stAppViewContainer"]');
    const y = Math.max(win.scrollY || 0, doc.documentElement.scrollTop || 0, scroller ? scroller.scrollTop : 0);
    bar.classList.toggle('scrolled', y > 20);
  }
  win.addEventListener('scroll', updateScroll, { passive: true });
  const scroller = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('[data-testid="stAppViewContainer"]');
  if (scroller) scroller.addEventListener('scroll', updateScroll, { passive: true });
  updateScroll();
})();
</script>
""",
    height=0,
)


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
            img = to_model_input(pil, SIZE)
            r = analyze(img, res)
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

            meta = inspect_metadata(upload.getvalue(), pil, upload.name)
            prov_html = (
                f'<span class="meta-flag-ai">{html.escape(meta["provenance"])}</span>'
                if meta["ai_tags_detected"]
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
            stem = os.path.splitext(upload.name)[0]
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
