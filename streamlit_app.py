import os
import sys
import time
import json
import platform
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


# =============================
# CONFIG
# =============================
TEXT = {
    "tr": {
        "page_title": "Melanoma Ön Tarama (AI)", "language": "Dil / Language", "settings": "Ayarlar",
        "threshold": "Eşik (melanoma için)", "melanoma_index": "Softmax (2 sınıf) için Melanoma indeksi (0/1)",
        "show_gradcam": "Grad-CAM göster", "heatmap_alpha": "Isı haritası yoğunluğu (alfa)", "heatmap_cmap": "Isı haritası renk paleti",
        "debug": "Hata ayıklama (ayrıntılı)", "sidebar_note": "Not: Normalizasyon kaldırıldı (girdi 0..255). Grad-CAM hedefi: tahmin edilen sınıf.",
        "disclaimer": "Bu araç tıbbi teşhis yerine geçmez. Şüphede dermatoloğa başvurun.", "upload": "Cilt lezyonu fotoğrafı yükleyin (JPG/PNG)",
        "model_load_error": "❌ Çıkarım SavedModel'i yüklenemedi: {error}", "load_failure": "Hata ayıklama (yükleme hatası)",
        "upload_prompt": "Bir görsel yüklediğinizde tahmin gösterilecektir.", "no_image": "Hata ayıklama (henüz görsel yok)",
        "image_error": "❌ Görsel okunamadı: {error}", "uploaded_image": "Yüklenen görüntü", "result": "Sonuç",
        "prediction_mel": "**Tahmin:** <span class='bad'>MELANOMA (Riskli)</span>", "prediction_ben": "**Tahmin:** <span class='ok'>BENIGN (Daha düşük risk)</span>",
        "mel_prob": "Melanoma olasılığı", "ben_prob": "Benign olasılığı", "timing": "Çıkarım süresi: {ms:.1f} ms | Eşik: {threshold:.2f}",
        "screening_note": "⚠️ Ön tarama amaçlıdır; teşhis değildir.", "gradcam_title": "Grad-CAM (Tahmin edilen sınıf + gerçek ısı haritası)",
        "overlay_caption": "Birleşik ısı haritası | özellik={feature} | hedef={target}", "raw_caption": "Ham ısı haritası ({cmap})",
        "gradcam_error": "Grad-CAM üretilemedi: {error}", "debug_details": "Hata ayıklama (ayrıntılı)", "download_debug": "Hata ayıklama JSON'unu indir",
    },
    "en": {
        "page_title": "Melanoma Screening (AI)", "language": "Language / Dil", "settings": "Settings",
        "threshold": "Threshold (for melanoma)", "melanoma_index": "Melanoma index for softmax (2 classes) (0/1)",
        "show_gradcam": "Show Grad-CAM", "heatmap_alpha": "Heatmap intensity (alpha)", "heatmap_cmap": "Heatmap color map",
        "debug": "Debug (detailed)", "sidebar_note": "Note: Normalization is disabled (input 0..255). Grad-CAM target: predicted class.",
        "disclaimer": "This tool is not a substitute for medical diagnosis. If concerned, consult a dermatologist.", "upload": "Upload a skin lesion photo (JPG/PNG)",
        "model_load_error": "❌ Inference SavedModel could not be loaded: {error}", "load_failure": "Debug (load failure)",
        "upload_prompt": "A prediction will appear after you upload an image.", "no_image": "Debug (no image yet)",
        "image_error": "❌ The image could not be read: {error}", "uploaded_image": "Uploaded image", "result": "Result",
        "prediction_mel": "**Prediction:** <span class='bad'>MELANOMA (Higher risk)</span>", "prediction_ben": "**Prediction:** <span class='ok'>BENIGN (Lower risk)</span>",
        "mel_prob": "Melanoma probability", "ben_prob": "Benign probability", "timing": "Inference time: {ms:.1f} ms | Threshold: {threshold:.2f}",
        "screening_note": "⚠️ For screening purposes only; not a diagnosis.", "gradcam_title": "Grad-CAM (Predicted class + actual heatmap)",
        "overlay_caption": "Overlay heatmap | feature={feature} | target={target}", "raw_caption": "Raw heatmap ({cmap})",
        "gradcam_error": "Grad-CAM could not be generated: {error}", "debug_details": "Debug (detailed)", "download_debug": "Download debug JSON",
    },
}
if "language" not in st.session_state:
    st.session_state.language = "tr"
st.set_page_config(page_title=TEXT[st.session_state.language]["page_title"], layout="centered")

APP_DIR = Path(__file__).resolve().parent

INFER_SAVEDMODEL_DIR = os.getenv("INFER_SAVEDMODEL_DIR", str(APP_DIR / "best_model_infer_savedmodel"))
KERAS_MODEL_PATH = os.getenv("KERAS_MODEL_PATH", str(APP_DIR / "best_model_infer.keras"))

IMG_SIZE = (224, 224)
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.35"))
DEFAULT_MELANOMA_INDEX = int(os.getenv("MELANOMA_INDEX", "1"))  # only meaningful if output is (1,2)

PREFERRED_KEYS = [
    "prob", "probs", "probabilities",
    "pred", "preds", "predictions",
    "output", "outputs",
    "logit", "logits",
    "scores", "score"
]

st.markdown(
    """
    <style>
    .small-note { opacity: 0.85; font-size: 0.92rem; }
    .ok { color: #3ddc97; font-weight: 700; }
    .bad { color: #ff5c5c; font-weight: 800; }
    code { font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True
)

# =============================
# SIDEBAR
# =============================
with st.sidebar:
    language = st.selectbox(TEXT[st.session_state.language]["language"], ["tr", "en"], format_func=lambda code: {"tr": "Türkçe", "en": "English"}[code], key="language")
    t = TEXT[language]
    st.header(t["settings"])
    threshold = st.slider(t["threshold"], 0.05, 0.95, float(DEFAULT_THRESHOLD), 0.01)

    # Bu index sadece (1,2) softmax output varsa anlamlı.
    melanoma_index = st.selectbox(
        t["melanoma_index"],
        options=[0, 1],
        index=DEFAULT_MELANOMA_INDEX
    )

    use_gradcam = st.checkbox(t["show_gradcam"], value=True)
    gradcam_alpha = st.slider(t["heatmap_alpha"], 0.05, 0.90, 0.45, 0.05)
    cmap_name = st.selectbox(t["heatmap_cmap"], ["turbo", "jet", "inferno", "magma", "viridis"], index=0)

    debug = st.checkbox(t["debug"], value=True)

    st.caption(t["sidebar_note"])


# =============================
# HELPERS
# =============================
def safe_str(x) -> str:
    try:
        return str(x)
    except Exception:
        return repr(x)

def file_info(path: str) -> dict:
    ap = os.path.abspath(path)
    p = Path(ap)
    info = {"path": path, "abs": ap, "exists": p.exists(), "is_dir": p.is_dir(), "is_file": p.is_file()}
    if p.exists():
        try:
            stt = p.stat()
            info.update({
                "size_bytes": stt.st_size,
                "mtime_local": datetime.fromtimestamp(stt.st_mtime).isoformat(sep=" ", timespec="seconds"),
            })
        except Exception as e:
            info["stat_error"] = safe_str(e)
    return info

def get_versions_debug() -> dict:
    return {
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "app_dir": safe_str(APP_DIR),
        "tf_version": getattr(tf, "__version__", None),
        "streamlit_version": getattr(st, "__version__", None),
        "numpy_version": getattr(np, "__version__", None),
        "pillow_version": getattr(Image, "__version__", None),
    }

def pil_to_model_input(img: Image.Image) -> np.ndarray:
    """NO NORMALIZE: 0..255 float32"""
    img = img.convert("RGB").resize(IMG_SIZE)
    x = np.array(img).astype(np.float32)
    return np.expand_dims(x, axis=0)

# =============================
# INFERENCE (SavedModel)
# =============================
def pick_output_tensor(out: Dict[str, Any]) -> Tuple[Optional[str], Any]:
    keys = list(out.keys())
    for pk in PREFERRED_KEYS:
        for k in keys:
            if pk.lower() in k.lower():
                return k, out[k]
    if keys:
        return keys[0], out[keys[0]]
    return None, None

def sigmoid(z: float) -> float:
    if z >= 0:
        ez = np.exp(-z)
        return float(1.0 / (1.0 + ez))
    else:
        ez = np.exp(z)
        return float(ez / (1.0 + ez))

def to_probs_from_raw(arr: np.ndarray, melanoma_index: int) -> Tuple[float, float, Dict[str, Any]]:
    dbg: Dict[str, Any] = {"raw_shape": safe_str(arr.shape)}
    if arr.size == 0:
        return 0.0, 1.0, {**dbg, "parse": "empty"}

    # 2-class softmax/logits
    if arr.ndim == 2 and arr.shape == (1, 2):
        a0, a1 = float(arr[0, 0]), float(arr[0, 1])
        looks_like_probs = (0 <= a0 <= 1) and (0 <= a1 <= 1) and abs((a0 + a1) - 1.0) < 1e-2
        if not looks_like_probs:
            ex = np.exp(arr[0] - np.max(arr[0]))
            sm = ex / np.sum(ex)
            a0, a1 = float(sm[0]), float(sm[1])
            dbg["parse"] = "softmax_from_logits"
        else:
            dbg["parse"] = "softmax"

        mel = a1 if melanoma_index == 1 else a0
        ben = a0 if melanoma_index == 1 else a1
        return mel, ben, dbg

    # sigmoid prob or logit
    p = float(arr.reshape(-1)[0])
    if p < 0.0 or p > 1.0:
        p = sigmoid(p)
        dbg["parse"] = "sigmoid_from_logit"
    else:
        dbg["parse"] = "sigmoid_prob"
    return p, 1.0 - p, dbg

@st.cache_resource(show_spinner=True)
def load_infer_fn(savedmodel_dir: str):
    obj = tf.saved_model.load(savedmodel_dir)
    infer = obj.signatures["serving_default"]
    return obj, infer

def infer_savedmodel(infer_fn, x: np.ndarray, melanoma_index: int) -> Tuple[float, float, Dict[str, Any]]:
    out = infer_fn(tf.constant(x))
    key, tensor = pick_output_tensor(out)
    arr = tensor.numpy() if tensor is not None else np.array([])
    mel, ben, parse_dbg = to_probs_from_raw(arr, melanoma_index=melanoma_index)
    dbg = {
        "signature_output_keys": list(out.keys()),
        "picked_output_key": key,
        "tensor_shape": safe_str(getattr(tensor, "shape", None)),
        "tensor_sample": safe_str(arr.reshape(-1)[:8]) if arr.size else None,
        **parse_dbg,
    }
    return mel, ben, dbg

# =============================
# GRAD-CAM (robust layer pick + real heatmap)
# =============================
@st.cache_resource(show_spinner=False)
def load_keras_model(path: str):
    return tf.keras.models.load_model(path, compile=False)

def _is_4d(shape) -> bool:
    try:
        if isinstance(shape, list) and shape:
            shape = shape[0]
        return isinstance(shape, tuple) and len(shape) == 4
    except Exception:
        return False

@st.cache_resource(show_spinner=False)
def build_grad_model_auto(model_path: str):
    """
    Picks a top-level 4D layer (connected to model.output) and builds a grad_model:
      outputs -> [feature_map, preds]
    """
    model = tf.keras.models.load_model(model_path, compile=False)

    candidates = []
    for layer in reversed(model.layers):
        try:
            shp = getattr(layer, "output_shape", None)
        except Exception:
            shp = None
        if _is_4d(shp):
            candidates.append(layer)

    fallback = []
    for layer in reversed(model.layers):
        name = layer.name.lower()
        if "mobilenet" in name or "efficientnet" in name or "backbone" in name:
            fallback.append(layer)

    tried = []
    for layer in candidates + fallback:
        try:
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[layer.output, model.output],
                name="gradcam_model_auto"
            )
            dbg = {
                "feature_layer": layer.name,
                "feature_layer_class": layer.__class__.__name__,
                "model_layers": [l.name for l in model.layers],
            }
            return model, grad_model, dbg
        except Exception as e:
            tried.append({"layer": layer.name, "err": safe_str(e)})

    raise ValueError("Uygun (connected) feature layer bulunamadı. Tried: " + safe_str(tried[:10]))

def make_gradcam_heatmap(grad_model: tf.keras.Model, img_tensor: tf.Tensor):
    """
    Target = predicted class.
    - If preds is (1,2): class_idx = argmax
    - Else: use preds[:,0]
    """
    with tf.GradientTape() as tape:
        feature_map, preds = grad_model(img_tensor, training=False)

        # IMPORTANT: ensure feature_map is watched -> avoids grads=None
        tape.watch(feature_map)

        if preds.shape.rank == 2 and preds.shape[-1] == 2:
            class_idx = tf.argmax(preds[0])
            class_channel = preds[:, class_idx]
            cam_target = f"predicted_class_{int(class_idx.numpy())}"
        else:
            class_channel = preds[:, 0]
            cam_target = "predicted_score(preds[:,0])"

    grads = tape.gradient(class_channel, feature_map)
    if grads is None:
        raise ValueError("Gradient hesaplanamadı (grads=None). Feature layer seçimi output'a etki etmiyor olabilir.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    fm = feature_map[0]  # (H,W,C)
    heatmap = tf.reduce_sum(fm * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), {"cam_target": cam_target, "pred_shape": safe_str(getattr(preds, "shape", None))}

def heatmap_to_colormap_image(heatmap: np.ndarray, cmap_name: str = "turbo") -> Image.Image:
    import matplotlib.cm as cm
    heatmap = np.clip(heatmap, 0.0, 1.0)
    colored = cm.get_cmap(cmap_name)(heatmap)[:, :, :3]  # RGB 0..1
    colored = (colored * 255).astype(np.uint8)
    return Image.fromarray(colored)

def overlay_heatmap_on_image_colormap(
    pil_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    cmap_name: str = "turbo",
) -> Image.Image:
    heat_img = heatmap_to_colormap_image(heatmap, cmap_name=cmap_name).resize(pil_img.size, resample=Image.BILINEAR)

    base = pil_img.convert("RGB")
    base_np = np.array(base).astype(np.float32)
    heat_np = np.array(heat_img).astype(np.float32)

    out = (1.0 - alpha) * base_np + alpha * heat_np
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


# =============================
# UI
# =============================
st.title(t["page_title"])
st.caption(t["disclaimer"])

# Load inference SavedModel
infer_ok = False
infer_fn = None
infer_err = None
try:
    _, infer_fn = load_infer_fn(INFER_SAVEDMODEL_DIR)
    infer_ok = True
except Exception as e:
    infer_err = safe_str(e)

up = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"])

if not infer_ok:
    st.error(t["model_load_error"].format(error=infer_err))
    if debug:
        with st.expander(t["load_failure"], expanded=True):
            st.json({
                "versions": get_versions_debug(),
                "infer_savedmodel_dir": file_info(INFER_SAVEDMODEL_DIR),
                "saved_model_pb": file_info(os.path.join(INFER_SAVEDMODEL_DIR, "saved_model.pb")),
                "traceback": traceback.format_exc(),
            })
    st.stop()

if up is None:
    st.info(t["upload_prompt"])
    if debug:
        with st.expander(t["no_image"], expanded=False):
            st.json({
                "versions": get_versions_debug(),
                "infer_savedmodel_dir": file_info(INFER_SAVEDMODEL_DIR),
                "keras_model_path": file_info(KERAS_MODEL_PATH),
                "signature_inputs": safe_str(list(infer_fn.structured_input_signature)),
                "signature_outputs": safe_str(infer_fn.structured_outputs),
            })
    st.stop()

# Load image
try:
    pil_img = Image.open(up)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
except Exception as e:
    st.error(t["image_error"].format(error=e))
    if debug:
        st.text(traceback.format_exc())
    st.stop()

st.markdown(f"## {t['uploaded_image']}")
st.image(pil_img, width=900)

# Inference
x = pil_to_model_input(pil_img)
t0 = time.time()
mel_prob, ben_prob, infer_dbg = infer_savedmodel(infer_fn, x, melanoma_index=int(melanoma_index))
dt_ms = (time.time() - t0) * 1000.0

pred_is_mel = mel_prob >= float(threshold)

st.markdown(f"## {t['result']}")
if pred_is_mel:
    st.markdown(t["prediction_mel"], unsafe_allow_html=True)
else:
    st.markdown(t["prediction_ben"], unsafe_allow_html=True)

c1, c2 = st.columns(2)
c1.metric(t["mel_prob"], f"{mel_prob:.2%}")
c2.metric(t["ben_prob"], f"{ben_prob:.2%}")
st.caption(t["timing"].format(ms=dt_ms, threshold=threshold))
st.markdown(f"<div class='small-note'>{t['screening_note']}</div>", unsafe_allow_html=True)

# Grad-CAM
gradcam_dbg = None
if use_gradcam:
    st.markdown(f"## {t['gradcam_title']}")
    try:
        _, grad_model, build_dbg = build_grad_model_auto(KERAS_MODEL_PATH)

        x_cam = tf.constant(pil_to_model_input(pil_img))  # 0..255 float32
        heatmap, cam_dbg = make_gradcam_heatmap(grad_model, x_cam)

        overlay = overlay_heatmap_on_image_colormap(
            pil_img,
            heatmap,
            alpha=float(gradcam_alpha),
            cmap_name=cmap_name
        )

        # overlay + raw heatmap
        st.image(overlay, caption=t["overlay_caption"].format(feature=build_dbg["feature_layer"], target=cam_dbg["cam_target"]), width=900)

        raw_hm = heatmap_to_colormap_image(heatmap, cmap_name=cmap_name).resize(pil_img.size, resample=Image.BILINEAR)
        st.image(raw_hm, caption=t["raw_caption"].format(cmap=cmap_name), width=900)

        gradcam_dbg = {
            "build_dbg": build_dbg,
            "cam_dbg": cam_dbg,
            "heatmap_min": float(np.min(heatmap)),
            "heatmap_max": float(np.max(heatmap)),
            "alpha": float(gradcam_alpha),
            "cmap": cmap_name,
        }

    except Exception as e:
        st.error(t["gradcam_error"].format(error=e))
        if debug:
            st.text(traceback.format_exc())
        gradcam_dbg = {"error": safe_str(e), "traceback": traceback.format_exc() if debug else None}

# Debug
if debug:
    debug_dump = {
        "versions": get_versions_debug(),
        "paths": {
            "infer_savedmodel_dir": file_info(INFER_SAVEDMODEL_DIR),
            "keras_model_path": file_info(KERAS_MODEL_PATH),
        },
        "settings": {
            "threshold": float(threshold),
            "melanoma_index": int(melanoma_index),
            "use_gradcam": bool(use_gradcam),
            "gradcam_alpha": float(gradcam_alpha),
            "cmap": cmap_name,
            "gradcam_target": "predicted_class",
        },
        "inference": {
            "infer_dbg": infer_dbg,
            "mel_prob": float(mel_prob),
            "ben_prob": float(ben_prob),
            "dt_ms": float(dt_ms),
        },
        "gradcam": gradcam_dbg,
        "signature": {
            "structured_input_signature": safe_str(infer_fn.structured_input_signature),
            "structured_outputs": safe_str(infer_fn.structured_outputs),
        }
    }

    st.markdown("---")
    with st.expander(t["debug_details"], expanded=False):
        st.json(debug_dump)
        st.download_button(
            t["download_debug"],
            data=json.dumps(debug_dump, ensure_ascii=False, indent=2),
            file_name="debug.json",
            mime="application/json"
        )
