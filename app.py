"""
DermSeg — Streamlit demo for FCT + ResNet-50 skin lesion segmentation.

Weights are looked up in this order:
  1. local file  weights/fct_resnet50_final.weights.h5
  2. Hugging Face Hub repo given by HF_WEIGHTS_REPO (env var or Streamlit secret)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
from PIL import Image

WEIGHTS_FILE = "fct_resnet50_final.weights.h5"
LOCAL_WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", WEIGHTS_FILE)
DEFAULT_HF_REPO = "Divijv8/dermseg-fct-resnet50"


def _setting(name, default=None):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource(show_spinner="Loading model (first run downloads ~385 MB of weights)…")
def get_model():
    from model import load_model

    path = LOCAL_WEIGHTS
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id=_setting("HF_WEIGHTS_REPO", DEFAULT_HF_REPO),
            filename=WEIGHTS_FILE,
        )
    return load_model(path)


def overlay(rgb, mask, color=(255, 64, 64), alpha=0.45):
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


st.set_page_config(page_title="DermSeg", page_icon="🔬", layout="wide")
st.title("DermSeg — Skin Lesion Segmentation")
st.caption("FCT decoder + ResNet-50 encoder, trained on ISIC 2018 Task 1. "
           "Research demo only — not a medical device, not for diagnosis.")

uploaded = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"])
threshold = st.slider("Lesion probability threshold", 0.05, 0.95, 0.50, 0.05)

if uploaded is not None:
    rgb = np.array(Image.open(uploaded).convert("RGB"))
    model = get_model()

    from model import predict_mask
    with st.spinner("Segmenting…"):
        prob, _ = predict_mask(model, rgb)

    # Resize the 224x224 probability map back to the original image size
    prob_full = np.array(
        Image.fromarray((prob * 255).astype(np.uint8)).resize(
            (rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
    ) / 255.0
    mask_full = (prob_full >= threshold).astype(np.uint8)

    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Input")
    c2.image(mask_full * 255, caption="Predicted mask")
    c3.image(overlay(rgb, mask_full), caption="Overlay")

    st.metric("Lesion area", f"{100 * mask_full.mean():.1f}% of image")

    buf = Image.fromarray(mask_full * 255)
    import io
    b = io.BytesIO()
    buf.save(b, format="PNG")
    st.download_button("Download mask (PNG)", b.getvalue(),
                       file_name="mask.png", mime="image/png")
else:
    st.info("Upload an image to begin.")
