"""Streamlit demo: classify a clothing image with the trained Fashion-MNIST CNN.

Run:  streamlit run app.py
Needs models/cnn.pt  (create it with: python -m src.train)
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.data import CLASSES
from src.predict import load_model, predict_image, top_k

MODEL_PATH = Path("models/cnn.pt")
METRICS_PATH = Path("models/cnn_metrics.json")
SAMPLES_DIR = Path("samples")
BACKGROUND = {"Auto-detect": None, "Light background (invert it)": True,
              "Dark background (keep as is)": False}

st.set_page_config(page_title="Fashion-MNIST Classifier", page_icon="👕")
st.title("👕 Fashion-MNIST Classifier")
st.write("A small convolutional network (PyTorch) that recognises 10 kinds of clothing. "
         "Try a sample image or upload your own.")

if not MODEL_PATH.exists():
    st.error("Model not found. Train it first with `python -m src.train`.")
    st.stop()


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


model = get_model()

with st.sidebar:
    st.header("About")
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        st.metric("Test accuracy", f"{m['test_accuracy']:.2%}")
        st.caption(f"{m['parameters']:,} parameters · {m['epochs']} epochs")
    st.write("**Classes**")
    st.write(", ".join(CLASSES))
    st.caption("Trained on Zalando's Fashion-MNIST: 70,000 small grayscale product photos.")


def show_prediction(img: Image.Image, invert):
    probs, seen = predict_image(model, img, invert)
    label, conf = top_k(probs, 1)[0]
    c1, c2 = st.columns(2)
    c1.image(img, caption="Your image", width=200)
    c2.image(seen.resize((200, 200), Image.NEAREST), caption="What the model sees (28×28)")
    if conf >= 0.6:
        st.success(f"**{label}** ({conf:.0%} confident)")
    else:
        st.warning(f"Best guess: **{label}** ({conf:.0%}). The model is unsure.")
    st.bar_chart(pd.Series(probs, index=CLASSES, name="probability"))


tab_samples, tab_upload = st.tabs(["Sample images", "Upload your own"])

with tab_samples:
    files = sorted(SAMPLES_DIR.glob("*.png"))
    if not files:
        st.info("No sample images found. They are created by `python -m src.train`.")
    else:
        by_label = {CLASSES[int(f.stem.split("_")[0])]: f for f in files}
        choice = st.selectbox("Pick an image", list(by_label), key="sample")
        show_prediction(Image.open(by_label[choice]), invert=False)

with tab_upload:
    st.caption("Works best with a single, centred item on a plain background. "
               "Photos of people wearing the item, or cluttered scenes, will confuse it.")
    upload = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "webp"], key="upload")
    bg = st.selectbox("Background", list(BACKGROUND), key="bg")
    if upload:
        show_prediction(Image.open(upload), BACKGROUND[bg])