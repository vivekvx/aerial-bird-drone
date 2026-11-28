"""Interactive Bird/Drone classifier and optional object detector."""

import base64
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src.model import build_model, image_transform, inference_device

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"


@st.cache_resource(show_spinner="Loading classifier…")
def load_classifier(kind):
    checkpoint = torch.load(ARTIFACTS / f"{kind}.pt", map_location="cpu", weights_only=False)
    model = build_model(kind)
    model.load_state_dict(checkpoint["state_dict"])
    device = inference_device()
    return model.to(device).eval(), checkpoint["class_names"], device


@st.cache_resource(show_spinner="Loading object detector…")
def load_detector():
    from ultralytics import YOLO

    return YOLO(str(ARTIFACTS / "yolov8n_best.pt"))


def image_data_uri(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


st.set_page_config(
    page_title="Skywatch | Bird or Drone",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text()}</style>", unsafe_allow_html=True)

hero_image = REPORTS / "detection_example.jpg"
hero_visual = (
    f'<div class="sky-visual"><img src="{image_data_uri(hero_image)}" alt="Drone located with a detection box"><div class="sky-visual-tag">Example detection: drone</div></div>'
    if hero_image.exists()
    else ""
)
st.markdown(
    f"""
<div class="sky-hero">
  <div class="sky-copy">
    <div class="sky-brand">Skywatch / Bird and drone recognition</div>
    <div>
      <h1 class="sky-title">What’s in<br>the sky?</h1>
      <p class="sky-description">Upload a photo to classify it as a bird or drone. Turn on object detection to see where the model finds them.</p>
    </div>
    <div class="sky-legend"><span>Image classification</span><span>Object detection</span></div>
  </div>
  {hero_visual}
</div>
""",
    unsafe_allow_html=True,
)

available = [kind for kind in ("custom_cnn", "mobilenet_v3_small") if (ARTIFACTS / f"{kind}.pt").exists()]
if not available:
    st.error("No trained classifier is available. Add model weights to the artifacts folder and reload the app.")
    st.stop()

best_path = ARTIFACTS / "best_model.json"
best = json.loads(best_path.read_text())["kind"] if best_path.exists() else available[0]

st.markdown('<h2 class="section-heading">Analyze an image</h2><p class="section-copy">Start with a JPG or PNG photo. You can switch models after uploading.</p>', unsafe_allow_html=True)
upload_col, settings_col = st.columns([1.65, 1], gap="large")
with upload_col:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
with settings_col:
    kind = st.selectbox(
        "Classification model",
        available,
        index=available.index(best) if best in available else 0,
        format_func=lambda value: "MobileNetV3 Small · recommended" if value == "mobilenet_v3_small" else "Custom CNN",
    )
    st.caption("The recommended model was selected using validation results.")

if uploaded is None:
    st.markdown('<div class="empty-state">Your image and prediction will appear here after you upload a photo.</div>', unsafe_allow_html=True)
else:
    signature = uploaded.read(8)
    uploaded.seek(0)
    if not (signature.startswith(b"\xff\xd8\xff") or signature == b"\x89PNG\r\n\x1a\n"):
        st.error("This file could not be read as an image. Choose a JPG or PNG photo and try again.")
        st.stop()
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be read as an image. Choose a JPG or PNG photo and try again.")
        st.stop()

    model, classes, device = load_classifier(kind)
    tensor = image_transform(kind)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
    confidence = probabilities[prediction] * 100

    st.markdown('<hr class="workflow-rule">', unsafe_allow_html=True)
    image_col, result_col = st.columns([1.2, 0.8], gap="large")
    with image_col:
        st.image(image, caption="Uploaded image", width="stretch")
    with result_col:
        st.markdown(
            f"""
<div class="result-card">
  <p class="result-overline">Classification result</p>
  <h3 class="result-name">{classes[prediction].title()}</h3>
  <div class="result-confidence"><span>Model confidence</span><strong>{confidence:.1f}%</strong></div>
  <div class="confidence-track"><div class="confidence-fill" style="width:{confidence:.1f}%"></div></div>
  <p class="result-note">The classifier always chooses Bird or Drone, even if neither is present. Confidence is not calibrated for safety decisions.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    if (ARTIFACTS / "yolov8n_best.pt").exists():
        st.markdown('<hr class="workflow-rule">', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Locate objects</h2><p class="detection-intro">Draw boxes around birds and drones found in the image.</p>', unsafe_allow_html=True)
        if st.toggle("Show detection boxes"):
            detector = load_detector()
            result = detector.predict(image, conf=0.25, verbose=False)[0]
            annotated = Image.fromarray(result.plot()[:, :, ::-1].copy())
            st.image(annotated, caption="Detected objects", width="stretch")
            count = len(result.boxes)
            st.markdown(f'<p class="object-count">{count} object{"s" if count != 1 else ""} found</p>', unsafe_allow_html=True)
            if count == 0:
                st.warning("No bird or drone was detected. The classification above may not apply to this image.")

st.markdown('<div class="app-footer">A research prototype trained on curated imagery. Check predictions before using them in the field.</div>', unsafe_allow_html=True)
