import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src.model import build_model, image_transform, inference_device

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


@st.cache_resource
def load_classifier(kind):
    path = ARTIFACTS / f"{kind}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(kind)
    model.load_state_dict(checkpoint["state_dict"])
    device = inference_device()
    model = model.to(device).eval()
    return model, checkpoint["class_names"], device


@st.cache_resource
def load_detector():
    from ultralytics import YOLO
    return YOLO(str(ARTIFACTS / "yolov8n_best.pt"))


st.set_page_config(page_title="Bird or Drone", page_icon="🦅")
st.title("Bird or Drone")
st.write("Upload an image to classify it. If a trained detector is available, you can also view object locations.")

available = [kind for kind in ("custom_cnn", "mobilenet_v3_small") if (ARTIFACTS / f"{kind}.pt").exists()]
if not available:
    st.error("No trained classifier found. Run `python -m src.train` first.")
    st.stop()

best_path = ARTIFACTS / "best_model.json"
best = json.loads(best_path.read_text())["kind"] if best_path.exists() else available[0]
kind = st.selectbox(
    "Classifier",
    available,
    index=available.index(best) if best in available else 0,
    format_func=lambda value: "MobileNetV3 Small (transfer learning)" if value == "mobilenet_v3_small" else "Custom CNN",
)
uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be read as an image.")
        st.stop()
    st.image(image, caption="Uploaded image", use_container_width=True)
    model, classes, device = load_classifier(kind)
    tensor = image_transform(kind)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    prediction = int(probabilities.argmax())
    st.subheader(f"Prediction: {classes[prediction].title()}")
    st.metric("Model confidence", f"{probabilities[prediction] * 100:.1f}%")
    st.caption("The classifier always chooses Bird or Drone, even when neither is present. Confidence is an uncalibrated model probability.")
    if (ARTIFACTS / "yolov8n_best.pt").exists() and st.checkbox("Show detected objects"):
        detector = load_detector()
        result = detector.predict(image, conf=0.25, verbose=False)[0]
        st.image(Image.fromarray(result.plot()[:, :, ::-1].copy()), caption="Detection result", use_container_width=True)
        st.write(f"Objects found: {len(result.boxes)}")
