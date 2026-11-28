"""Create a short, silent project walkthrough from measured results."""

import json
import subprocess
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from src.model import build_model, image_transform


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1280, 720
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def slide(title, lines=(), picture=None):
    im = Image.new("RGB", (WIDTH, HEIGHT), "#101b2b")
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((44, 38, 1236, 682), radius=28, fill="#1a2b42")
    draw.text((82, 76), title, font=font(52), fill="#ffffff")
    y = 172
    for line in lines:
        draw.text((86, y), line, font=font(30), fill="#dbeafe")
        y += 53
    if picture:
        image = Image.open(picture).convert("RGB")
        image.thumbnail((1110, 430))
        im.paste(image, ((WIDTH - image.width) // 2, 226))
    draw.text((88, 647), "Bird and Drone Classification & Detection", font=font(18), fill="#8bb3da")
    return im


def predict(path, kind):
    checkpoint = torch.load(ROOT / "artifacts" / f"{kind}.pt", map_location="cpu", weights_only=False)
    model = build_model(kind)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with Image.open(path) as image, torch.inference_mode():
        inputs = image_transform(kind)(image.convert("RGB")).unsqueeze(0)
        probabilities = torch.softmax(model(inputs), dim=1)[0]
    index = int(probabilities.argmax())
    return f"{checkpoint['class_names'][index].title()} ({probabilities[index] * 100:.1f}%)"


def main():
    comparison = json.loads((ROOT / "reports/comparison.json").read_text())
    kind = comparison["selected_model"]
    score = comparison["models"][kind]["test"]
    slides = [
        slide("Bird or Drone?", ["Deep learning classification and optional object detection", "Two classifiers trained and compared on held-out images"]),
        slide("Supplied dataset", ["3,319 classification images; 3,400 detection images", "Train, validation, and test splits checked"]),
        slide("Sample training images", picture=ROOT / "reports/sample_images.jpg"),
        slide("Measured test results", [f"Selected classifier: {kind}", f"Accuracy: {score['accuracy'] * 100:.1f}%", f"Drone F1: {score['f1_drone'] * 100:.1f}%", "Selection used validation data before the final test"]),
    ]
    for label in ("bird", "drone"):
        path = sorted((ROOT / "data/classification/test" / label).glob("*.jpg"))[0]
        slides.append(slide(f"Example: actual {label.title()}", [f"Model prediction: {predict(path, kind)}"], picture=path))
    detection_metrics = ROOT / "reports/detection_metrics.json"
    if detection_metrics.exists() and (ROOT / "artifacts/yolov8n_best.pt").exists():
        from ultralytics import YOLO
        metrics = json.loads(detection_metrics.read_text())
        slides.append(slide("YOLOv8 detection", [f"Test mAP@50: {metrics['map50'] * 100:.1f}%", f"Test mAP@50:95: {metrics['map50_95'] * 100:.1f}%", "Bounding boxes locate individual objects"]))
        detector = YOLO(str(ROOT / "artifacts/yolov8n_best.pt"))
        test_images = sorted((ROOT / "data/detection/test/images").glob("*.jpg"))
        preferred = ROOT / "data/detection/test/images/pic_653_jpg.rf.285709934373ca3da9c5567337a53804.jpg"
        candidates = ([preferred] if preferred.exists() else []) + [p for p in test_images[:30] if p != preferred]
        for image_path in candidates:
            result = detector.predict(str(image_path), conf=0.25, verbose=False)[0]
            if len(result.boxes):
                example = ROOT / "reports/detection_example.jpg"
                Image.fromarray(result.plot()[:, :, ::-1].copy()).save(example, quality=90)
                slides.append(slide("Detection example", [f"Objects located: {len(result.boxes)}"], picture=example))
                break
    slides.append(slide("Try the Streamlit app", ["Run: streamlit run app.py", "Upload a JPG or PNG image", "View the class prediction and model confidence", "Show detection boxes if YOLOv8 weights are available"]))
    video = ROOT / "reports/project_walkthrough.mp4"
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        manifest = []
        for number, image in enumerate(slides):
            path = temp / f"slide_{number:02d}.png"
            image.save(path)
            manifest += [f"file '{path}'", "duration 4"]
        manifest.append(f"file '{temp / f'slide_{len(slides)-1:02d}.png'}'")
        playlist = temp / "slides.txt"
        playlist.write_text("\n".join(manifest) + "\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(playlist), "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-movflags", "+faststart", str(video)], check=True)
    print(video)


if __name__ == "__main__":
    main()
