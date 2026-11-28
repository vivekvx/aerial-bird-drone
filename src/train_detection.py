import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/detection"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    root = args.data.resolve()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    config = args.reports / "detection_data.yaml"
    config.write_text(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: Bird\n  1: drone\n")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO("yolov8n.pt")
    model.train(data=str(config.resolve()), epochs=args.epochs, imgsz=416, batch=args.batch, patience=5, device=device, project=str((args.reports / "yolo_runs").resolve()), name="bird_drone", exist_ok=True, workers=0, plots=True)
    best = args.reports / "yolo_runs/bird_drone/weights/best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    destination = args.artifacts / "yolov8n_best.pt"
    shutil.copy2(best, destination)
    detector = YOLO(str(destination))
    metrics = detector.val(data=str(config.resolve()), split="test", imgsz=416, batch=args.batch, device=device, project=str((args.reports / "yolo_runs").resolve()), name="test", exist_ok=True, workers=0)
    result = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "classes": {
            name: dict(zip(("precision", "recall", "map50", "map50_95"), map(float, metrics.box.class_result(index))))
            for index, name in enumerate(("Bird", "drone"))
        },
    }
    (args.reports / "detection_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
