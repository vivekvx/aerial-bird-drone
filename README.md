# Bird and Drone Classification and Detection

An image classifier trained from scratch and with transfer learning, plus an optional YOLOv8 detector. The Streamlit app predicts Bird or Drone for an uploaded image and shows detection boxes when detector weights are present.

See the [model comparison report](reports/model_comparison.md) and [video walkthrough](reports/project_walkthrough.mp4) for measured results and a short demonstration.

## Data

The supplied classification archive contains 3,319 RGB images: 2,662 train, 442 validation, and 215 test. The supplied detection archive contains 3,400 images: 2,728 train, 448 validation, and 224 test. Its 81 extra images have empty annotations (background examples). All 3,319 classification images are present in the detection archive with matching labels. Source-image names do not cross splits. The source images are 416 × 416; classification training resizes them to 224 × 224.

The archives are **not committed** to Git; the trained model weights in `artifacts/` are. To reproduce training, extract the classification archive into `data/classification` and the detection archive into `data/detection`. Keep the `train`, `valid`, and `test` folders as supplied.

The assignment links the [classification archive](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh?usp=sharing) and [detection archive](https://drive.google.com/drive/folders/114wV_igIhWldcG0HftNIZZsivrs8G22p?usp=sharing). The downloaded archives used here were named `drive-download-20261128T032400Z-1-001.zip` and `object datasets.zip`.

The detection archive identifies its source as the [Drones and Birds Roboflow dataset](https://universe.roboflow.com/new-workspace-x00wt/drones-and-birds-0muie/dataset/1), version 1, under CC BY 4.0. Retain this attribution if redistributing data or examples.

## Setup

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run the project

```bash
.venv/bin/python -m src.audit --data data
.venv/bin/python -m src.train
.venv/bin/python -m src.train_detection
.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

`src.train` trains a custom CNN and fine-tunes the final blocks of pretrained MobileNetV3 Small. Both use training-only augmentation, early stopping, and checkpoints. It selects the deployed model by validation drone F1 (validation loss breaks a tie), then evaluates both models once on the held-out test set. The report is in `reports/comparison.json`, with per-model learning curves in `reports/`.

`src.train_detection` is optional. It creates a corrected, local YOLO configuration because the archive's `data.yaml` paths are relative to a different directory. It trains YOLOv8n, validates on the held-out test images, and stores weights at `artifacts/yolov8n_best.pt`. The app automatically enables detection when those weights exist.

To rebuild the comparison report and silent walkthrough video after training, run `.venv/bin/python -m src.make_report` and `.venv/bin/python -m src.make_demo_video`. Video generation requires `ffmpeg` on `PATH`.

## Streamlit Community Cloud

The app entrypoint is `app.py` on the `main` branch. Community Cloud installs Python dependencies from `requirements.txt`, Linux packages from `packages.txt`, and the app theme from `.streamlit/config.toml`. Select Python 3.11 when creating the deployment. The trained checkpoints and detector weights are committed, so the deployed app can run without downloading the datasets or retraining.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/audit.py` | Counts, image integrity, label validity, and split checks |
| `src/model.py` | Models and preprocessing |
| `src/train.py` | Classification training, evaluation, checkpointing, and comparison |
| `src/train_detection.py` | Optional YOLOv8 training and test evaluation |
| `app.py` | Streamlit upload and inference interface |
| `reports/` | Audit, metrics, plots, and training logs |
| `artifacts/` | Trained weights and model selection metadata |

## Interpretation

Classification predicts one label for the whole image. Detection locates individual objects and may produce zero or several boxes. The Streamlit confidence value is a model probability and has not been calibrated; this prototype should not be used as a safety or security alert without further validation on deployment data.
