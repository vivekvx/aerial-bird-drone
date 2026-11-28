import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.model import CLASS_NAMES, build_model, image_transform, inference_device


def make_loader(root, kind, split, batch_size, shuffle=False):
    dataset = ImageFolder(root / split, transform=image_transform(kind, training=split == "train"))
    if dataset.classes != CLASS_NAMES:
        raise ValueError(f"Unexpected classes: {dataset.classes}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    actual, predicted = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(labels)
        actual.extend(labels.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, pos_label=1, zero_division=0),
        "recall": recall_score(actual, predicted, pos_label=1, zero_division=0),
        "f1": f1_score(actual, predicted, pos_label=1, zero_division=0),
    }


@torch.no_grad()
def test_model(model, loader, device):
    model.eval()
    actual, predicted = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        actual.extend(labels.tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision_drone": precision_score(actual, predicted, pos_label=1, zero_division=0),
        "recall_drone": recall_score(actual, predicted, pos_label=1, zero_division=0),
        "f1_drone": f1_score(actual, predicted, pos_label=1, zero_division=0),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(actual, predicted, target_names=CLASS_NAMES, output_dict=True, zero_division=0),
    }


def plot_history(history, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot([h["train"][key] for h in history], label="train")
        ax.plot([h["valid"][key] for h in history], label="validation")
        ax.set(xlabel="Epoch", ylabel=key.capitalize(), title=key.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def train_one(kind, args, device):
    train_loader = make_loader(args.data, kind, "train", args.batch_size, True)
    valid_loader = make_loader(args.data, kind, "valid", args.batch_size)
    model = build_model(kind, pretrained=kind == "mobilenet_v3_small").to(device)
    if kind == "mobilenet_v3_small":
        # Fine-tune the last feature blocks and classification head.
        for layer in list(model.features.children())[:9]:
            for parameter in layer.parameters():
                parameter.requires_grad = False
        lr = args.transfer_lr
        max_epochs = args.transfer_epochs
    else:
        lr = args.custom_lr
        max_epochs = args.custom_epochs
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_f1 = -1.0
    best_loss = float("inf")
    patience_left = args.patience
    history = []
    start = time.perf_counter()
    path = args.artifacts / f"{kind}.pt"
    for epoch in range(1, max_epochs + 1):
        train = run_epoch(model, train_loader, criterion, device, optimizer)
        valid = run_epoch(model, valid_loader, criterion, device)
        history.append({"epoch": epoch, "train": train, "valid": valid})
        print(f"{kind} epoch {epoch}/{max_epochs}: train_loss={train['loss']:.4f} val_loss={valid['loss']:.4f} val_f1={valid['f1']:.4f}", flush=True)
        # Choose by validation F1, with validation loss as tie breaker.
        improved = valid["f1"] > best_f1 + 1e-4 or (abs(valid["f1"] - best_f1) <= 1e-4 and valid["loss"] < best_loss)
        if improved:
            best_f1, best_loss = valid["f1"], valid["loss"]
            patience_left = args.patience
            torch.save({"kind": kind, "class_names": CLASS_NAMES, "image_size": 224, "epoch": epoch, "validation": valid, "state_dict": model.state_dict()}, path)
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping {kind}", flush=True)
                break
    seconds = time.perf_counter() - start
    plot_history(history, args.reports / f"{kind}_learning_curves.png")
    result = {"kind": kind, "best_validation_f1_drone": best_f1, "best_validation_loss": best_loss, "training_seconds": seconds, "epochs_run": len(history), "checkpoint": str(path), "history": history}
    (args.reports / f"{kind}_training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/classification"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--custom-epochs", type=int, default=12)
    parser.add_argument("--transfer-epochs", type=int, default=8)
    parser.add_argument("--custom-lr", type=float, default=0.001)
    parser.add_argument("--transfer-lr", type=float, default=0.0002)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    device = inference_device()
    print(f"Training on {device}", flush=True)
    results = [train_one(kind, args, device) for kind in ("custom_cnn", "mobilenet_v3_small")]
    # Select using validation only, before consulting the test set.
    winner = max(results, key=lambda r: (r["best_validation_f1_drone"], -r["best_validation_loss"]))
    comparison = {"selection_basis": "validation drone F1, validation loss tie breaker", "selected_model": winner["kind"], "models": {}}
    for result in results:
        kind = result["kind"]
        checkpoint = torch.load(result["checkpoint"], map_location=device, weights_only=False)
        model = build_model(kind).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        test = test_model(model, make_loader(args.data, kind, "test", args.batch_size), device)
        comparison["models"][kind] = {"best_epoch": checkpoint["epoch"], "validation": checkpoint["validation"], "training_seconds": result["training_seconds"], "test": test}
        print(f"{kind} test accuracy={test['accuracy']:.4f} macro_f1={test['macro_f1']:.4f}", flush=True)
    (args.reports / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    (args.artifacts / "best_model.json").write_text(json.dumps({"kind": winner["kind"], "checkpoint": f"{winner['kind']}.pt"}, indent=2) + "\n")
    print(f"Selected for Streamlit: {winner['kind']}", flush=True)


if __name__ == "__main__":
    main()
