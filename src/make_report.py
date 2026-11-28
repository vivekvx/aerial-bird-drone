import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def percent(value):
    return f"{value * 100:.1f}%"


def wilson_interval(successes, total):
    p = successes / total
    z = 1.96
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - radius, center + radius


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    audit = json.loads((reports / "dataset_audit.json").read_text())
    comparison = json.loads((reports / "comparison.json").read_text())
    lines = [
        "# Bird vs Drone: Model Comparison",
        "",
        "## Data and validation",
        "",
        f"The supplied classification dataset contains {audit['classification']['total']:,} images (2,662 train, 442 validation, 215 test). The detection dataset contains {audit['detection']['total_images']:,} images, including {audit['detection']['empty_annotations']} background images with empty annotations. All 3,319 classification images match detection images byte for byte and have matching class labels. Image and label integrity checks passed, and no source-image name group crosses splits.",
        "",
        "The test set has 121 Bird and 94 Drone images. Predicting Bird for every test image would yield 56.3% accuracy; this is a simple majority-class reference, not a trained baseline.",
        "",
        "The classification models resize images to 224 × 224. Training images receive random flips, rotations, crops, and brightness/contrast changes. Validation and test images receive deterministic transforms. MobileNetV3 Small also uses ImageNet normalization because it starts with pretrained weights. The custom CNN uses pixel values in [0, 1].",
        "",
        "## Classification results",
        "",
        "Model selection used validation drone F1, with validation loss as a tie breaker. The test set was checked only after selection.",
        "",
        "| Model | Best epoch | Validation drone F1 | Test accuracy | Test − validation accuracy | Test drone precision | Test drone recall | Test drone F1 | Test macro F1 | Training time |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, result in comparison["models"].items():
        test = result["test"]
        gap = test["accuracy"] - result["validation"]["accuracy"]
        lines.append(f"| {kind} | {result['best_epoch']} | {percent(result['validation']['f1'])} | {percent(test['accuracy'])} | {gap * 100:+.1f} pp | {percent(test['precision_drone'])} | {percent(test['recall_drone'])} | {percent(test['f1_drone'])} | {percent(test['macro_f1'])} | {result['training_seconds'] / 60:.1f} min |")
    selected = comparison["models"][comparison["selected_model"]]["test"]
    matrix = selected["confusion_matrix"]
    successes = matrix[0][0] + matrix[1][1]
    total = sum(sum(row) for row in matrix)
    lower, upper = wilson_interval(successes, total)
    lines += ["", f"**Selected for Streamlit:** `{comparison['selected_model']}`. Its 95% Wilson interval for test accuracy is {percent(lower)}–{percent(upper)} across {total} images; this interval reflects test sample size only.", ""]
    lines += ["### Per-class test classification report", "", "| Model | Class | Support | Precision | Recall | F1 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for kind, result in comparison["models"].items():
        for label in ("bird", "drone"):
            row = result["test"]["classification_report"][label]
            lines.append(f"| {kind} | {label.title()} | {int(row['support'])} | {percent(row['precision'])} | {percent(row['recall'])} | {percent(row['f1-score'])} |")
    lines += ["", "### Confusion matrices", "", "Rows are actual Bird, Drone; columns are predicted Bird, Drone.", ""]
    for kind, result in comparison["models"].items():
        cm = result["test"]["confusion_matrix"]
        lines += [f"- `{kind}`: `[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]`", f"- Learning curves: [{kind}](./{kind}_learning_curves.png)"]
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Bird", "Drone"], yticklabels=["Bird", "Drone"], xlabel="Predicted", ylabel="Actual", title=kind)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(cm[row][col]), ha="center", va="center", fontsize=16)
        fig.tight_layout()
        fig.savefig(reports / f"{kind}_confusion_matrix.png", dpi=150)
        plt.close(fig)
        lines.append(f"- Confusion matrix plot: [{kind}](./{kind}_confusion_matrix.png)")
    lines += ["", "## Detection results", ""]
    detection_path = reports / "detection_metrics.json"
    if detection_path.exists():
        metrics = json.loads(detection_path.read_text())
        lines += [f"YOLOv8n test precision: {percent(metrics['precision'])}; recall: {percent(metrics['recall'])}; mAP@50: {percent(metrics['map50'])}; mAP@50:95: {percent(metrics['map50_95'])}."]
        if "classes" in metrics:
            lines += ["", "| Class | Precision | Recall | mAP@50 | mAP@50:95 |", "| --- | ---: | ---: | ---: | ---: |"]
            for name, row in metrics["classes"].items():
                lines.append(f"| {name} | {percent(row['precision'])} | {percent(row['recall'])} | {percent(row['map50'])} | {percent(row['map50_95'])} |")
    else:
        lines += ["Optional YOLOv8n training has not completed."]
    lines += [
        "",
        "## Practical limits",
        "",
        "The test set is small (215 classification images), and the images originate from a curated Roboflow dataset. Sample images include ordinary ground-level scenes, so the measured score does not establish performance on aerial surveillance footage. Results on live airport, wildlife, or security footage may differ. The classifier assigns one label to a whole image; it cannot locate objects or say that neither class is present. Streamlit confidence is an uncalibrated model probability. Independent real-world validation and threshold calibration are needed before operational use.",
        "",
        "The assignment brief lists 3,319 detection images, whereas the supplied detection archive has 3,400. The additional 81 are background images with empty annotation files. This report uses the supplied archive as the source of truth.",
        "",
    ]
    (reports / "model_comparison.md").write_text("\n".join(lines))
    print(reports / "model_comparison.md")


if __name__ == "__main__":
    main()
