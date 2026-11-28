import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def audit_classification(root):
    counts = {}
    groups = defaultdict(set)
    errors = []
    sizes = Counter()
    for split in ("train", "valid", "test"):
        for label in ("bird", "drone"):
            paths = sorted((root / split / label).glob("*.jpg"))
            counts[f"{split}/{label}"] = len(paths)
            for path in paths:
                groups[path.name.split(".rf.")[0].lower()].add(split)
                try:
                    with Image.open(path) as im:
                        im.verify()
                    with Image.open(path) as im:
                        sizes[str(im.size)] += 1
                except Exception as exc:
                    errors.append(f"{path}: {exc}")
    return {
        "counts": counts,
        "total": sum(counts.values()),
        "source_groups": len(groups),
        "cross_split_source_groups": sum(len(splits) > 1 for splits in groups.values()),
        "image_sizes": dict(sizes),
        "image_errors": errors,
    }


def audit_detection(root):
    counts = {}
    class_boxes = Counter()
    invalid = []
    empty = 0
    groups = defaultdict(set)
    for split in ("train", "valid", "test"):
        images = sorted((root / split / "images").glob("*.jpg"))
        labels = sorted((root / split / "labels").glob("*.txt"))
        counts[split] = {"images": len(images), "labels": len(labels)}
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        if image_stems != label_stems:
            invalid.append(f"{split}: unmatched images/labels")
        for image in images:
            groups[image.name.split(".rf.")[0].lower()].add(split)
        for path in labels:
            lines = path.read_text().splitlines()
            if not lines:
                empty += 1
            for line in lines:
                fields = line.split()
                try:
                    assert len(fields) == 5
                    class_id = int(fields[0])
                    coords = [float(value) for value in fields[1:]]
                    assert class_id in (0, 1)
                    assert all(0 <= value <= 1 for value in coords)
                    assert coords[2] > 0 and coords[3] > 0
                    class_boxes[str(class_id)] += 1
                except (ValueError, AssertionError):
                    invalid.append(f"{path}: {line}")
    return {
        "counts": counts,
        "total_images": sum(c["images"] for c in counts.values()),
        "empty_annotations": empty,
        "class_boxes": dict(class_boxes),
        "source_groups": len(groups),
        "cross_split_source_groups": sum(len(splits) > 1 for splits in groups.values()),
        "invalid": invalid,
    }


def compare_archives(classification_root, detection_root):
    classification = {p.name: p for p in classification_root.glob("*/*/*.jpg")}
    matched = 0
    image_differences = []
    label_mismatches = []
    detection_only = 0
    for image in detection_root.glob("*/images/*.jpg"):
        original = classification.get(image.name)
        if original is None:
            detection_only += 1
            continue
        matched += 1
        if original.read_bytes() != image.read_bytes():
            image_differences.append(image.name)
        expected = "0" if original.parent.name == "bird" else "1"
        annotation = image.parent.parent / "labels" / f"{image.stem}.txt"
        classes = {line.split()[0] for line in annotation.read_text().splitlines()}
        if classes != {expected}:
            label_mismatches.append(image.name)
    return {"matched_images": matched, "detection_only_images": detection_only, "different_image_bytes": image_differences, "label_mismatches": label_mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_audit.json"))
    args = parser.parse_args()
    result = {
        "classification": audit_classification(args.data / "classification"),
        "detection": audit_detection(args.data / "detection"),
        "archive_comparison": compare_archives(args.data / "classification", args.data / "detection"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
