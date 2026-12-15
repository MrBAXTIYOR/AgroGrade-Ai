import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.fft import dctn
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from dataset import AgroGradeDataset, FRUIT_TO_IDX, QUALITY_TO_IDX
from app.services.model_service import (
    DEVICE,
    FRUIT_CLASSES,
    QUALITY_CLASSES,
    AgroGradeCNN,
)

OUTPUT = ROOT / "reports" / "baseline"
BATCH_SIZE = 32


def load_model() -> AgroGradeCNN:
    model = AgroGradeCNN()
    state = torch.load(
        ROOT / "models" / "best_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def evaluate(model: AgroGradeCNN) -> tuple[list[dict], dict[str, dict]]:
    dataset = AgroGradeDataset(
        ROOT / "data" / "splits" / "validation.csv",
        project_root=ROOT,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: (
            [row[0] for row in batch],
            torch.tensor([row[1] for row in batch]),
            torch.tensor([row[2] for row in batch]),
        ),
    )
    records: list[dict] = []
    labels = {"fruit": {"actual": [], "predicted": []}, "quality": {"actual": [], "predicted": []}}
    row_index = 0

    with torch.inference_mode():
        for images, fruit_targets, quality_targets in loader:
            array = np.stack(
                [
                    np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
                    for image in images
                ]
            )
            tensor = torch.from_numpy(array).to(device=DEVICE, dtype=torch.float32)
            fruit_logits, quality_logits = model(tensor)
            fruit_probabilities = torch.softmax(fruit_logits, dim=1).cpu().numpy()
            quality_probabilities = torch.softmax(quality_logits, dim=1).cpu().numpy()

            for offset in range(len(fruit_targets)):
                row = dataset.data.iloc[row_index]
                fruit_actual = int(fruit_targets[offset])
                quality_actual = int(quality_targets[offset])
                fruit_predicted = int(fruit_probabilities[offset].argmax())
                quality_predicted = int(quality_probabilities[offset].argmax())
                records.append(
                    {
                        "image_path": str(row["image_path"]),
                        "fruit_actual": FRUIT_CLASSES[fruit_actual],
                        "fruit_predicted": FRUIT_CLASSES[fruit_predicted],
                        "fruit_correct": fruit_actual == fruit_predicted,
                        "fruit_actual_score": float(fruit_probabilities[offset, fruit_actual]),
                        "fruit_predicted_score": float(fruit_probabilities[offset, fruit_predicted]),
                        "fruit_probabilities": json.dumps(
                            {
                                label: float(fruit_probabilities[offset, index])
                                for index, label in enumerate(FRUIT_CLASSES)
                            },
                            sort_keys=True,
                        ),
                        "quality_actual": QUALITY_CLASSES[quality_actual],
                        "quality_predicted": QUALITY_CLASSES[quality_predicted],
                        "quality_correct": quality_actual == quality_predicted,
                        "quality_actual_score": float(quality_probabilities[offset, quality_actual]),
                        "quality_predicted_score": float(quality_probabilities[offset, quality_predicted]),
                        "quality_probabilities": json.dumps(
                            {
                                label: float(quality_probabilities[offset, index])
                                for index, label in enumerate(QUALITY_CLASSES)
                            },
                            sort_keys=True,
                        ),
                    }
                )
                labels["fruit"]["actual"].append(fruit_actual)
                labels["fruit"]["predicted"].append(fruit_predicted)
                labels["quality"]["actual"].append(quality_actual)
                labels["quality"]["predicted"].append(quality_predicted)
                row_index += 1
    return records, labels


def write_classification_outputs(
    head: str,
    class_names: list[str],
    actual: list[int],
    predicted: list[int],
) -> dict:
    matrix = confusion_matrix(actual, predicted, labels=range(len(class_names)))
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        OUTPUT / f"{head}_confusion_matrix.csv"
    )
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    axis.set(title=f"Baseline {head.title()} — validation", xlabel="Predicted", ylabel="Actual")
    figure.tight_layout()
    figure.savefig(OUTPUT / f"{head}_confusion_matrix.png", dpi=160)
    plt.close(figure)
    report = classification_report(
        actual,
        predicted,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    (OUTPUT / f"{head}_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def audit_splits() -> dict:
    split_data = {}
    all_paths: dict[str, str] = {}
    content_hashes: dict[str, list[str]] = defaultdict(list)
    perceptual_hashes: dict[str, int] = {}
    image_split: dict[str, str] = {}
    label_mismatches = []
    missing_files = []
    per_split_counts = {}
    folder_label_rules = {
        "Apple": "apple",
        "Banana": "banana",
        "Guava": "guava",
        "Lime": "lime",
        "Lemon": "lime",
        "Orange": "orange",
        "Pomegranate": "pomegranate",
    }

    for split_name in ("train", "validation", "test"):
        manifest_path = ROOT / "data" / "splits" / f"{split_name}.csv"
        frame = pd.read_csv(manifest_path)
        split_data[split_name] = frame
        per_split_counts[split_name] = {
            "rows": int(len(frame)),
            "class_combinations": {
                f"{fruit}/{quality}": int(count)
                for (fruit, quality), count in frame.groupby(["fruit", "quality"]).size().items()
            },
        }
        for _, row in frame.iterrows():
            relative = str(row["image_path"])
            path = (ROOT / relative).resolve()
            all_paths[relative] = split_name
            image_split[relative] = split_name
            if not path.is_file():
                missing_files.append(relative)
                continue
            parts = Path(relative).parts
            folder_fruit = next(
                (label for segment in parts[:-1] for prefix, label in folder_label_rules.items()
                 if segment.lower().startswith(prefix.lower())),
                None,
            )
            if folder_fruit and folder_fruit != row["fruit"]:
                label_mismatches.append(
                    {
                        "image_path": relative,
                        "manifest_fruit": row["fruit"],
                        "folder_fruit_inferred": folder_fruit,
                    }
                )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            content_hashes[digest].append(f"{split_name}:{relative}")
            with Image.open(path) as source:
                oriented = ImageOps.exif_transpose(source)
                try:
                    grayscale = oriented.convert("L")
                    try:
                        thumbnail = grayscale.resize((32, 32), Image.Resampling.LANCZOS)
                        try:
                            coefficients = dctn(
                                np.asarray(thumbnail, dtype=np.float32),
                                type=2,
                                norm="ortho",
                            )[:8, :8].flatten()[1:]
                        finally:
                            thumbnail.close()
                    finally:
                        grayscale.close()
                finally:
                    if oriented is not source:
                        oriented.close()
            median = float(np.median(coefficients))
            hash_value = 0
            for bit_index, coefficient in enumerate(coefficients):
                if coefficient > median:
                    hash_value |= 1 << bit_index
            perceptual_hashes[relative] = hash_value

    duplicate_content = [
        paths for paths in content_hashes.values() if len({item.split(":")[0] for item in paths}) > 1
    ]
    path_overlap = []
    split_names = list(split_data)
    for index, left in enumerate(split_names):
        left_paths = set(split_data[left]["image_path"])
        for right in split_names[index + 1:]:
            overlap = left_paths & set(split_data[right]["image_path"])
            path_overlap.extend({"path": path, "splits": [left, right]} for path in sorted(overlap))

    near_duplicate_candidates = []
    split_pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for left_split, right_split in split_pairs:
        left_paths = [
            path for path, split in image_split.items()
            if split == left_split and path in perceptual_hashes
        ]
        right_paths = [
            path for path, split in image_split.items()
            if split == right_split and path in perceptual_hashes
        ]
        for left_path in left_paths:
            left_hash = perceptual_hashes[left_path]
            for right_path in right_paths:
                distance = (left_hash ^ perceptual_hashes[right_path]).bit_count()
                if distance <= 4:
                    near_duplicate_candidates.append(
                        {
                            "left_path": left_path,
                            "left_split": left_split,
                            "right_path": right_path,
                            "right_split": right_split,
                            "perceptual_hash_distance": distance,
                            "interpretation": (
                                "Review visually; perceptual similarity is a candidate signal, "
                                "not proof of a duplicate or label error."
                            ),
                        }
                    )

    result = {
        "split_sizes_and_class_counts": per_split_counts,
        "missing_files": missing_files,
        "folder_vs_manifest_fruit_mismatches": label_mismatches,
        "exact_duplicate_image_content_across_splits": duplicate_content,
        "near_duplicate_candidates_hamming_at_most_4": sorted(
            near_duplicate_candidates,
            key=lambda item: item["perceptual_hash_distance"],
        ),
        "path_overlap_across_splits": path_overlap,
        "note": (
            "Folder names were used only as a consistency heuristic. FruitNet mixed folders "
            "are not interpreted as individual fruit localization labels."
        ),
    }
    (OUTPUT / "dataset_split_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    pd.DataFrame(near_duplicate_candidates).to_csv(
        OUTPUT / "near_duplicate_candidates.csv",
        index=False,
    )
    write_near_duplicate_sheet(near_duplicate_candidates[:18])
    return result


def write_near_duplicate_sheet(candidates: list[dict]) -> None:
    if not candidates:
        return
    pair_width, image_height, caption_height = 500, 180, 34
    sheet = Image.new(
        "RGB",
        (pair_width, len(candidates) * (image_height + caption_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, pair in enumerate(candidates):
        y = index * (image_height + caption_height)
        for column, key in enumerate(("left_path", "right_path")):
            path = ROOT / pair[key]
            with Image.open(path) as source:
                oriented = ImageOps.exif_transpose(source)
                try:
                    image = oriented.convert("RGB")
                    try:
                        image.thumbnail((pair_width // 2 - 8, image_height - 8))
                        x = column * (pair_width // 2) + (pair_width // 2 - image.width) // 2
                        sheet.paste(image, (x, y + 4))
                    finally:
                        image.close()
                finally:
                    if oriented is not source:
                        oriented.close()
        draw.text(
            (6, y + image_height),
            f"pHash distance={pair['perceptual_hash_distance']} | "
            f"{pair['left_split']}: {Path(pair['left_path']).name} | "
            f"{pair['right_split']}: {Path(pair['right_path']).name}",
            fill="black",
        )
    sheet.save(OUTPUT / "near_duplicate_review.jpg", quality=90)


def write_sample_sheet(records: list[dict]) -> None:
    selected = sorted(
        (record for record in records if not record["fruit_correct"]),
        key=lambda record: record["fruit_predicted_score"],
        reverse=True,
    )
    apple_guava = [
        record for record in selected
        if record["fruit_actual"] in {"apple", "guava"}
    ]
    lime_false_positives = [
        record for record in selected
        if record["fruit_predicted"] == "lime" and record["fruit_actual"] != "lime"
    ]
    quality_errors = [
        record for record in records if not record["quality_correct"]
    ]
    chosen: list[tuple[str, dict]] = []
    for category, items in (
        ("Apple/Guava errors", apple_guava),
        ("Lime false positives", lime_false_positives),
        ("Quality errors", quality_errors),
    ):
        chosen.extend((category, record) for record in items[:8])

    if not chosen:
        return
    cell_width, image_height, label_height = 260, 210, 62
    columns = 3
    rows = (len(chosen) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * (image_height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (category, record) in enumerate(chosen):
        image_path = ROOT / record["image_path"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.thumbnail((cell_width - 12, image_height - 12))
            x = (index % columns) * cell_width + (cell_width - image.width) // 2
            y = (index // columns) * (image_height + label_height) + 6
            sheet.paste(image, (x, y))
        y_text = (index // columns) * (image_height + label_height) + image_height
        draw.text(
            ((index % columns) * cell_width + 6, y_text),
            f"{category}\nFruit {record['fruit_actual']} -> {record['fruit_predicted']}\n"
            f"Quality {record['quality_actual']} -> {record['quality_predicted']}",
            fill="black",
        )
    sheet.save(OUTPUT / "misclassified_samples.jpg", quality=90)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    records, labels = evaluate(model)
    fruit_report = write_classification_outputs(
        "fruit", FRUIT_CLASSES, labels["fruit"]["actual"], labels["fruit"]["predicted"]
    )
    quality_report = write_classification_outputs(
        "quality",
        QUALITY_CLASSES,
        labels["quality"]["actual"],
        labels["quality"]["predicted"],
    )

    for record in records:
        fruit_probs = json.loads(record["fruit_probabilities"])
        quality_probs = json.loads(record["quality_probabilities"])
        record["fruit_predicted_probability"] = fruit_probs[record["fruit_predicted"]]
        record["quality_predicted_probability"] = quality_probs[record["quality_predicted"]]

    with (OUTPUT / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    misclassified = [record for record in records if not record["fruit_correct"] or not record["quality_correct"]]
    with (OUTPUT / "misclassified_images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(misclassified)

    fruit_errors = [record for record in records if not record["fruit_correct"]]
    top_wrong = sorted(fruit_errors, key=lambda record: record["fruit_predicted_score"], reverse=True)[:30]
    (OUTPUT / "top_incorrect_predictions.json").write_text(
        json.dumps(top_wrong, indent=2), encoding="utf-8"
    )
    suspicious_rows = []
    for record in records:
        reasons = []
        if record["quality_actual"] == "mixed":
            reasons.append(
                "Manually inspect mixed-quality label scope and whether the image contains "
                "multiple fruits; no label change is made by this script."
            )
        if not record["fruit_correct"] or not record["quality_correct"]:
            reasons.append("Model misclassification; review original image and annotation.")
        if reasons:
            suspicious_rows.append(
                {
                    "image_path": record["image_path"],
                    "fruit_actual": record["fruit_actual"],
                    "fruit_predicted": record["fruit_predicted"],
                    "quality_actual": record["quality_actual"],
                    "quality_predicted": record["quality_predicted"],
                    "manual_review_reasons": " ".join(reasons),
                }
            )
    pd.DataFrame(suspicious_rows).to_csv(
        OUTPUT / "suspicious_samples_for_manual_review.csv",
        index=False,
    )
    split_audit = audit_splits()
    write_sample_sheet(records)

    summary = {
        "checkpoint": str((ROOT / "models" / "best_model.pth").relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(
            (ROOT / "models" / "best_model.pth").read_bytes()
        ).hexdigest(),
        "device": str(DEVICE),
        "evaluation_split": "validation",
        "validation_samples": len(records),
        "fruit": {
            "accuracy": fruit_report["accuracy"],
            "macro_f1": fruit_report["macro avg"]["f1-score"],
            "per_class": {
                label: {
                    "precision": fruit_report[label]["precision"],
                    "recall": fruit_report[label]["recall"],
                    "f1": fruit_report[label]["f1-score"],
                }
                for label in FRUIT_CLASSES
            },
            "lime_false_positives": [
                {"path": record["image_path"], "actual": record["fruit_actual"]}
                for record in records
                if record["fruit_predicted"] == "lime" and record["fruit_actual"] != "lime"
            ],
        },
        "quality": {
            "accuracy": quality_report["accuracy"],
            "macro_f1": quality_report["macro avg"]["f1-score"],
        },
        "split_audit": {
            "missing_files": len(split_audit["missing_files"]),
            "label_mismatches": len(split_audit["folder_vs_manifest_fruit_mismatches"]),
            "exact_cross_split_duplicates": len(split_audit["exact_duplicate_image_content_across_splits"]),
            "path_overlaps": len(split_audit["path_overlap_across_splits"]),
        },
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Reports written to: {OUTPUT}")


if __name__ == "__main__":
    main()
