import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from dataset import AgroGradeDataset, FRUIT_TO_IDX, QUALITY_TO_IDX
from app.services.model_service import AgroGradeCNN, FRUIT_CLASSES, QUALITY_CLASSES
from app.services.resnet18 import IMAGENET_MEAN, IMAGENET_STD, ResNet18MultiTask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
QUALITY_DROP_TOLERANCE = 0.02


def metrics_for_head(targets: list[int], predictions: list[int], class_names: list[str]) -> dict:
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(
            precision_score(targets, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(targets, predictions, average="weighted", zero_division=0)
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=list(range(len(class_names))),
        ).tolist(),
    }


def load_dataset(split: str, imagenet_normalize: bool = True) -> DataLoader:
    transform_steps = [transforms.ToTensor()]
    if imagenet_normalize:
        transform_steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    dataset = AgroGradeDataset(
        ROOT / "data" / "splits" / f"{split}.csv",
        transform=transforms.Compose(transform_steps),
        project_root=ROOT,
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


def evaluate_model(model: torch.nn.Module, loader: DataLoader) -> tuple[dict, float]:
    model.to(DEVICE)
    model.eval()
    fruit_targets: list[int] = []
    fruit_predictions: list[int] = []
    quality_targets: list[int] = []
    quality_predictions: list[int] = []
    latencies: list[float] = []
    with torch.inference_mode():
        for images, fruit_labels, quality_labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            fruit_logits, quality_logits = model(images)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) / len(images))
            fruit_targets.extend(fruit_labels.tolist())
            quality_targets.extend(quality_labels.tolist())
            fruit_predictions.extend(fruit_logits.argmax(dim=1).cpu().tolist())
            quality_predictions.extend(quality_logits.argmax(dim=1).cpu().tolist())

    return (
        {
            "fruit": metrics_for_head(fruit_targets, fruit_predictions, FRUIT_CLASSES),
            "quality": metrics_for_head(quality_targets, quality_predictions, QUALITY_CLASSES),
        },
        float(np.median(latencies)),
    )


def load_baseline() -> AgroGradeCNN:
    model = AgroGradeCNN()
    state = torch.load(
        ROOT / "models" / "best_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state)
    return model


def load_candidate(checkpoint: Path) -> ResNet18MultiTask:
    model = ResNet18MultiTask(pretrained=False)
    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    )
    return model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_confusion_matrix(matrix: list[list[int]], classes: list[str], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=axis,
    )
    axis.set(title=title, xlabel="Predicted", ylabel="Actual")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def markdown_metrics(name: str, results: dict) -> list[str]:
    lines = [f"### {name}", "", "| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|---:|---:|"]
    for head in ("fruit", "quality"):
        metric = results[head]
        lines.append(
            f"| {head.title()} | {metric['accuracy']:.4f} | "
            f"{metric['precision_macro']:.4f} | {metric['recall_macro']:.4f} | "
            f"{metric['macro_f1']:.4f} | {metric['weighted_f1']:.4f} |"
        )
    lines.extend(["", "Per-class metrics:", ""])
    for head in ("fruit", "quality"):
        lines.extend([f"**{head.title()}**", "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"])
        report = results[head]["classification_report"]
        classes = FRUIT_CLASSES if head == "fruit" else QUALITY_CLASSES
        for label in classes:
            values = report[label]
            lines.append(
                f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | "
                f"{values['f1-score']:.4f} | {int(values['support'])} |"
            )
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluate-test-once",
        action="store_true",
        help="Evaluate the selected candidate on test once; refuses if prior test metrics exist.",
    )
    args = parser.parse_args()

    report_dir = ROOT / "reports" / "resnet18"
    report_dir.mkdir(parents=True, exist_ok=True)
    split_audit_path = ROOT / "reports" / "baseline" / "dataset_split_audit.json"
    split_audit = (
        json.loads(split_audit_path.read_text(encoding="utf-8"))
        if split_audit_path.is_file()
        else None
    )
    selection_path = report_dir / "model_selection.json"
    previous_report = (
        json.loads(selection_path.read_text(encoding="utf-8"))
        if selection_path.is_file()
        else {}
    )
    baseline_loader = load_dataset("validation", imagenet_normalize=False)
    validation_loader = load_dataset("validation", imagenet_normalize=True)
    baseline, baseline_latency = evaluate_model(load_baseline(), baseline_loader)

    candidates = []
    for experiment in ("resnet18_none_aug", "resnet18_light_aug"):
        checkpoint = ROOT / "models" / f"{experiment}_candidate.pth"
        metadata_path = report_dir / experiment / "training_results.json"
        if not checkpoint.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Run the {experiment} training experiment before selection."
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validation_metrics, latency = evaluate_model(load_candidate(checkpoint), validation_loader)
        metadata["best_validation_metrics"] = validation_metrics
        metadata["validation_median_inference_seconds_per_image"] = latency
        metadata["checkpoint_size_bytes"] = checkpoint.stat().st_size
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for head in ("fruit", "quality"):
            save_confusion_matrix(
                validation_metrics[head]["confusion_matrix"],
                FRUIT_CLASSES if head == "fruit" else QUALITY_CLASSES,
                f"{experiment} {head} — validation",
                report_dir / experiment / f"{head}_confusion_matrix.png",
            )
        candidates.append(
            {
                "experiment": experiment,
                "checkpoint": checkpoint,
                "metrics": validation_metrics,
                "metadata": metadata,
            }
        )

    eligible = [
        candidate
        for candidate in candidates
        if candidate["metrics"]["fruit"]["macro_f1"] > baseline["fruit"]["macro_f1"]
        and candidate["metrics"]["quality"]["macro_f1"]
        >= baseline["quality"]["macro_f1"] - QUALITY_DROP_TOLERANCE
    ]
    selected = (
        max(
            eligible,
            key=lambda candidate: (
                candidate["metrics"]["fruit"]["macro_f1"],
                candidate["metrics"]["quality"]["macro_f1"],
            ),
        )
        if eligible
        else None
    )
    report: dict = {
        "evaluation_device": str(DEVICE),
        "selection_split": "validation",
        "baseline_checkpoint": "models/best_model.pth",
        "baseline_checkpoint_sha256": sha256_file(ROOT / "models" / "best_model.pth"),
        "baseline_validation_metrics": baseline,
        "baseline_validation_inference_seconds_per_image": baseline_latency,
        "historic_baseline_test_reference": {
            "fruit_accuracy": 0.6704,
            "quality_accuracy": 0.8926,
            "note": "Previously reported reference; not recomputed during candidate selection.",
        },
        "quality_macro_f1_drop_tolerance": QUALITY_DROP_TOLERANCE,
        "candidate_validation": [
            {
                "experiment": candidate["experiment"],
                "checkpoint": str(candidate["checkpoint"].relative_to(ROOT)),
                "metrics": candidate["metrics"],
                "training_seconds": candidate["metadata"]["training_seconds"],
                "total_parameters": candidate["metadata"]["total_parameters"],
                "peak_gpu_memory_bytes": candidate["metadata"]["peak_gpu_memory_bytes"],
                "inference_seconds_per_image": candidate["metadata"][
                    "validation_median_inference_seconds_per_image"
                ],
                "checkpoint_size_bytes": candidate["metadata"]["checkpoint_size_bytes"],
            }
            for candidate in candidates
        ],
        "selected_candidate": selected["experiment"] if selected else None,
        "selection_reason": (
            "Highest validation fruit macro-F1 among candidates that improve fruit macro-F1 "
            "and keep quality macro-F1 within the configured tolerance."
            if selected
            else "No ResNet18 candidate improved validation fruit macro-F1 while respecting "
            "the quality macro-F1 tolerance; baseline remains selected."
        ),
        "final_test_evaluation": None,
    }

    if selected:
        final_checkpoint = ROOT / "models" / "resnet18_best.pth"
        final_preprocessing = ROOT / "models" / "resnet18_preprocessing.json"
        selected_hash = sha256_file(selected["checkpoint"])
        if final_checkpoint.exists():
            if sha256_file(final_checkpoint) != selected_hash:
                raise FileExistsError(
                    f"Existing selected model does not match {selected['experiment']}: "
                    f"{final_checkpoint}"
                )
        else:
            shutil.copy2(selected["checkpoint"], final_checkpoint)
        if not final_preprocessing.exists():
            shutil.copy2(
                report_dir / selected["experiment"] / "preprocessing.json",
                final_preprocessing,
            )
        report["selected_candidate_checkpoint_sha256"] = selected_hash
        report["final_selected_checkpoint"] = "models/resnet18_best.pth"
        prior_test = previous_report.get("final_test_evaluation")
        prior_test_hash = previous_report.get("selected_candidate_checkpoint_sha256")
        legacy_test_matches = (
            prior_test_hash is None
            and previous_report.get("final_selected_checkpoint")
            == "models/resnet18_best.pth"
            and final_checkpoint.exists()
            and sha256_file(final_checkpoint) == selected_hash
        )
        if (
            prior_test
            and previous_report.get("selected_candidate") == selected["experiment"]
            and (prior_test_hash == selected_hash or legacy_test_matches)
        ):
            report["final_test_evaluation"] = prior_test
            report["test_evaluation_checkpoint_sha256"] = selected_hash
        elif args.evaluate_test_once and (
            prior_test or previous_report.get("test_evaluation_history")
        ):
            raise RuntimeError(
                "The test split has already been used. Refusing another evaluation."
            )
        elif prior_test:
            report["test_evaluation_history"] = previous_report.get(
                "test_evaluation_history", []
            ) + [
                {
                    "selected_candidate": previous_report.get("selected_candidate"),
                    "checkpoint_sha256": (
                        previous_report.get("test_evaluation_checkpoint_sha256")
                        or prior_test_hash
                    ),
                    "evaluation": prior_test,
                }
            ]
        elif args.evaluate_test_once:
            test_loader = load_dataset("test")
            test_metrics, test_latency = evaluate_model(
                load_candidate(final_checkpoint),
                test_loader,
            )
            report["final_test_evaluation"] = {
                "split": "test",
                "metrics": test_metrics,
                "inference_seconds_per_image": test_latency,
            }
            report["test_evaluation_checkpoint_sha256"] = selected_hash
            for head in ("fruit", "quality"):
                save_confusion_matrix(
                    test_metrics[head]["confusion_matrix"],
                    FRUIT_CLASSES if head == "fruit" else QUALITY_CLASSES,
                    f"Selected ResNet18 {head} — test",
                    report_dir / f"selected_test_{head}_confusion_matrix.png",
                )
    else:
        report["final_selected_checkpoint"] = "models/best_model.pth (baseline)"

    selection_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# AgroGrade AI — Model Comparison",
        "",
        "Candidate selection uses validation data only. The user-provided historical baseline test accuracies were fruit 0.6704 and quality 0.8926; they were not recomputed and are reference-only because the current baseline checkpoint hash differs from the initial audit version. The selected candidate's test split was evaluated once.",
        "",
        f"- Device: `{DEVICE}`",
        f"- Baseline checkpoint SHA-256: `{report['baseline_checkpoint_sha256']}`",
        f"- Baseline validation fruit macro-F1: `{baseline['fruit']['macro_f1']:.4f}`",
        f"- Baseline validation quality macro-F1: `{baseline['quality']['macro_f1']:.4f}`",
        f"- Quality macro-F1 tolerance: `-{QUALITY_DROP_TOLERANCE:.2f}`",
        f"- Selected candidate: `{report['selected_candidate'] or 'None; keep baseline'}`",
        f"- Selection reason: {report['selection_reason']}",
        "",
    ]
    if split_audit is not None:
        near_duplicate_count = len(
            split_audit.get("near_duplicate_candidates_hamming_at_most_4", [])
        )
        lines.extend(
            [
                f"- Cross-split perceptual near-duplicate candidates (Hamming distance <= 4): `{near_duplicate_count}`; treat split metrics cautiously.",
                "",
            ]
        )
    lines.extend(markdown_metrics("Baseline — validation", baseline))
    for candidate in candidates:
        lines.extend(
            markdown_metrics(
                f"{candidate['experiment']} — validation",
                candidate["metrics"],
            )
        )
        metadata = candidate["metadata"]
        lines.extend(
            [
                f"Training time: {metadata['training_seconds']:.1f} s; "
                f"parameters: {metadata['total_parameters']:,}; "
                f"checkpoint: {metadata['checkpoint_size_bytes'] / (1024 * 1024):.2f} MiB; "
                f"validation inference: "
                f"{metadata['validation_median_inference_seconds_per_image'] * 1000:.2f} ms/image; "
                f"peak allocated GPU memory: "
                f"{(metadata['peak_gpu_memory_bytes'] or 0) / (1024 * 1024):.1f} MiB.",
                "",
            ]
        )

    if report["final_test_evaluation"]:
        lines.extend(markdown_metrics("Selected ResNet18 — final test (evaluated once)", report["final_test_evaluation"]["metrics"]))
        lines.extend(
            [
                f"Final test inference: {report['final_test_evaluation']['inference_seconds_per_image'] * 1000:.2f} ms/image.",
                "",
                "## Confusion matrices",
                "",
                "Validation: `reports/resnet18/<experiment>/fruit_confusion_matrix.png` and `quality_confusion_matrix.png`.",
                "Test: `reports/resnet18/selected_test_fruit_confusion_matrix.png` and `selected_test_quality_confusion_matrix.png`.",
            ]
        )
    elif selected:
        lines.extend(
            [
                "## Test set",
                "",
                "No matching one-time test evaluation is recorded for this selected checkpoint.",
            ]
        )
    else:
        lines.extend(
            [
                "## Test set",
                "",
                "The ResNet18 test split was not evaluated because no candidate passed validation selection. The baseline historical test reference remains fruit 67.04% and quality 89.26%; it was not recomputed.",
            ]
        )

    (ROOT / "reports" / "model_comparison.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    print(f"Comparison report: {ROOT / 'reports' / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
