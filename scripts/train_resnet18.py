import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import transforms

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from dataset import AgroGradeDataset, FRUIT_TO_IDX, QUALITY_TO_IDX
from app.services.resnet18 import IMAGENET_MEAN, IMAGENET_STD, ResNet18MultiTask


SEED = 42
BATCH_SIZE = 16
FRUIT_NAMES = list(FRUIT_TO_IDX)
QUALITY_NAMES = list(QUALITY_TO_IDX)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def image_transform(augment: bool) -> transforms.Compose:
    steps = []
    if augment:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10, fill=(0, 0, 0)),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10,
                    hue=0,
                ),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


def make_loaders(batch_size: int, augment: bool) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_dataset = AgroGradeDataset(
        ROOT / "data" / "splits" / "train.csv",
        transform=image_transform(augment),
        project_root=ROOT,
    )
    validation_dataset = AgroGradeDataset(
        ROOT / "data" / "splits" / "validation.csv",
        transform=image_transform(False),
        project_root=ROOT,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, validation_loader


def calculate_metrics(
    fruit_targets: list[int],
    fruit_predictions: list[int],
    quality_targets: list[int],
    quality_predictions: list[int],
) -> dict:
    return {
        "fruit": {
            "accuracy": float(accuracy_score(fruit_targets, fruit_predictions)),
            "precision_macro": float(
                precision_score(fruit_targets, fruit_predictions, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(fruit_targets, fruit_predictions, average="macro", zero_division=0)
            ),
            "macro_f1": float(
                f1_score(fruit_targets, fruit_predictions, average="macro", zero_division=0)
            ),
            "weighted_f1": float(
                f1_score(fruit_targets, fruit_predictions, average="weighted", zero_division=0)
            ),
            "classification_report": classification_report(
                fruit_targets,
                fruit_predictions,
                labels=list(range(len(FRUIT_NAMES))),
                target_names=FRUIT_NAMES,
                output_dict=True,
                zero_division=0,
            ),
        },
        "quality": {
            "accuracy": float(accuracy_score(quality_targets, quality_predictions)),
            "precision_macro": float(
                precision_score(quality_targets, quality_predictions, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(quality_targets, quality_predictions, average="macro", zero_division=0)
            ),
            "macro_f1": float(
                f1_score(quality_targets, quality_predictions, average="macro", zero_division=0)
            ),
            "weighted_f1": float(
                f1_score(quality_targets, quality_predictions, average="weighted", zero_division=0)
            ),
            "classification_report": classification_report(
                quality_targets,
                quality_predictions,
                labels=list(range(len(QUALITY_NAMES))),
                target_names=QUALITY_NAMES,
                output_dict=True,
                zero_division=0,
            ),
        },
    }


def validate(
    model: ResNet18MultiTask,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[dict, float, list[float]]:
    model.eval()
    fruit_targets: list[int] = []
    fruit_predictions: list[int] = []
    quality_targets: list[int] = []
    quality_predictions: list[int] = []
    total_loss = 0.0
    latency_samples: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, fruit_labels, quality_labels in loader:
            images = images.to(device, non_blocking=True)
            fruit_labels = fruit_labels.to(device, non_blocking=True)
            quality_labels = quality_labels.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                fruit_logits, quality_logits = model(images)
                loss = criterion(fruit_logits, fruit_labels) + criterion(
                    quality_logits, quality_labels
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_samples.append((time.perf_counter() - started) / len(images))
            total_loss += float(loss) * len(images)
            fruit_targets.extend(fruit_labels.cpu().tolist())
            fruit_predictions.extend(fruit_logits.argmax(dim=1).cpu().tolist())
            quality_targets.extend(quality_labels.cpu().tolist())
            quality_predictions.extend(quality_logits.argmax(dim=1).cpu().tolist())

    metrics = calculate_metrics(
        fruit_targets,
        fruit_predictions,
        quality_targets,
        quality_predictions,
    )
    metrics["combined_loss"] = total_loss / len(loader.dataset)
    return metrics, float(np.median(latency_samples)), latency_samples


def train_once(
    experiment: str,
    augment: bool,
    head_epochs: int,
    finetune_epochs: int,
    batch_size: int,
    seed: int,
) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    train_loader, validation_loader = make_loaders(batch_size, augment)
    model = ResNet18MultiTask(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    total_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    stages = [
        ("frozen_heads", head_epochs),
        ("finetune_layer4", finetune_epochs),
    ]
    history: list[dict] = []
    best_fruit_macro_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    global_epoch = 0

    for stage_name, epochs in stages:
        if epochs <= 0:
            continue
        model.set_stage("heads" if stage_name == "frozen_heads" else "finetune")
        if stage_name == "frozen_heads":
            optimizer = torch.optim.AdamW(
                list(model.fruit_classifier.parameters())
                + list(model.quality_classifier.parameters()),
                lr=1e-3,
                weight_decay=1e-4,
            )
        else:
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.backbone.layer4.parameters(), "lr": 1e-5},
                    {
                        "params": list(model.fruit_classifier.parameters())
                        + list(model.quality_classifier.parameters()),
                        "lr": 1e-4,
                    },
                ],
                weight_decay=1e-4,
            )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
        )

        for stage_epoch in range(epochs):
            global_epoch += 1
            model.train()
            if stage_name == "frozen_heads":
                model.backbone.eval()
            total_loss = 0.0
            fruit_targets: list[int] = []
            fruit_predictions: list[int] = []
            quality_targets: list[int] = []
            quality_predictions: list[int] = []

            for images, fruit_labels, quality_labels in train_loader:
                images = images.to(device, non_blocking=True)
                fruit_labels = fruit_labels.to(device, non_blocking=True)
                quality_labels = quality_labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    fruit_logits, quality_logits = model(images)
                    fruit_loss = criterion(fruit_logits, fruit_labels)
                    quality_loss = criterion(quality_logits, quality_labels)
                    loss = fruit_loss + quality_loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += float(loss.detach()) * len(images)
                fruit_targets.extend(fruit_labels.detach().cpu().tolist())
                fruit_predictions.extend(fruit_logits.detach().argmax(dim=1).cpu().tolist())
                quality_targets.extend(quality_labels.detach().cpu().tolist())
                quality_predictions.extend(quality_logits.detach().argmax(dim=1).cpu().tolist())

            scheduler.step()
            train_metrics = calculate_metrics(
                fruit_targets,
                fruit_predictions,
                quality_targets,
                quality_predictions,
            )
            train_metrics["combined_loss"] = total_loss / len(train_loader.dataset)
            validation_metrics, median_batch_latency, _ = validate(
                model,
                validation_loader,
                device,
                amp_enabled,
            )
            record = {
                "epoch": global_epoch,
                "stage": stage_name,
                "stage_epoch": stage_epoch + 1,
                "train": train_metrics,
                "validation": validation_metrics,
                "validation_median_batch_latency_seconds_per_image": median_batch_latency,
            }
            history.append(record)
            print(
                f"{experiment} epoch {global_epoch} ({stage_name}): "
                f"val fruit macro-F1={validation_metrics['fruit']['macro_f1']:.4f}, "
                f"quality macro-F1={validation_metrics['quality']['macro_f1']:.4f}, "
                f"val acc={validation_metrics['fruit']['accuracy']:.4f}/"
                f"{validation_metrics['quality']['accuracy']:.4f}",
                flush=True,
            )
            if validation_metrics["fruit"]["macro_f1"] > best_fruit_macro_f1:
                best_fruit_macro_f1 = validation_metrics["fruit"]["macro_f1"]
                best_epoch = global_epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError("Training completed without a validation checkpoint")

    model.load_state_dict(best_state)
    model.to(device)
    best_metrics, latency_per_image, latency_samples = validate(
        model,
        validation_loader,
        device,
        amp_enabled,
    )
    elapsed = time.perf_counter() - total_started
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    result = {
        "experiment": experiment,
        "augmentation": augment,
        "seed": seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "mixed_precision": amp_enabled,
        "batch_size": batch_size,
        "head_epochs": head_epochs,
        "finetune_epochs": finetune_epochs,
        "best_validation_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "training_seconds": elapsed,
        "total_parameters": total_parameters,
        "trainable_parameters_after_finetune": trainable_parameters,
        "validation_median_inference_seconds_per_image": latency_per_image,
        "validation_inference_batch_latency_samples_seconds_per_image": latency_samples,
        "peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "history": history,
    }
    return {"result": result, "state_dict": best_state}


def run_experiment(
    augmentation: str,
    head_epochs: int = 5,
    finetune_epochs: int = 10,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> dict:
    if augmentation not in {"none", "light"}:
        raise ValueError("augmentation must be 'none' or 'light'")
    if batch_size not in {8, 16}:
        raise ValueError("batch_size must be 16 or 8")

    experiment = f"resnet18_{augmentation}_aug"
    use_augmentation = augmentation == "light"
    try:
        output = train_once(
            experiment,
            use_augmentation,
            head_epochs,
            finetune_epochs,
            batch_size,
            seed,
        )
    except torch.cuda.OutOfMemoryError:
        if not torch.cuda.is_available() or batch_size == 8:
            raise
        torch.cuda.empty_cache()
        print("CUDA out of memory at batch size 16; restarting reproducibly with batch size 8.", flush=True)
        output = train_once(
            experiment,
            use_augmentation,
            head_epochs,
            finetune_epochs,
            8,
            seed,
        )

    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports" / "resnet18" / experiment
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"{experiment}_candidate.pth"
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing experiment checkpoint: {checkpoint_path}"
        )
    torch.save(output["state_dict"], checkpoint_path)
    result = output["result"]
    result["checkpoint"] = str(checkpoint_path.relative_to(ROOT))
    (reports_dir / "training_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (reports_dir / "preprocessing.json").write_text(
        json.dumps(
            {
                "target_size": [256, 256],
                "aspect_ratio": "preserved",
                "padding": "centered black",
                "resize": "PIL Image.Resampling.LANCZOS",
                "tensor": "float32 RGB CHW divided by 255",
                "normalization": {
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                },
                "training_augmentation": (
                    {
                        "horizontal_flip_probability": 0.5,
                        "rotation_degrees": [-10, 10],
                        "brightness": 0.15,
                        "contrast": 0.15,
                        "saturation": 0.10,
                        "hue": 0,
                    }
                    if use_augmentation
                    else None
                ),
                "validation_inference_augmentation": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Candidate checkpoint: {checkpoint_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmentation", choices=("none", "light"), required=True)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, choices=(8, 16), default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = run_experiment(
        args.augmentation,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "experiment": result["experiment"],
                "checkpoint": result["checkpoint"],
                "best_validation_epoch": result["best_validation_epoch"],
                "fruit_macro_f1": result["best_validation_metrics"]["fruit"]["macro_f1"],
                "quality_macro_f1": result["best_validation_metrics"]["quality"]["macro_f1"],
                "training_seconds": result["training_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
