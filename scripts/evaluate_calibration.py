import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import AgroGradeDataset
from backend.app.services.model_service import ModelService


OUTPUT_DIR = ROOT / "reports" / "calibration"
ECE_BINS = 15
BATCH_SIZE = 32


def collect_logits(
    split_name: str,
    model_service: ModelService,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = AgroGradeDataset(
        manifest_path=ROOT / "data" / "splits" / f"{split_name}.csv",
        project_root=ROOT,
    )
    fruit_logits: list[torch.Tensor] = []
    quality_logits: list[torch.Tensor] = []
    fruit_targets: list[int] = []
    quality_targets: list[int] = []
    batch: list[np.ndarray] = []

    def infer_batch(images: list[np.ndarray]) -> None:
        tensor = torch.from_numpy(np.stack(images)).to(
            device=model_service.device,
            dtype=torch.float32,
        )
        with torch.inference_mode():
            fruit_output, quality_output = model_service.model(tensor)
        fruit_logits.append(fruit_output.detach().cpu())
        quality_logits.append(quality_output.detach().cpu())

    for index in range(len(dataset)):
        image, fruit_target, quality_target = dataset[index]
        if not isinstance(image, Image.Image):
            raise TypeError("Expected PIL images from the existing dataset")
        array = np.asarray(image, dtype=np.float32) / 255.0
        batch.append(np.ascontiguousarray(array.transpose(2, 0, 1)))
        fruit_targets.append(fruit_target)
        quality_targets.append(quality_target)
        if len(batch) == BATCH_SIZE:
            infer_batch(batch)
            batch.clear()

    if batch:
        infer_batch(batch)

    return (
        torch.cat(fruit_logits),
        torch.tensor(fruit_targets, dtype=torch.long),
        torch.cat(quality_logits),
        torch.tensor(quality_targets, dtype=torch.long),
    )


def metrics(logits: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> dict:
    probabilities = torch.softmax(logits / temperature, dim=1)
    predictions = probabilities.argmax(dim=1)
    confidence = probabilities.max(dim=1).values
    correct = predictions.eq(targets)
    one_hot = F.one_hot(targets, num_classes=probabilities.shape[1]).float()
    brier = (probabilities - one_hot).pow(2).sum(dim=1).mean()
    ece = torch.zeros((), dtype=torch.float32)

    boundaries = torch.linspace(0, 1, ECE_BINS + 1)
    for bin_index in range(ECE_BINS):
        lower = boundaries[bin_index]
        upper = boundaries[bin_index + 1]
        in_bin = (confidence > lower) & (confidence <= upper)
        if in_bin.any():
            average_accuracy = correct[in_bin].float().mean()
            average_confidence = confidence[in_bin].mean()
            ece += in_bin.float().mean() * (average_accuracy - average_confidence).abs()

    return {
        "accuracy": float(correct.float().mean()),
        "negative_log_likelihood": float(F.cross_entropy(logits / temperature, targets)),
        "multiclass_brier_score": float(brier),
        "expected_calibration_error": float(ece),
    }


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    log_temperature = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.clamp(-4, 4).exp()
        loss = F.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().clamp(-4, 4).exp())


def save_reliability_diagram(
    logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    title: str,
    output_path: Path,
) -> None:
    baseline = torch.softmax(logits, dim=1)
    calibrated = torch.softmax(logits / temperature, dim=1)
    values = []
    for probabilities in (baseline, calibrated):
        confidence, prediction = probabilities.max(dim=1)
        accuracy = prediction.eq(targets)
        bin_confidence: list[float] = []
        bin_accuracy: list[float] = []
        edges = torch.linspace(0, 1, ECE_BINS + 1)
        for index in range(ECE_BINS):
            selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
            if selected.any():
                bin_confidence.append(float(confidence[selected].mean()))
                bin_accuracy.append(float(accuracy[selected].float().mean()))
        values.append((bin_confidence, bin_accuracy))

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.plot(*values[0], marker="o", label="Original softmax")
    axis.plot(*values[1], marker="o", label=f"Temperature-scaled (T={temperature:.3f})")
    axis.set(title=title, xlabel="Mean predicted score", ylabel="Observed accuracy")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def evaluate_head(
    name: str,
    validation_logits: torch.Tensor,
    validation_targets: torch.Tensor,
    test_logits: torch.Tensor,
    test_targets: torch.Tensor,
) -> dict:
    temperature = fit_temperature(validation_logits, validation_targets)
    validation_before = metrics(validation_logits, validation_targets)
    validation_after = metrics(validation_logits, validation_targets, temperature)
    accepted = (
        validation_after["negative_log_likelihood"]
        < validation_before["negative_log_likelihood"]
        and validation_after["multiclass_brier_score"]
        < validation_before["multiclass_brier_score"]
        and validation_after["expected_calibration_error"]
        < validation_before["expected_calibration_error"]
    )
    test_before = metrics(test_logits, test_targets)
    test_after = metrics(test_logits, test_targets, temperature)
    save_reliability_diagram(
        validation_logits,
        validation_targets,
        temperature,
        f"{name.title()} reliability — validation split",
        OUTPUT_DIR / f"{name}_reliability.png",
    )
    return {
        "temperature_fitted_on": "validation",
        "temperature": temperature,
        "validation": {
            "original_softmax": validation_before,
            "temperature_scaled": validation_after,
        },
        "accepted_candidate": accepted,
        "test_final_evaluation": {
            "original_softmax": test_before,
            "temperature_scaled": test_after,
            "all_calibration_metrics_improved": all(
                test_after[metric] < test_before[metric]
                for metric in (
                    "negative_log_likelihood",
                    "multiclass_brier_score",
                    "expected_calibration_error",
                )
            ),
        },
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_service = ModelService()
    model_service.load()

    validation = collect_logits("validation", model_service)
    test = collect_logits("test", model_service)
    results = {
        "model_checkpoint": str(model_service.checkpoint_path.relative_to(ROOT)),
        "device": str(model_service.device),
        "ece_bins": ECE_BINS,
        "deployment": "Temperature scaling is not applied automatically by the API.",
        "fruit": evaluate_head(
            "fruit",
            validation[0],
            validation[1],
            test[0],
            test[1],
        ),
        "quality": evaluate_head(
            "quality",
            validation[2],
            validation[3],
            test[2],
            test[3],
        ),
    }
    results["overall_calibration_candidate_accepted"] = (
        results["fruit"]["accepted_candidate"]
        and results["quality"]["accepted_candidate"]
    )

    output_path = OUTPUT_DIR / "calibration_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if results["overall_calibration_candidate_accepted"]:
        parameters_path = ROOT / "models" / "calibration.json"
        parameters_path.write_text(
            json.dumps(
                {
                    "fruit_temperature": results["fruit"]["temperature"],
                    "quality_temperature": results["quality"]["temperature"],
                    "fit_split": "validation",
                    "deployed": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(json.dumps(results, indent=2))
    print(f"Calibration report: {output_path}")
    print(f"Reliability diagrams: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
