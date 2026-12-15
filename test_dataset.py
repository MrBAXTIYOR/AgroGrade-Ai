
from pathlib import Path

from dataset import AgroGradeDataset


PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS = {
    "Train": {
        "path": PROJECT_ROOT / "data" / "splits" / "train.csv",
        "expected": 1260,
    },
    "Validation": {
        "path": PROJECT_ROOT / "data" / "splits" / "validation.csv",
        "expected": 270,
    },
    "Test": {
        "path": PROJECT_ROOT / "data" / "splits" / "test.csv",
        "expected": 270,
    },
}


def test_dataset(name, config):

    print(f"\nTesting {name} dataset...")

    dataset = AgroGradeDataset(
        manifest_path=config["path"]
    )

    # 1. Dataset size
    assert len(dataset) == config["expected"], (
        f"Incorrect dataset size: {len(dataset)}"
    )

    # 2. Test every image
    for index in range(len(dataset)):

        image, fruit_label, quality_label = dataset[index]

        # RGB check
        assert image.mode == "RGB", (
            f"Image {index} is not RGB: {image.mode}"
        )

        # Image dimensions check
        assert image.size == (256, 256), (
            f"Unexpected size: {image.size}"
        )

        # Fruit label check
        assert 0 <= fruit_label <= 5, (
            f"Invalid fruit label: {fruit_label}"
        )

        # Quality label check
        assert 0 <= quality_label <= 2, (
            f"Invalid quality label: {quality_label}"
        )

    print(f"Images checked: {len(dataset)}")
    print("RGB conversion: PASSED")
    print("Image dimensions: PASSED")
    print("Fruit labels: PASSED")
    print("Quality labels: PASSED")


def main():

    for name, config in SPLITS.items():
        test_dataset(name, config)

    print("\n" + "=" * 50)
    print("ALL DATASET TESTS PASSED!")
    print("=" * 50)


if __name__ == "__main__":
    main()
