
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

TARGET_SIZE = (256, 256)

# Padding color: Black
PADDING_COLOR = (0, 0, 0)


# ==================================================
# LABEL MAPPINGS
# ==================================================

FRUIT_TO_IDX = {
    "apple": 0,
    "banana": 1,
    "guava": 2,
    "lime": 3,
    "orange": 4,
    "pomegranate": 5,
}

QUALITY_TO_IDX = {
    "good": 0,
    "mixed": 1,
    "bad": 2,
}


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

def resize_with_padding(
    image: Image.Image,
    target_size: tuple[int, int] = TARGET_SIZE,
    padding_color: tuple[int, int, int] = PADDING_COLOR,
) -> Image.Image:
    """
    Resize an image while preserving its aspect ratio.

    The resized image is placed in the center of a
    fixed-size canvas. Empty areas are filled with padding_color.

    Args:
        image: Original PIL image.
        target_size: Target (width, height).
        padding_color: RGB color used for padding.

    Returns:
        RGB PIL image with the requested dimensions.
    """

    # 1. Ensure RGB format
    image = image.convert("RGB")

    # 2. Read original dimensions
    original_width, original_height = image.size

    target_width, target_height = target_size

    if original_width <= 0 or original_height <= 0:
        raise ValueError(
            f"Invalid image dimensions: {image.size}"
        )

    # 3. Calculate scale while preserving aspect ratio
    scale = min(
        target_width / original_width,
        target_height / original_height,
    )

    # 4. Calculate new dimensions
    new_width = max(
        1,
        min(target_width, round(original_width * scale)),
    )

    new_height = max(
        1,
        min(target_height, round(original_height * scale)),
    )

    # 5. Resize the image
    resized_image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # 6. Create a fixed-size canvas
    canvas = Image.new(
        mode="RGB",
        size=target_size,
        color=padding_color,
    )

    # 7. Calculate center position
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2

    # 8. Place the resized image in the center
    canvas.paste(
        resized_image,
        (left, top),
    )

    return canvas


# ==================================================
# AGROGRADE DATASET
# ==================================================

class AgroGradeDataset(Dataset):

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Callable | None = None,
        project_root: str | Path = PROJECT_ROOT,
    ):
        """
        Initialize AgroGrade dataset.

        Args:
            manifest_path:
                Path to train.csv, validation.csv,
                test.csv or data_manifest.csv.

            transform:
                Optional image transformation.
                For example: ToTensor and Normalization.

            project_root:
                Root directory of the project.
        """

        # ------------------------------------------
        # 1. PROJECT ROOT
        # ------------------------------------------

        self.project_root = Path(project_root).resolve()

        # ------------------------------------------
        # 2. MANIFEST PATH
        # ------------------------------------------

        manifest_path = Path(manifest_path)

        if not manifest_path.is_absolute():
            manifest_path = self.project_root / manifest_path

        manifest_path = manifest_path.resolve()

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

        # ------------------------------------------
        # 3. LOAD MANIFEST
        # ------------------------------------------

        self.data = pd.read_csv(manifest_path)

        # ------------------------------------------
        # 4. VALIDATE REQUIRED COLUMNS
        # ------------------------------------------

        required_columns = {
            "image_path",
            "fruit",
            "quality",
        }

        missing_columns = (
            required_columns - set(self.data.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing manifest columns: {missing_columns}"
            )

        # ------------------------------------------
        # 5. CHECK EMPTY VALUES
        # ------------------------------------------

        if self.data[list(required_columns)].isna().any().any():
            raise ValueError(
                "Manifest contains missing values."
            )

        # Remove leading/trailing whitespace
        for column in required_columns:
            self.data[column] = (
                self.data[column].astype(str).str.strip()
            )

            if (self.data[column] == "").any():
                raise ValueError(
                    f"Empty values found in column: {column}"
                )

        # ------------------------------------------
        # 6. NORMALIZE LABELS
        # ------------------------------------------

        self.data["fruit"] = (
            self.data["fruit"].str.lower()
        )

        self.data["quality"] = (
            self.data["quality"].str.lower()
        )

        # ------------------------------------------
        # 7. VALIDATE FRUIT LABELS
        # ------------------------------------------

        unknown_fruits = (
            set(self.data["fruit"])
            - set(FRUIT_TO_IDX)
        )

        if unknown_fruits:
            raise ValueError(
                f"Unknown fruit labels: {unknown_fruits}"
            )

        # ------------------------------------------
        # 8. VALIDATE QUALITY LABELS
        # ------------------------------------------

        unknown_qualities = (
            set(self.data["quality"])
            - set(QUALITY_TO_IDX)
        )

        if unknown_qualities:
            raise ValueError(
                f"Unknown quality labels: {unknown_qualities}"
            )

        # ------------------------------------------
        # 9. SAVE TRANSFORM
        # ------------------------------------------

        self.transform = transform

        print(
            f"AgroGradeDataset loaded: {len(self.data)} images"
        )

    # ==================================================
    # DATASET LENGTH
    # ==================================================

    def __len__(self) -> int:
        """
        Return total number of images.
        """

        return len(self.data)

    # ==================================================
    # GET SINGLE IMAGE
    # ==================================================

    def __getitem__(
        self,
        index: int,
    ):
        """
        Load one image and return:

            image
            fruit_label
            quality_label
        """

        # ------------------------------------------
        # 1. GET ROW FROM MANIFEST
        # ------------------------------------------

        row = self.data.iloc[index]

        # ------------------------------------------
        # 2. GET IMAGE PATH
        # ------------------------------------------

        image_path = (
            self.project_root / row["image_path"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # ------------------------------------------
        # 3. LOAD IMAGE
        # ------------------------------------------

        try:
            with Image.open(image_path) as img:

                # Correct image orientation using EXIF
                image = ImageOps.exif_transpose(img)

                # Convert to RGB
                image = image.convert("RGB")

                # Resize and apply padding
                image = resize_with_padding(
                    image=image,
                    target_size=TARGET_SIZE,
                    padding_color=PADDING_COLOR,
                )

        except Exception as error:
            raise RuntimeError(
                f"Failed to process image: {image_path}"
            ) from error

        # ------------------------------------------
        # 4. APPLY OPTIONAL TRANSFORM
        # ------------------------------------------

        if self.transform is not None:
            image = self.transform(image)

        # ------------------------------------------
        # 5. ENCODE FRUIT LABEL
        # ------------------------------------------

        fruit_label = FRUIT_TO_IDX[
            row["fruit"]
        ]

        # ------------------------------------------
        # 6. ENCODE QUALITY LABEL
        # ------------------------------------------

        quality_label = QUALITY_TO_IDX[
            row["quality"]
        ]

        # ------------------------------------------
        # 7. RETURN IMAGE AND TWO TARGETS
        # ------------------------------------------

        return (
            image,
            fruit_label,
            quality_label,
        )
