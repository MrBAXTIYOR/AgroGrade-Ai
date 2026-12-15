from io import BytesIO

import numpy as np
from PIL import Image, ImageOps


TARGET_SIZE = (256, 256)
PADDING_COLOR = (0, 0, 0)


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    with Image.open(BytesIO(file_bytes)) as source:
        source.load()
        oriented = ImageOps.exif_transpose(source)
        try:
            image = oriented.convert("RGB")
        finally:
            if oriented is not source:
                oriented.close()

    try:
        original_width, original_height = image.size
        target_width, target_height = TARGET_SIZE
        scale = min(target_width / original_width, target_height / original_height)
        new_width = max(1, min(target_width, round(original_width * scale)))
        new_height = max(1, min(target_height, round(original_height * scale)))

        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        try:
            canvas = Image.new("RGB", TARGET_SIZE, PADDING_COLOR)
            try:
                left = (target_width - new_width) // 2
                top = (target_height - new_height) // 2
                canvas.paste(resized, (left, top))
                array = np.asarray(canvas, dtype=np.float32) / 255.0
                return np.ascontiguousarray(array.transpose(2, 0, 1))[None, ...]
            finally:
                canvas.close()
        finally:
            resized.close()
    finally:
        image.close()
