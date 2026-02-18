"""Preprocessing for inference (consistent with training)."""

import numpy as np
from PIL import Image

from src.config import IMG_SIZE


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for inference.
    - Resize to IMG_SIZE
    - Normalize to [0, 1]
    - Add batch dimension
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {image.shape}")

    # Resize
    from PIL import Image as PILImage
    pil_img = PILImage.fromarray(image)
    pil_img = pil_img.resize((IMG_SIZE[1], IMG_SIZE[0]), PILImage.Resampling.BILINEAR)
    image = np.array(pil_img)

    # Normalize to [0, 1]
    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    return image
