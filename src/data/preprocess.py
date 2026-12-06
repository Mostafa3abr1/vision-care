"""Image preprocessing and medically safe transforms for retinal fundus images."""

from typing import Tuple
import numpy as np
from PIL import Image, ImageOps


def crop_black_borders(image: Image.Image, threshold: int = 10) -> Image.Image:
    """Crop dark background borders around the circular fundus field of view.

    Standardizes images across different cameras/datasets (ODIR, APTOS, REFUGE)
    so models do not shortcut on camera border artifacts.
    """
    arr = np.asarray(image.convert("RGB"))
    # Mean intensity across RGB channels
    gray = arr.mean(axis=2)
    mask = gray > threshold
    if not mask.any():
        return image

    coords = np.argwhere(mask)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    return image.crop((int(x_min), int(y_min), int(x_max), int(y_max)))


def pad_to_square(image: Image.Image, fill: Tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    """Pad an image symmetrically to a square aspect ratio without distorting anatomy."""
    w, h = image.size
    max_side = max(w, h)
    pad_left = (max_side - w) // 2
    pad_top = (max_side - h) // 2
    pad_right = max_side - w - pad_left
    pad_bottom = max_side - h - pad_top
    return ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill)


def preprocess_fundus(image: Image.Image, image_size: int = 224) -> Image.Image:
    """Apply standardized fundus preprocessing: border crop -> square pad -> resize."""
    cropped = crop_black_borders(image)
    squared = pad_to_square(cropped)
    return squared.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
