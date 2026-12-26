"""Image I/O and preprocessing for registration and verification."""

import cv2
import numpy as np
from PIL import Image


def read_rgb(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f"Expected a 256 x 256 crop, got {image.size}.")
        return np.array(image.convert("RGB"))


def grayscale(rgb):
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 array with shape (256,256,3).")
    small = cv2.resize(rgb.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def center_rgb(rgb):
    offsets = np.arange(256) - 127.5
    inside = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= 112**2
    return np.rint(rgb[inside].mean(0)).astype(np.uint8)
