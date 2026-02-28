"""
model.py — Plastic detection stub.

Replace detect_plastic() with your real model. The contract is:
    Input:  image   np.ndarray, shape (H, W, 3), dtype uint8, RGB colour order
    Output: mask    np.ndarray, shape (H, W),    dtype uint8, values 0 or 1
"""

import numpy as np
import cv2


def detect_plastic(image: np.ndarray) -> np.ndarray:
    """
    Detect plastic debris in a drone image.

    STUB IMPLEMENTATION: thresholds on brightness. Bright pixels (light-coloured
    debris against darker water) are treated as potential plastic. Swap this body
    out with a real segmentation model without touching app.py.

    Args:
        image: RGB image as a numpy array of shape (H, W, 3), dtype uint8.

    Returns:
        Binary mask of shape (H, W), dtype uint8.
        1 = plastic detected, 0 = background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Threshold: pixels brighter than 200/255 are candidate plastic
    _, mask = cv2.threshold(gray, 200, 1, cv2.THRESH_BINARY)

    # Remove isolated noise (salt) and fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask.astype(np.uint8)
