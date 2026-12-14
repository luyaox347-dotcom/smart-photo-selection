"""Experimental subject-region sharpness, loaded only when requested."""

from math import isfinite

import cv2
import numpy as np


def measure_subject_sharpness(gray: np.ndarray, laplacian: np.ndarray) -> tuple[float | None, str]:
    """Reuse A's existing face and saliency detection at the global scale."""
    from src.cropping import _detect_faces_cascade, _detect_faces_yunet, _saliency_center

    height, width = gray.shape
    if min(width, height) < 64:
        return None, "global"
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    try:
        try:
            faces = _detect_faces_yunet(bgr)
        except (RuntimeError, OSError, cv2.error):
            faces = _detect_faces_cascade(bgr)
        regions = []
        for x, y, w, h in faces:
            region = laplacian[max(0, y):min(height, y + h), max(0, x):min(width, x + w)]
            if min(region.shape) >= 24:
                regions.append(region)
        if regions:
            return float(max(regions, key=lambda roi: roi.size).var()), "face"
        x, y, method = _saliency_center(bgr)
    except (RuntimeError, OSError, cv2.error):
        return None, "global"
    if method != "spectral_residual" or not all(map(isfinite, (x, y))):
        return None, "global"
    w, h = width // 2, height // 2
    left = max(0, min(width - w, round(x - w / 2)))
    top = max(0, min(height - h, round(y - h / 2)))
    return float(laplacian[top:top + h, left:left + w].var()), "saliency"
