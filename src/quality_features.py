"""Noise estimation and subscore fusion for opt-in technical quality scoring."""

from math import exp, isfinite

import cv2
import numpy as np
from PIL import Image

from config.quality import NOISE_FUSIONS, QualityConfig


def resize_gray(gray: np.ndarray, edge: int, *, upscale: bool = False) -> np.ndarray:
    height, width = gray.shape
    ratio = edge / max(height, width)
    if ratio == 1 or (ratio > 1 and not upscale):
        return gray
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    method = cv2.INTER_LINEAR if ratio > 1 else cv2.INTER_AREA
    return cv2.resize(gray, size, interpolation=method)


def haar_noise(gray: np.ndarray) -> tuple[float, float]:
    """MAD of diagonal Haar detail and a smooth-patch estimate at the same scale."""
    height, width = gray.shape
    if min(height, width) < 4:
        return 0.0, 0.0
    image = gray[:height - height % 2, :width - width % 2].astype(np.float32)
    a, b, c, d = image[::2, ::2], image[::2, 1::2], image[1::2, ::2], image[1::2, 1::2]
    detail = (a - b - c + d) * 0.5
    sigma_haar = float(np.median(np.abs(detail - np.median(detail))) / 0.67449)
    lowpass = (a + b + c + d) * 0.25
    gx = cv2.Sobel(lowpass, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(lowpass, cv2.CV_32F, 0, 1)
    structure = cv2.blur(gx**2 + gy**2, (5, 5))
    plain = structure <= np.quantile(structure, 0.30)
    values = detail[plain]
    sigma_flat = float(np.median(np.abs(values - np.median(values))) / 0.67449)
    return sigma_haar, sigma_flat


def fuse_noise_scores(scores: dict[str, float], sigma: float, config: QualityConfig,
                      method: str) -> dict[str, float]:
    """Add a noise subscore and recompute the weighted quality score."""
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("Noise deviation must be finite and nonnegative")
    scores = scores.copy()
    weight, floor, scale = NOISE_FUSIONS[method]
    noise_score = 10 * exp(-((max(0, sigma - floor) / scale)**2))
    scores["structural_sharpness_score"] = scores["sharpness_score"]
    scores["noise_score"] = noise_score
    scores["sharpness_score"] = (1 - weight) * scores["structural_sharpness_score"] + weight * noise_score
    scores["quality_score"] = min(10.0, sum(config.weights[i] * scores[key] for i, key in enumerate(
        ("sharpness_score", "exposure_score", "contrast_score")
    )))
    return scores


def measure_noise_aware_quality(image: Image.Image) -> dict:
    """Compatibility entry point for the original opt-in E06 image scorer."""
    from src.quality import measure_noise_aware_quality as score

    return score(image)
