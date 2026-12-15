"""Historical gradient and scale measurements used by the offline experiments."""

from math import exp, sqrt
from time import perf_counter

import cv2
import numpy as np

from src.quality_features import haar_noise, resize_gray


def gradient_energies(gray):
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    source = gray.astype(np.float32)
    dx = source[:, 2:] - source[:, :-2]
    dy = source[2:, :] - source[:-2, :]
    brenner = sum(float(np.mean(delta**2)) for delta in (dx, dy) if delta.size)
    return float(np.var(lap, dtype=np.float64)), float(np.mean(gx**2 + gy**2)), brenner


def measure_sharpness_features(gray):
    """Return fixed features and component timings without learning from other images."""
    started = perf_counter()
    base = resize_gray(gray, 512)
    lap, tenengrad, brenner = gradient_energies(base)
    base_time = (perf_counter() - started) * 1000
    started = perf_counter()
    sigma_haar, sigma_flat = haar_noise(base)
    noise_time = (perf_counter() - started) * 1000
    started = perf_counter()
    denoised = cv2.bilateralFilter(base, 5, 14, 1.5)
    lap_denoise = float(cv2.Laplacian(denoised, cv2.CV_64F).var())
    denoise_time = (perf_counter() - started) * 1000
    started = perf_counter()
    fixed = base if max(gray.shape) >= 512 else resize_gray(gray, 512, upscale=True)
    lap_fixed = lap if fixed is base else float(cv2.Laplacian(fixed, cv2.CV_64F).var())
    coarse = resize_gray(base, 256)
    lap_coarse = float(cv2.Laplacian(coarse, cv2.CV_64F).var())
    _, sigma_coarse = haar_noise(coarse)
    # Second derivative energy changes with the fourth power of sampling pitch.
    pitch = max(coarse.shape) / max(base.shape)
    coarse_normalized = lap_coarse * pitch**4
    corrected = max(0, lap - 20 * sigma_flat**2)
    corrected_coarse = max(0, lap_coarse - 20 * sigma_coarse**2) * pitch**4
    return {
        "lap": lap, "lap_denoise": lap_denoise, "sigma_haar": sigma_haar, "sigma_flat": sigma_flat,
        "lap_haar": max(0, lap - 20 * sigma_haar**2), "lap_compensated": corrected,
        "noise_quality": exp(-((sigma_flat / 12)**2)), "lap_fixed": lap_fixed,
        "lap_multi": sqrt(lap * lap_coarse), "lap_scale": (lap + coarse_normalized) / 2,
        "lap_multi_normalized": sqrt(lap * coarse_normalized),
        "comp_multi": sqrt(corrected * corrected_coarse), "tenengrad": tenengrad, "brenner": brenner,
        "ten_comp": max(0, tenengrad - 24 * sigma_flat**2),
        "brenner_comp": max(0, brenner - 4 * sigma_flat**2),
        "base_ms": base_time, "noise_ms": noise_time, "denoise_ms": denoise_time,
        "scale_ms": (perf_counter() - started) * 1000,
    }
