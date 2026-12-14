import numpy as np
import pytest
from PIL import Image

from scripts.evaluate_member_b_advanced import fit_config, inner_splits
from scripts.member_b_experimental_features import gradient_energies, measure_sharpness_features
from src.quality import measure_noise_aware_quality
from src.quality_features import haar_noise


def test_noise_variance_and_compensation_on_flat_gray():
    rng = np.random.default_rng(20261215)
    sigma = 9
    gray = (120 + rng.normal(0, sigma, (512, 512))).astype(np.float32)
    lap, tenengrad, brenner = gradient_energies(gray)
    assert lap == pytest.approx(20 * sigma**2, rel=0.04)
    assert tenengrad == pytest.approx(24 * sigma**2, rel=0.04)
    assert brenner == pytest.approx(4 * sigma**2, rel=0.04)
    haar, flat = haar_noise(gray)
    assert (haar, flat) == pytest.approx((sigma, sigma), rel=0.05)


def test_features_support_single_pixel_and_do_not_invent_detail():
    results = measure_sharpness_features(np.full((1, 1), 127, dtype=np.uint8))
    for key in ["lap", "lap_compensated", "lap_scale", "lap_multi_normalized", "tenengrad", "brenner"]:
        assert results[key] == 0
    assert results["noise_quality"] == 1


def test_advanced_selection_does_not_split_scene_or_calibrate_on_validation():
    scenes = [("a", "b"), ("c",), ("d",), ("e",), ("f",)]
    inner = inner_splits(scenes, set("abcdef"))
    assert len(inner) == 4
    assert any({"a", "b"} <= fold for fold in inner)
    with pytest.raises(ValueError, match="non-training"):
        fit_config([{"group_id": "validation"}], {"train": ([("01",), ("02",)], [])}, "lap")


def test_frozen_fusion_matches_experiment_formula_and_preserves_exposure():
    from scripts.evaluate_member_b_advanced import SOFT, score_row

    rng = np.random.default_rng(7)
    pixels = rng.integers(50, 210, (96, 128), dtype=np.uint8)
    scores = measure_noise_aware_quality(Image.fromarray(pixels))
    features = measure_sharpness_features(pixels)
    direct = score_row({**scores, **features}, "noise_fusion", SOFT)
    assert scores["quality_score"] == pytest.approx(direct["quality_score"])
    assert scores["exposure_score"] == direct["exposure_score"]
    assert scores["contrast_score"] == direct["contrast_score"]
