"""Cache real-image features and score controlled local perturbation copies."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG
from scripts.evaluate_member_b_quality import write_json
from scripts.run_member_b_optimization import baseline_rows
from scripts.member_b_experimental_features import measure_sharpness_features
from src.quality import _luminance, _measure_image, measure_noise_aware_quality, score_quality_metrics

NOISE_SEEDS = (20261215, 20261216, 20261217)


def read_real_rows(cache):
    results = baseline_rows(cache)
    for row in results:
        original = Path(row["original_path"])
        if hashlib.sha256(original.read_bytes()).hexdigest()[:8] != row["image_id"].rsplit("__", 1)[-1]:
            raise ValueError(f"Source bytes changed after E00: {original}")
        if row["status"] != "success":
            continue
        started = perf_counter()
        with Image.open(row["image_path"]) as image:
            gray = _luminance(image, DEFAULT_QUALITY_CONFIG)
        row["feature_read_ms"] = (perf_counter() - started) * 1000
        row.update(measure_sharpness_features(gray))
    return results


def perturbations(robust):
    """Reuse every historical variant and add two noise seeds and local blur."""
    for directory in sorted((robust / "copies").iterdir()):
        group = directory.name
        for path in sorted(directory.glob("*.png")):
            kind, level = path.stem.rsplit("_", 1)
            with Image.open(path) as source:
                image = source.copy()
            yield group, kind, level, NOISE_SEEDS[0] if kind == "noise_gaussian" else None, image
        with Image.open(directory / "clean_reference.png") as source:
            rgb = np.asarray(source.convert("RGB"))
        for seed in NOISE_SEEDS[1:]:
            rng = np.random.default_rng(seed ^ int(group.rsplit("_", 1)[-1]))
            noise = rng.normal(0, 1, rgb.shape)
            for level, sd in (("1", 8), ("2", 24)):
                altered = np.clip(rgb + sd * noise, 0, 255).astype(np.uint8)
                yield group, "noise_gaussian", level, seed, Image.fromarray(altered)
        height, width = rgb.shape[:2]
        y, x = np.ogrid[-1:1:complex(height), -1:1:complex(width)]
        center = np.clip((0.52 - np.maximum(np.abs(x), np.abs(y))) / 0.08, 0, 1)[..., None]
        for level, sigma in (("1", 1.2), ("2", 2.8)):
            blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
            for kind, mask in (("center_defocus", center), ("background_defocus", 1 - center)):
                mixed = np.rint(rgb * (1 - mask) + blurred * mask).astype(np.uint8)
                yield group, kind, level, None, Image.fromarray(mixed)


def benchmark_candidate(rows):
    measurements = []
    for index, row in enumerate(r for r in rows if r["status"] == "success"):
        started = perf_counter()
        with Image.open(row["image_path"]) as source:
            image = source.copy()
        read_ms = (perf_counter() - started) * 1000
        values = {"read_ms": read_ms, "group_id": row["group_id"], "source_id": row["source_id"]}
        order = ("baseline", "candidate") if index % 2 else ("candidate", "baseline")
        for method in order:
            started = perf_counter()
            if method == "candidate":
                result = measure_noise_aware_quality(image)
                if abs(result["sigma_flat"] - row["sigma_flat"]) > 1e-9:
                    raise ValueError("Frozen candidate disagrees with cached noise measurement")
            else:
                raw, _ = _measure_image(image, DEFAULT_QUALITY_CONFIG)
                score_quality_metrics(*(raw[key] for key in ("sharpness_raw", "exposure_raw", "contrast_raw")))
            values[method + "_compute_ms"] = (perf_counter() - started) * 1000
        measurements.append(values)
    return {"images": len(measurements), "mean_read_ms": mean(r["read_ms"] for r in measurements),
            "mean_baseline_compute_ms": mean(r["baseline_compute_ms"] for r in measurements),
            "mean_candidate_compute_ms": mean(r["candidate_compute_ms"] for r in measurements),
            "rows": measurements}


def run(cv, robust, output, *, benchmark=False):
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    cv2.setNumThreads(1)
    real = read_real_rows(cv / "cache" / "scores.csv")
    write_json(output / "real_features.json", real)
    print("Real candidates measured:", len(real), flush=True)
    synthetic = []
    for group, kind, level, seed, image in perturbations(robust):
        raw, _ = _measure_image(image, DEFAULT_QUALITY_CONFIG)
        feature = measure_sharpness_features(_luminance(image, DEFAULT_QUALITY_CONFIG))
        synthetic.append({
            "group_id": group, "variant": kind, "level": level, "seed": seed,
            "status": "success", **raw, **feature,
        })
    write_json(output / "synthetic_features.json", synthetic)
    if benchmark:
        write_json(output / "candidate_timing.json", benchmark_candidate(real))
    sources = json.loads((robust / "manifest.json").read_text(encoding="utf-8"))
    write_json(output / "manifest.json", {
        "cv": str(cv), "robustness_source": str(robust), "noise_seeds": NOISE_SEEDS,
        "real_candidates": len(real), "synthetic_images": len(synthetic), "source_photos": sources["photos"],
        "elapsed_seconds": perf_counter() - started,
    })
    print("Controlled variants measured:", len(synthetic), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cv", type=Path)
    parser.add_argument("robustness", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark-candidate", action="store_true")
    args = parser.parse_args()
    run(args.cv, args.robustness, args.output, benchmark=args.benchmark_candidate)
