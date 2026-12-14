"""Score controlled perturbations of local photo copies, separately from CV."""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG
from scripts.cross_validate_member_b_quality import write_csv
from scripts.evaluate_member_b_quality import inventory, write_json
from src.quality import evaluate_quality

SEED = 20261215
EDGE = 768
EPSILON = 1e-9


def versions(pixels, rng):
    yield "clean", "reference", 0, pixels
    noise = rng.normal(0, 1, pixels.shape)
    for level, sigma, kernel, noise_sd, offset, scale in [
        (1, 1.2, 7, 8, 35, 0.5), (2, 2.8, 17, 24, 95, 0.25)
    ]:
        yield "gaussian", str(level), sigma, cv2.GaussianBlur(pixels, (0, 0), sigma)
        yield "motion_horizontal", str(level), kernel, cv2.blur(pixels, (kernel, 1))
        yield "noise_gaussian", str(level), noise_sd, np.clip(pixels + noise_sd * noise, 0, 255).astype(np.uint8)
        for name, shift in [("brighter", offset), ("darker", -offset)]:
            yield name, str(level), shift, np.clip(pixels.astype(np.int16) + shift, 0, 255).astype(np.uint8)
        height, width = pixels.shape[:2]
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        yield "resolution", str(level), scale, cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


def summary_rows(rows):
    output = []
    signatures = dict.fromkeys((row["experiment"], row["variant"], row["level"]) for row in rows)
    for experiment, variant, level in signatures:
        if variant == "clean":
            continue
        sample = [r for r in rows if (r["experiment"], r["variant"], r["level"]) == (experiment, variant, level)]
        lows = {r["group_id"]: r for r in rows if (r["experiment"], r["variant"], r["level"]) == (experiment, variant, "1")}
        deltas = [row["quality_delta"] for row in sample]
        sharpness = [row["sharpness_delta"] for row in sample]
        exposure = [row["exposure_delta"] for row in sample]
        output.append(dict(experiment=experiment, variant=variant, level=level, photos=len(sample),
                           quality_down=sum(v < -EPSILON for v in deltas),
                           quality_flat=sum(abs(v) <= EPSILON for v in deltas),
                           quality_up=sum(v > EPSILON for v in deltas),
                           sharpness_down=sum(v < -EPSILON for v in sharpness),
                           exposure_down=sum(v < -EPSILON for v in exposure),
                           mean_quality_delta=mean(deltas), mean_sharpness_delta=mean(sharpness),
                           mean_exposure_delta=mean(exposure),
                           stronger_quality_down=(sum(
                               row["quality_score"] < lows[row["group_id"]]["quality_score"] - EPSILON
                               for row in sample) if level == "2" else None)))
    return output


def run(dataset, output):
    started = perf_counter()
    groups = inventory(dataset)["train"]
    original = DEFAULT_QUALITY_CONFIG
    configs = {"E00": original, "E01": replace(original, normalization="soft_sharpness"),
               "E02": replace(original, subject_weight=0.5)}
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    photos, rows = [], []
    for group, candidates in sorted(groups.items()):
        key = min(candidates)
        original_file = candidates[key]
        with Image.open(original_file) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
        photos.append({"group_id": group, "source_id": key, "path": str(original_file),
                       "sha256": hashlib.sha256(original_file.read_bytes()).hexdigest()})
        rng = np.random.default_rng(SEED ^ int(group.rsplit("_", 1)[-1]))
        directory = output / "copies" / group
        directory.mkdir(parents=True)
        references = {}
        for variant, level, parameter, pixels in versions(np.asarray(image), rng):
            path = directory / f"{variant}_{level}.png"
            Image.fromarray(pixels).save(path)
            for experiment, config in configs.items():
                metrics = evaluate_quality(path, config=config)
                if metrics["status"] != "success":
                    raise ValueError(metrics["error"])
                fields = ("quality_score", "sharpness_score", "exposure_score", "contrast_score")
                values = dict(zip(fields, (metrics[field] for field in fields)))
                reference = references.setdefault(experiment, values)
                rows.append({
                    "group_id": group, "source_id": key, "experiment": experiment,
                    "variant": variant, "level": level, "parameter": parameter,
                    "width": metrics["width"], "height": metrics["height"],
                    "subject_region": metrics["subject_region"], **values,
                    **{field.removesuffix("_score") + "_delta": values[field] - reference[field] for field in fields},
                })
    write_csv(output / "scores.csv", rows)
    write_csv(output / "comparison.csv", summary_rows(rows))
    write_json(output / "manifest.json", {
        "seed": SEED, "reference_max_edge": EDGE, "photos": photos, "scored_rows": len(rows),
        "reference_selection": "lexicographically first source ID per group; no annotations consulted",
        "configs": {name: asdict(config) for name, config in configs.items()},
        "runtime_seconds": perf_counter() - started,
    })
    print("Scored", len(rows), "robustness rows from", len(photos), "source photos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
