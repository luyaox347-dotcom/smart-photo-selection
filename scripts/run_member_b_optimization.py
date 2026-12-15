"""Compare opt-in B configurations on the frozen E00 candidate set."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_member_b_quality import evaluate, inventory, read_labels, write_json
from config.quality import DEFAULT_QUALITY_CONFIG
from src.quality import RAW_FIELDS, evaluate_quality_batch, export_quality_csv, score_quality_metrics


def baseline_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["crop_id"] = row["crop_id"] or None
        if row["status"] == "success":
            for key in (*RAW_FIELDS, "quality_score", "sharpness_score", "exposure_score",
                        "contrast_score", "read_time_ms", "compute_time_ms"):
                row[key] = float(row[key])
    return rows


def score_existing(rows, config):
    """Reuse E00 normalized files, with the identical upstream failed records."""
    start = perf_counter()
    result = evaluate_quality_batch(rows, config=config)
    if [(r["image_id"], r["status"]) for r in rows] != [
        (r["image_id"], r["status"]) for r in result
    ]:
        raise ValueError("The scored candidate set differs from E00")
    return result, perf_counter() - start


def rescore(rows, config):
    start = perf_counter()
    results = []
    for row in rows:
        if row["status"] == "success":
            row = {**row, **score_quality_metrics(
                *(row[key] for key in RAW_FIELDS), config=config,
                subject_sharpness_raw=row.get("subject_sharpness_raw"),
            )}
        results.append(row)
    return results, perf_counter() - start


def fit_weights(rows, labels, config):
    """Deterministic simplex grid search with group-balanced pairwise loss."""
    features = {group: {} for group in labels}
    for row in rows:
        if row["status"] == "success":
            features[row["group_id"]][row["source_id"]] = np.array([
                row["sharpness_score"], row["exposure_score"], row["contrast_score"],
            ])
    constraints = []
    for group, (tiers, _) in labels.items():
        scored = features[group]
        strict, tied = [], []
        for index, tier in enumerate(tiers):
            present = [item for item in tier if item in scored]
            lower = [item for lower_tier in tiers[index + 1:] for item in lower_tier if item in scored]
            strict.extend(scored[a] - scored[b] for a in present for b in lower)
            for i, a in enumerate(present):
                tied.extend(scored[a] - scored[b] for b in present[i + 1:])
        if strict or tied:
            constraints.append((np.asarray(strict).reshape(-1, 3), np.asarray(tied).reshape(-1, 3)))
    if not constraints:
        raise ValueError("No scored training preference pairs")
    weights = np.asarray([
        (a / 20, b / 20, (20 - a - b) / 20)
        for a in range(21) for b in range(21 - a)
    ])
    prior = np.asarray(config.weights)
    loss = 0.25 * np.sum((weights - prior) ** 2, axis=1)
    for strict, tied in constraints:
        strict_loss = np.logaddexp(0, -strict @ weights.T).sum(axis=0)
        tied_loss = (np.logaddexp(tied @ weights.T, -tied @ weights.T) - np.log(2)).sum(axis=0)
        loss += (strict_loss + tied_loss) / (len(constraints) * (len(strict) + len(tied)))
    index = int(np.argmin(loss))
    return replace(config, weights=tuple(map(float, weights[index]))), {
        "train_groups": len(constraints), "strict_pairs": sum(len(a) for a, _ in constraints),
        "tied_pairs": sum(len(b) for _, b in constraints), "grid_step": 0.05,
        "prior_penalty": 0.25, "loss": float(loss[index]),
    }


def save(name, config, rows, labels, elapsed, output, *, fit=None, timing_note=None):
    folder = output / name
    folder.mkdir()
    export_quality_csv(rows, folder / "scores.csv")
    result = evaluate(rows, labels, elapsed)
    result.update(config=asdict(config), fit=fit, timing_note=timing_note)
    write_json(folder / "summary.json", result)
    print(name, f'{result["hits"]}/{result["groups"]}', f'pair={result["pair_accuracy"]:.3f}', flush=True)
    return result


def run(dataset, baseline, output):
    output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((baseline / "audit.json").read_text(encoding="utf-8"))
    all_groups = inventory(dataset)
    groups = {**all_groups["train"], **all_groups["dev"]}
    labels = {split: read_labels(dataset / "annotations.csv", {g: groups[g] for g in audit[split]})
              for split in ("train", "dev")}
    train = baseline_rows(baseline / "train" / "scores.csv")
    dev = baseline_rows(baseline / "dev" / "scores.csv")
    original = json.loads((baseline / "dev" / "summary.json").read_text(encoding="utf-8"))
    default = DEFAULT_QUALITY_CONFIG
    soft = replace(default, normalization="soft_sharpness")
    subject = replace(default, subject_weight=0.5)
    learned, fit = fit_weights(train, labels["train"], default)
    cv2.setNumThreads(1)
    results = {"E00": original}
    for name, config in (("E01", soft), ("E02", subject), ("E03", learned)):
        rows, elapsed = score_existing(dev, config)
        results[name] = save(name, config, rows, labels["dev"], elapsed, output,
                             fit=fit if name == "E03" else None)
    # E04 adds learning to individually non-regressing imaging options.
    # E05 removes each imaging option and the learned weights in turn.
    use_soft = results["E01"]["hits"] >= original["hits"]
    use_subject = results["E02"]["hits"] >= original["hits"]
    imaging = replace(default, normalization=soft.normalization if use_soft else default.normalization,
                      subject_weight=subject.subject_weight if use_subject else 0)
    measured_train, _ = score_existing(train, imaging) if imaging.subject_weight else (train, None)
    imaging_train, _ = rescore(measured_train, imaging)
    combined, fit = fit_weights(imaging_train, labels["train"], imaging)
    measured_dev, _ = score_existing(dev, imaging) if imaging.subject_weight else (dev, None)
    variants = {"E04": combined, "E05_fixed_weights": imaging}
    if use_soft:
        variants["E05_no_soft"] = replace(combined, normalization=default.normalization)
    if use_subject:
        variants["E05_no_subject"] = replace(combined, subject_weight=0)
    for name, config in variants.items():
        rows, elapsed = rescore(measured_dev, config)
        results[name] = save(name, config, rows, labels["dev"], elapsed, output,
                             fit=fit if name != "E05_fixed_weights" else None,
                             timing_note="Cached features; elapsed time is rescoring only.")

    fields = ["experiment", "images", "scored_images", "hits", "groups", "top1",
              "sharpness_full", "top_tie_groups", "score_tied_pairs", "scored_candidate_pairs",
              "pair_accuracy", "kendall_tau_b", "mean_scoring_ms", "elapsed_seconds", "timing_note"]
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(result, experiment=name) for name, result in results.items())
    with (output / "error_analysis.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["experiment", "group_id", "baseline", "prediction", "human_top",
                  "baseline_hit", "hit", "reject_selected", "failures", "ranked_scores"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, result in results.items():
            for before, after in zip(original["predictions"], result["predictions"]):
                if not after["hit"] or not before["hit"] or after["failures"]:
                    writer.writerow(dict(after, experiment=name, baseline=before["prediction"],
                                         baseline_hit=before["hit"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.baseline, args.output)
