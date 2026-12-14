"""Run exploratory scene-grouped cross-validation for B's quality configurations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG, QualityConfig
from scripts.audit_member_b_annotations import audit_labels
from scripts.diagnose_member_b_quality import features
from scripts.evaluate_member_b_quality import collect, evaluate, inventory, write_json
from scripts.run_member_b_optimization import fit_weights, rescore, score_existing
from src.quality import export_quality_csv


def validate_folds(folds, groups):
    units = [set(unit) for unit in folds["scene_components"]]
    if not units or set.union(*units) != groups or sum(map(len, units)) != len(groups):
        raise ValueError("Scene components must partition the full candidate group set")
    if {split["fold"] for split in folds["folds"]} != set(range(1, 6)):
        raise ValueError("Expected fold IDs 1 through 5")
    held_out = []
    for split in folds["folds"]:
        train, validation = set(split["train"]), set(split["validation"])
        if not validation or train != groups - validation or not validation <= groups:
            raise ValueError("Each validation set needs a disjoint complementary training set")
        if any(unit & validation and not unit <= validation for unit in units):
            raise ValueError("Scene straddles train and validation")
        held_out.extend(validation)
    if len(folds["folds"]) != 5 or set(held_out) != groups or len(held_out) != len(groups):
        raise ValueError("Expected five folds validating every group exactly once")


def fit_fold(rows, labels, config, *, calibrate):
    """Learn engineering reference values and simplex weights from this train fold."""
    if any(row["group_id"] not in labels for row in rows):
        raise ValueError("Only training groups may enter normalization or weight fitting")
    start = perf_counter()
    successful = [row for row in rows if row["status"] == "success"]
    if not successful:
        raise ValueError("No successfully scored training images")
    if calibrate:
        sharp = max(1.0, float(np.percentile([row["sharpness_raw"] for row in successful], 75)))
        contrast = max(1.0, float(np.percentile([row["contrast_raw"] for row in successful], 90)))
        config = replace(config, sharpness_reference=sharp, contrast_reference=contrast)
    prepared, _ = rescore(rows, config)
    fitted, details = fit_weights(prepared, labels, config)
    return fitted, {**details, "calibrated_references": calibrate, "valid_training_images": len(successful),
                    "training_seconds": perf_counter() - start}


def feature_rows(rows):
    findings = []
    for row in rows:
        if row["status"] != "success":
            continue
        gray = cv2.imdecode(np.fromfile(row["image_path"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        ratio = min(1.0, 512 / max(gray.shape))
        if ratio < 1:
            gray = cv2.resize(gray, (max(1, round(gray.shape[1] * ratio)),
                                    max(1, round(gray.shape[0] * ratio))), interpolation=cv2.INTER_AREA)
        data = gray.astype(np.float32)
        hh = data[1:, 1:] - data[1:, :-1] - data[:-1, 1:] + data[:-1, :-1]
        noise = float(np.median(np.abs(hh)) / 1.349) if hh.size else 0.0
        findings.append({
            "group_id": row["group_id"], "source_id": row["source_id"], "subject_region": row["subject_region"],
            "global_laplacian": row["sharpness_raw"], "subject_laplacian": row["subject_sharpness_raw"],
            "tenengrad": features(gray)["tenengrad"], "exposure_score": row["exposure_score"],
            "contrast_raw": row["contrast_raw"], "negative_noise_proxy": -noise,
        })
    return findings


def feature_agreement(rows, labels, *, exclude_unavailable=()):
    """Report within-group direction accuracy, excluding human ties and rejects."""
    table = {(r["group_id"], r["source_id"]): r for r in rows}
    keys = ("global_laplacian", "subject_laplacian", "tenengrad", "exposure_score",
            "contrast_raw", "negative_noise_proxy")
    output = []
    for key in keys:
        support, macro = 0, []
        points = 0.0
        for group, (tiers, _) in labels.items():
            ranks = {item: rank for rank, tier in enumerate(tiers) for item in tier}
            block = []
            for a, b in combinations(ranks, 2):
                left, right = table.get((group, a), {}), table.get((group, b), {})
                x, y = left.get(key), right.get(key)
                if x is None or y is None or ranks[a] == ranks[b]:
                    continue
                if key == "subject_laplacian" and (
                    left["subject_region"] in exclude_unavailable or right["subject_region"] in exclude_unavailable
                ):
                    continue
                block.append(0.5 if abs(x - y) <= 1e-9 else float((x > y) == (ranks[a] < ranks[b])))
            if block:
                macro.append(mean(block))
                support += len(block)
                points += sum(block)
        output.append(dict(feature=key, strict_pairs=support, groups=len(macro),
                           pair_accuracy=points / support if support else None,
                           mean_group_accuracy=mean(macro) if macro else None))
    return output


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fold_spread(folds, metric):
    values = [fold[metric] for fold in folds if fold[metric] is not None]
    return stdev(values) if len(values) >= 2 else None


def run(dataset, audit_dir, frozen, output):
    started = perf_counter()
    groups = inventory(dataset)["train"]
    labels, reasons, annotation_audit = audit_labels(dataset, groups)
    prior_audit = json.loads((audit_dir / "annotation_audit.json").read_text(encoding="utf-8"))
    folds = json.loads((audit_dir / "folds.json").read_text(encoding="utf-8"))
    if annotation_audit["issues"] or annotation_audit["sha256"] != prior_audit["sha256"]:
        raise ValueError("Annotations must match the reviewed fold manifest")
    validate_folds(folds, set(groups))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "folds.json", folds)
    write_json(output / "annotation_audit.json", annotation_audit)
    original = DEFAULT_QUALITY_CONFIG
    e01_json = json.loads(frozen.read_text(encoding="utf-8"))
    e01 = QualityConfig(**e01_json.get("config", e01_json))
    if e01 != replace(original, normalization="soft_sharpness"):
        raise ValueError("Frozen E01 configuration differs from the established experiment")
    e02 = replace(original, subject_weight=0.5)
    e04 = replace(e01, subject_weight=0.5)
    cv2.setNumThreads(1)
    global_rows, baseline_elapsed = collect(groups, output / "cache", original)
    subject_rows, subject_elapsed = score_existing(global_rows, e02)
    print("Measured fixed features for", len(global_rows), "images", flush=True)
    diagnostics = feature_rows(subject_rows)
    write_csv(output / "feature_scores.csv", diagnostics)
    write_csv(output / "feature_agreement.csv", feature_agreement(diagnostics, labels))
    by_model, fold_summaries, errors = {}, [], []
    for split in folds["folds"]:
        fold = split["fold"]
        train, validation = set(split["train"]), set(split["validation"])
        train_labels = {group: labels[group] for group in sorted(train)}
        val_labels = {group: labels[group] for group in sorted(validation)}
        run_dir = output / f"fold_{fold}"
        run_dir.mkdir()
        write_json(run_dir / "split.json", split)
        out_global = [row for row in global_rows if row["group_id"] in validation]
        out_subject = [row for row in subject_rows if row["group_id"] in validation]
        specs = [
            ("E00", original, False, False), ("E01", e01, False, False),
            ("E02", e02, False, False), ("E03", original, True, True),
            ("E04", e04, True, True),
            ("E03_fixed_refs", original, True, False), ("E04_fixed_refs", e04, True, False),
        ]
        base = {p["group_id"]: p for p in evaluate(out_global, val_labels, 0)["predictions"]}
        for name, config, learn, calibrate in specs:
            use_subject = bool(config.subject_weight)
            fit = None
            if learn:
                source = subject_rows if use_subject else global_rows
                train_features = [row for row in source if row["group_id"] in train]
                config, fit = fit_fold(train_features, train_labels, config, calibrate=calibrate)
            rows, seconds = rescore(out_subject if use_subject else out_global, config)
            metrics = evaluate(rows, val_labels, seconds)
            by_model.setdefault(name, []).extend(rows)
            fold_summaries.append({"fold": fold, "experiment": name,
                                   **{key: value for key, value in metrics.items()
                                      if key not in {"predictions", "sharpness_percentiles"}},
                                   "training_seconds": fit["training_seconds"] if fit else 0.0})
            folder = run_dir / name
            folder.mkdir()
            export_quality_csv(rows, folder / "scores.csv")
            write_json(folder / "summary.json", {
                "fold": fold, "config": asdict(config), "fit": fit, **metrics,
                "elapsed_scope": "cached scoring only; mean_scoring_ms uses shared B image measurements",
            })
            for item in metrics["predictions"]:
                group = item["group_id"]
                before = base[group]
                if not item["hit"] or not before["hit"] or item["failures"]:
                    errors.append({
                        "experiment": name, "fold": fold, "group_id": group,
                        "baseline_prediction": before["prediction"], "baseline_hit": before["hit"],
                        "prediction": item["prediction"], "hit": item["hit"], "human_top": item["human_top"],
                        "reject_selected": item["reject_selected"], "failures": item["failures"],
                        "annotation_reason": reasons[group],
                    })
    summary = []
    for name, rows in by_model.items():
        selected_folds = [item for item in fold_summaries if item["experiment"] == name]
        result = evaluate(rows, labels, sum(item["elapsed_seconds"] for item in selected_folds))
        write_json(output / f"{name}_out_of_fold.json", result)
        summary.append({
            "experiment": name, **{key: value for key, value in result.items()
                                   if key not in {"predictions", "sharpness_percentiles"}},
            "fold_top1_mean": mean(f["top1"] for f in selected_folds),
            "fold_top1_sample_sd": fold_spread(selected_folds, "top1"),
            "fold_pair_sample_sd": fold_spread(selected_folds, "pair_accuracy"),
            "fold_tau_sample_sd": fold_spread(selected_folds, "kendall_tau_b"),
            "reject_selected_groups": sum(p["reject_selected"] for p in result["predictions"]),
            "training_seconds": sum(f["training_seconds"] for f in selected_folds),
        })
    write_csv(output / "fold_metrics.csv", fold_summaries)
    write_csv(output / "comparison.csv", summary)
    if errors:
        write_csv(output / "error_analysis.csv", errors)
    write_json(output / "runtime.json", {
        "preprocess_and_global_seconds": baseline_elapsed, "subject_measurement_seconds": subject_elapsed,
        "total_seconds": perf_counter() - started, "cv_type": "exploratory",
        "measurement_cache": "Fixed per-image features; only calibration and weights are learned per fold",
    })
    for item in summary:
        print(item["experiment"], item["hits"], "/", item["groups"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("frozen_e01", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.audit, args.frozen_e01, args.output)
