"""Evaluate E06–E09 and train a scene-nested selector with frozen outer folds."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG, QualityConfig
from scripts.audit_member_b_annotations import audit_labels
from scripts.cross_validate_member_b_quality import fold_spread, validate_folds, write_csv
from scripts.evaluate_member_b_quality import evaluate, inventory, write_json
from scripts.run_member_b_optimization import fit_weights
from config.quality import NOISE_FUSIONS
from src.quality import QUALITY_CSV_FIELDS, export_quality_csv, score_noise_fusion, score_quality_metrics

BASE = DEFAULT_QUALITY_CONFIG
SOFT = replace(BASE, normalization="soft_sharpness")
VARIANTS = {
    "E06_denoise": "lap_denoise", "E06_haar": "lap_haar",
    "E06_flat": "lap_compensated", "E06_fusion": "noise_fusion",
    "E07_fixed": "lap_fixed", "E07_multi": "lap_multi", "E07_scale": "lap_scale",
    "E08_lap": "lap", "E08_tenengrad": "tenengrad", "E08_brenner": "brenner",
    "E08_ten_comp": "ten_comp", "E08_brenner_comp": "brenner_comp",
}
FOLLOWUP_VARIANTS = {"E06_fusion_gated": "noise_fusion_gated", "E06_fusion_strong": "noise_fusion_strong"}
NESTED_METHODS = ("lap", "lap_denoise", "lap_haar", "lap_compensated", "noise_fusion",
                  "comp_multi", "ten_comp", "brenner_comp")
NO_COMPENSATION = {
    "lap": "lap", "lap_denoise": "lap", "lap_haar": "lap", "lap_compensated": "lap",
    "noise_fusion": "lap", "comp_multi": "lap_multi_normalized", "ten_comp": "tenengrad",
    "brenner_comp": "brenner", **dict.fromkeys(NOISE_FUSIONS, "lap"),
}
TOL = 1e-9


def raw_value(row, method):
    return row["sharpness_raw"] if method == "legacy" or method in NOISE_FUSIONS else row[method]


def score_row(row, method, config):
    if method in NOISE_FUSIONS:
        scores = score_noise_fusion(row, row["sigma_flat"], config, method)
    else:
        scores = score_quality_metrics(raw_value(row, method), row["exposure_raw"], row["contrast_raw"],
                                       config=config)
    return {**row, **scores}


def model_rows(rows, method, config):
    return [score_row(row, method, config) if row["status"] == "success" else row for row in rows]


def fit_config(rows, labels, method, *, learn=False, calibrate=True):
    if {row["group_id"] for row in rows} - labels.keys():
        raise ValueError("A non-training group entered calibration")
    valid = [row for row in rows if row["status"] == "success"]
    raw = [raw_value(row, method) for row in valid]
    if not raw:
        raise ValueError("No eligible training photos")
    if learn and calibrate:
        reference = max(1.0, float(np.percentile(raw, 75)))
        contrast = max(1.0, float(np.percentile([r["contrast_raw"] for r in valid], 90)))
        config = replace(BASE, sharpness_reference=reference, contrast_reference=contrast)
    else:
        # Match the candidate/reference median ratio to isolate differences in the gradient metric.
        baseline = [r["sharpness_raw"] for r in valid]
        ratio = max(1e-6, float(np.median(raw)) / max(1e-6, float(np.median(baseline))))
        config = replace(BASE if learn else SOFT, sharpness_reference=BASE.sharpness_reference * ratio)
    details = None
    if learn:
        config, details = fit_weights(model_rows(rows, method, config), labels, config)
    return config, details


def inner_splits(scenes, train):
    partitions = [[] for _ in range(4)]
    contained = [scene for scene in scenes if set(scene) <= train]
    for scene in sorted(contained, key=lambda unit: (-len(unit), unit)):
        min(partitions, key=len).extend(scene)
    if any(not part for part in partitions) or set().union(*map(set, partitions)) != train:
        raise ValueError("Inner folds must partition the outer training scene units")
    return [set(part) for part in partitions]


def strong_noise(robust, method, config):
    clean = {r["group_id"]: score_row(r, method, config)["quality_score"]
             for r in robust if r["variant"] == "clean"}
    outcomes = [score_row(r, method, config)["quality_score"] - clean[r["group_id"]]
                for r in robust if r["variant"] == "noise_gaussian" and r["level"] == "2"]
    return sum(delta > TOL for delta in outcomes), len(outcomes)


def select_method(train, labels, robust, scenes, train_rows, methods):
    """Select only by inner out-of-fold rankings and inner noise behavior."""
    if train != set(labels) or any(row["group_id"] not in train for row in [*robust, *train_rows]):
        raise ValueError("An outer validation group entered candidate selection")
    records = []
    for method in methods:
        predictions = []
        noise_up = noise_count = 0
        for inner in inner_splits(scenes, train):
            inner_train = {group: labels[group] for group in sorted(train - inner)}
            config, _ = fit_config([r for r in train_rows if r["group_id"] in inner_train],
                                   inner_train, method, learn=True)
            predictions.extend(model_rows([r for r in train_rows if r["group_id"] in inner], method, config))
            up, count = strong_noise([r for r in robust if r["group_id"] in inner], method, config)
            noise_up += up
            noise_count += count
        result = evaluate(predictions, labels, 0)
        records.append({"method": method, "hits": result["hits"], "pair_accuracy": result["pair_accuracy"],
                        "strong_noise_up": noise_up, "strong_noise_cases": noise_count})
    reference = records[0]
    for row in records:
        row["eligible"] = bool(
            row["hits"] >= reference["hits"] and row["pair_accuracy"] >= reference["pair_accuracy"] - 0.025
            and row["strong_noise_up"] * 2 <= reference["strong_noise_up"]
        )
    eligible = [row for row in records if row["eligible"]]
    selected = max(eligible, key=lambda r: (r["hits"], r["pair_accuracy"], -r["strong_noise_up"]),
                   default=reference)
    return selected["method"], records


def perturbation_rows(rows, method, config, name, fold):
    clean = {r["group_id"]: score_row(r, method, config) for r in rows if r["variant"] == "clean"}
    for row in rows:
        score = score_row(row, method, config)
        ref = clean[row["group_id"]]
        yield {
            "experiment": name, "fold": fold, "group_id": row["group_id"], "variant": row["variant"],
            "level": row["level"], "seed": row["seed"], "quality_score": score["quality_score"],
            "sharpness_score": score["sharpness_score"], "noise_haar": row["sigma_haar"],
            "noise_flat": row["sigma_flat"], "noise_score": score.get("noise_score"),
            "structural_sharpness_score": score.get("structural_sharpness_score"),
            **{key + "_delta": score[key + "_score"] - ref[key + "_score"]
               for key in ("quality", "sharpness", "exposure", "contrast")},
        }


def summarize_robust(rows):
    groups = defaultdict(list)
    weak = {}
    for row in rows:
        if row["variant"] == "clean":
            continue
        key = (row["experiment"], row["variant"], row["level"])
        groups[key].append(row)
        if row["level"] == "1":
            weak[(row["experiment"], row["variant"], row["group_id"], row["seed"])] = row
    return [{
        "experiment": name, "variant": kind, "level": level, "cases": len(items),
        "quality_up": sum(r["quality_delta"] > TOL for r in items),
        "quality_down": sum(r["quality_delta"] < -TOL for r in items),
        "sharpness_up": sum(r["sharpness_delta"] > TOL for r in items),
        "quality_delta_mean": mean(r["quality_delta"] for r in items),
        "sharpness_delta_mean": mean(r["sharpness_delta"] for r in items),
        "stronger_quality_down": sum(
            r["quality_score"] < weak[(name, kind, r["group_id"], r["seed"])]["quality_score"] - TOL
            for r in items
        ) if level == "2" else None,
    } for (name, kind, level), items in sorted(groups.items())]


def rank_stability(scores, reference):
    retained = pairs = 0
    for row, baseline in zip(scores, reference, strict=True):
        if row["group_id"] != baseline["group_id"]:
            raise ValueError("Reference group ordering changed")
        before = baseline["ranked_scores"]
        after = row["ranked_scores"]
        if before.keys() != after.keys():
            raise ValueError("Reference candidates differ")
        for i, a in enumerate(before):
            for b in list(before)[i + 1:]:
                old, new = before[a] - before[b], after[a] - after[b]
                if abs(old) <= TOL:
                    continue
                pairs += 1
                retained += abs(new) > TOL and (new > 0) == (old > 0)
    return retained, pairs


def run(dataset, cv, cache, output, *, followup=False):
    started = perf_counter()
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    labels, _, audit = audit_labels(dataset, inventory(dataset)["train"])
    if audit["issues"] or audit["sha256"] != load(cv / "annotation_audit.json")["sha256"]:
        raise ValueError("Annotations must match the frozen outer folds")
    folds = load(cv / "folds.json")
    validate_folds(folds, set(labels))
    real = load(cache / "real_features.json")
    synthetic = load(cache / "synthetic_features.json")
    historical = {name: load(cv / f"{name}_out_of_fold.json")
                  for name in ("E00", "E01", "E03", "E04")}
    methods = (*NESTED_METHODS, *FOLLOWUP_VARIANTS.values()) if followup else NESTED_METHODS
    variants = {**VARIANTS, **FOLLOWUP_VARIANTS} if followup else VARIANTS
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "folds.json", folds)
    write_json(output / "selection_protocol.json", {
        "outer": "frozen 5 scene folds", "inner_folds": 4, "candidates": methods,
        "gate": "inner Top-1 >= raw Lap; pair agreement no more than 2.5 pp lower; strong-noise raises at most half",
        "selection": "maximize hits then pair accuracy then minimize noise gains; fallback raw Lap",
        "fixed_candidates": variants,
        "noise_fusions": {method: NOISE_FUSIONS[method] for method in methods if method in NOISE_FUSIONS},
        "followup_after_first_outer_run": followup,
    })
    fold_rows, noise_rows, ablation, predictions = [], [], [], defaultdict(list)
    for split in folds["folds"]:
        fold = split["fold"]
        train_ids, val_ids = set(split["train"]), set(split["validation"])
        train = [r for r in real if r["group_id"] in train_ids]
        validation = [r for r in real if r["group_id"] in val_ids]
        robust_train = [r for r in synthetic if r["group_id"] in train_ids]
        robust_val = [r for r in synthetic if r["group_id"] in val_ids]
        train_labels = {g: labels[g] for g in sorted(train_ids)}
        val_labels = {g: labels[g] for g in sorted(val_ids)}
        selected, inner = select_method(
            train_ids, train_labels, robust_train, folds["scene_components"], train, methods
        )
        folder = output / f"fold_{fold}"
        folder.mkdir()
        write_json(folder / "inner_selection.json", {"selected": selected, "candidates": inner})
        models = [(name, method, False, True) for name, method in variants.items()]
        models += [("E09", selected, True, True), ("E09_fixed_weights", selected, False, True),
                   ("E09_no_compensation", NO_COMPENSATION[selected], True, True),
                   ("E09_fixed_refs", selected, True, False)]
        for name, method, learn, calibrate in models:
            clock = perf_counter()
            if name == "E09_fixed_weights":
                config, fit = replace(selected_config, weights=BASE.weights), None
            else:
                config, fit = fit_config(train, train_labels, method, learn=learn, calibrate=calibrate)
                if name == "E09":
                    selected_config = config
            fit_ms = (perf_counter() - clock) * 1000
            clock = perf_counter()
            scores = model_rows(validation, method, config)
            elapsed = perf_counter() - clock
            result = evaluate(scores, val_labels, elapsed)
            predictions[name].extend(scores)
            fold_rows.append({
                "experiment": name, "fold": fold, "method": method, "hits": result["hits"],
                "groups": result["groups"], "top1": result["top1"], "pair_accuracy": result["pair_accuracy"],
                "kendall_tau_b": result["kendall_tau_b"], "fit_ms": fit_ms, "cached_score_ms": elapsed * 1000,
            })
            noise_rows.extend(perturbation_rows(robust_val, method, config, name, fold))
            model_dir = folder / name
            model_dir.mkdir()
            export_quality_csv([{key: r.get(key) for key in QUALITY_CSV_FIELDS} for r in scores],
                               model_dir / "scores.csv")
            write_json(model_dir / "summary.json", {"method": method, "config": asdict(config),
                                                   "fit": fit, **result})
            if name.startswith("E09"):
                ablation.append(dict(fold=fold, experiment=name, method=method, hits=result["hits"]))
        for name, config in [("E00", BASE), ("E01", SOFT),
                             ("E03", QualityConfig(**load(cv / f"fold_{fold}" / "E03" / "summary.json")["config"]))]:
            noise_rows.extend(perturbation_rows(robust_val, "legacy", config, name, fold))
        print(f"Fold {fold}: E09 selected {selected}", flush=True)

    summary, changes = [], []
    robustness = summarize_robust(noise_rows)
    noise_by_model = {r["experiment"]: r for r in robustness
                      if r["variant"] == "noise_gaussian" and r["level"] == "2"}
    for name, rows in predictions.items():
        result = evaluate(rows, labels, 0)
        ref = historical["E01"]["predictions"]
        retained, pairs = rank_stability(result["predictions"], ref)
        for orig, after, learned, combined, original in zip(
            ref, result["predictions"], historical["E03"]["predictions"],
            historical["E04"]["predictions"], historical["E00"]["predictions"], strict=True
        ):
            changes.append({
                "experiment": name, "group_id": after["group_id"], "prediction": after["prediction"],
                "human_top": after["human_top"], "hit": after["hit"], "rejected": after["reject_selected"],
                "E00": original["prediction"], "E01": orig["prediction"], "E03": learned["prediction"],
                "E04": combined["prediction"], "E03_hit": learned["hit"], "failures": after["failures"],
            })
        related = [row for row in fold_rows if row["experiment"] == name]
        noise = noise_by_model[name]
        summary.append({
            "experiment": name, "hits": result["hits"], "groups": result["groups"], "top1": result["top1"],
            "pair_accuracy": result["pair_accuracy"], "kendall_tau_b": result["kendall_tau_b"],
            "strong_noise_up": noise["quality_up"], "strong_noise_cases": noise["cases"],
            "E01_order_preserved": retained / pairs, "clean_pair_count": pairs,
            "fold_top1_sd": fold_spread(related, "top1"), "cache_score_ms_per_photo": sum(
                row["cached_score_ms"] for row in related
            ) / len(rows),
        })
        write_json(output / f"{name}_out_of_fold.json", result)
    success = [r for r in real if r["status"] == "success"]
    write_json(output / "runtime.json", {
        "read_gray_ms": mean(r["feature_read_ms"] for r in success),
        "base_gradients_ms": mean(r["base_ms"] for r in success),
        "noise_estimation_ms": mean(r["noise_ms"] for r in success),
        "denoising_ms": mean(r["denoise_ms"] for r in success),
        "scale_block_ms": mean(r["scale_ms"] for r in success),
        "serial_shared_measurement_ms": mean(sum(r[k] for k in (
            "feature_read_ms", "base_ms", "noise_ms", "denoise_ms", "scale_ms"
        )) for r in success),
        "evaluation_runtime_seconds": perf_counter() - started,
    })
    for file, rows in [("comparison.csv", summary), ("fold_metrics.csv", fold_rows),
                       ("robustness.csv", robustness), ("robustness_scores.csv", noise_rows),
                       ("prediction_changes.csv", changes), ("ablation_folds.csv", ablation)]:
        write_csv(output / file, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cv", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--followup", action="store_true", help="Include two stronger noise fusions")
    args = parser.parse_args()
    run(args.dataset, args.cv, args.features, args.output, followup=args.followup)
