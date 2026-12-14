"""Evaluate the independent test set with frozen Member B configurations."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_member_b_annotations import audit_labels, load_table
from scripts.cross_validate_member_b_quality import write_csv
from scripts.evaluate_member_b_quality import audit, evaluate, inventory, write_json
from src import pipeline
from src.aesthetics import evaluate_aesthetics_batch, load_nima
from src.member_b_frozen import MANIFEST, load_frozen_candidates, score_frozen_batch
from src.multimodal import LocalQwenReview, QWEN_LANGUAGE_FILE, QWEN_VISION_FILE
from src.preprocessing import preprocess_images


def test_labels(dataset, splits):
    test_root = dataset / "test"
    root = dataset
    expected = dict(splits["test"])
    if any(p.is_file() and p.stem.lower() == "annotations" for p in test_root.iterdir()):
        root = test_root
    else:
        rows, _ = load_table(dataset)
        recorded = {(row.get("group_id") or "").strip() for row in rows}
        for key in ("train", "dev"):
            expected.update({g: paths for g, paths in splits[key].items() if g in recorded})
    labels, _, metadata = audit_labels(root, expected)
    if metadata["issues"]:
        raise ValueError(f"Invalid annotation records: {metadata['issues']}")
    return {group: labels[group] for group in splits["test"]}, metadata


def pipeline_group(paths, group, records, aesthetics, quality, output, options):
    """Use D's real orchestration with cached A/C stage results and explicit B scores."""
    with (
        patch.object(pipeline, "preprocess_images", return_value=records),
        patch.object(pipeline, "evaluate_aesthetics_batch", return_value=aesthetics),
        patch.object(pipeline, "evaluate_quality_batch", return_value=quality),
    ):
        return pipeline.run_selection(paths, output_dir=output, group_id=group, **options)


def pipeline_prediction(group, result, human_top):
    image_ids = {row["image_id"]: row["source_id"] for row in result["images"]}
    final = result["recommendation"]
    base = result["ranking"][0] if result["ranking"] else None
    prediction = image_ids[final["image_id"]] if final else None
    base_prediction = image_ids[base["image_id"]] if base else None
    review = result["review"] or {}
    return dict(group_id=group, prediction=prediction, human_top=human_top, hit=prediction in human_top,
                pre_review_prediction=base_prediction, pre_review_hit=base_prediction in human_top,
                review_status=review.get("status"), review_error=review.get("error"),
                errors=result["errors"], elapsed_seconds=result["elapsed_seconds"])


def run(dataset, output, names, *, mode, options):
    dataset, output = dataset.resolve(), output.resolve()
    if output.is_relative_to(dataset):
        raise ValueError("Output directory must be outside the original dataset")
    splits = inventory(dataset)
    if not splits["test"]:
        raise ValueError(f"The independent test split is empty: {dataset / 'test'}")
    candidates = load_frozen_candidates()
    names = names or list(candidates)
    if len(set(names)) != len(names) or not set(names) <= candidates.keys():
        raise ValueError(f"Choose distinct candidate names from {list(candidates)}")
    evidence = audit(splits)
    test_paths = {str(path) for paths in splits["test"].values() for path in paths.values()}
    if (any({row["left"], row["right"]} & test_paths for row in evidence["matches"])
            or any("test" in row[:2] for row in evidence["shared_group_ids"])):
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "split_audit.json", evidence)
        raise ValueError("Potential test leakage detected; inspect split_audit.json before evaluation")
    labels, annotation_metadata = test_labels(dataset, splits)
    model = load_nima() if mode == "pipeline" else None
    if options.get("review"):
        reviewer = LocalQwenReview()
        for path in (reviewer.server, reviewer.weights / QWEN_LANGUAGE_FILE, reviewer.weights / QWEN_VISION_FILE):
            if not path.is_file():
                raise FileNotFoundError(f"Required local review asset is missing: {path}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    started = perf_counter()
    write_json(output / "split_audit.json", evidence)
    write_json(output / "run_config.json", {
        "dataset": str(dataset), "mode": mode, "pipeline": options if mode == "pipeline" else None,
        "annotations": annotation_metadata, "frozen_manifest": json.loads(MANIFEST.read_text(encoding="utf-8")),
        "candidates": {name: asdict(candidates[name]) for name in names},
        "nima": {"model": model.model_id, "checkpoint": str(model.weights_path)} if model else None,
    })
    all_quality = {name: [] for name in names}
    seconds = dict.fromkeys(names, 0.0)
    predictions = {name: [] for name in names}
    for group, group_paths in sorted(splits["test"].items()):
        paths = list(group_paths.values())
        records = preprocess_images(paths, group_id=group, output_dir=output / "processed")
        if [r["source_id"] for r in records] != list(group_paths):
            raise ValueError(f"Unexpected source ID normalization for {group}")
        if mode == "pipeline":
            aesthetics = evaluate_aesthetics_batch(records, model=model)
            failures = [r["source_id"] for r, a in zip(records, aesthetics, strict=True)
                        if r["status"] == "success" and a["status"] != "success"]
            if failures:
                raise ValueError(f"NIMA failed for processed candidates {group}: {failures}")
        for name in names:
            clock = perf_counter()
            quality = score_frozen_batch(records, candidates[name])
            seconds[name] += perf_counter() - clock
            identity = ("image_id", "source_id", "status")
            if [tuple(r.get(k) for k in identity) for r in records] != [
                tuple(r.get(k) for k in identity) for r in quality
            ]:
                folder = output / name
                folder.mkdir(exist_ok=True)
                write_json(folder / "scoring_failure.json", quality)
                raise ValueError(f"{name} changed the eligible candidate set in {group}")
            all_quality[name].extend(quality)
            if mode == "pipeline":
                work = output / name / group
                work.mkdir(parents=True)
                result = pipeline_group(paths, group, records, aesthetics, quality, work, options)
                predictions[name].append(pipeline_prediction(group, result, labels[group][0][0]))
                write_json(work / "pipeline.json", result)
    summary = []
    for name in names:
        folder = output / name
        folder.mkdir(exist_ok=True)
        quality = evaluate(all_quality[name], labels, seconds[name])
        write_json(folder / "quality.json", quality)
        write_json(folder / "scores.json", all_quality[name])
        combined = predictions[name]
        if combined:
            write_csv(folder / "pipeline_predictions.csv", combined)
        hits = sum(row["hit"] for row in combined) if combined else quality["hits"]
        summary.append({
            "candidate": name, "groups": len(labels), "images": quality["images"],
            "scored_images": quality["scored_images"], "hits": hits, "top1": hits / len(labels),
            "B_only_hits": quality["hits"], "B_pair_accuracy": quality["pair_accuracy"],
            "B_kendall_tau_b": quality["kendall_tau_b"], "B_mean_scoring_ms": quality["mean_scoring_ms"],
            "pre_review_hits": sum(row["pre_review_hit"] for row in combined) if combined else None,
            "review_success_groups": sum(row["review_status"] == "success" for row in combined) if combined else None,
            "review_fallback_groups": sum(row["review_status"] in {"fallback", "error"} for row in combined)
            if combined else None,
        })
    write_csv(output / "comparison.csv", summary)
    if mode == "pipeline" and "E00" in names and len(names) > 1:
        paired = []
        for name in names:
            if name == "E00":
                continue
            for reference, trial in zip(predictions["E00"], predictions[name], strict=True):
                paired.append(dict(candidate=name, group_id=trial["group_id"], E00=reference["prediction"],
                                   prediction=trial["prediction"], E00_hit=reference["hit"], hit=trial["hit"],
                                   human_top=trial["human_top"], E00_review_status=reference["review_status"],
                                   review_status=trial["review_status"]))
        write_csv(output / "pipeline_vs_E00.csv", paired)
    write_json(output / "run_summary.json", {"elapsed_seconds": perf_counter() - started, "results": summary})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/selection_v2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate", nargs="+", help="Default: all five frozen candidates")
    parser.add_argument("--mode", choices=("quality", "pipeline"), default="quality")
    parser.add_argument("--strategy", choices=("quality", "quality_then_aesthetic", "weighted"), default="weighted")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--suggest-crops", action="store_true")
    args = parser.parse_args()
    if args.mode != "pipeline" and (args.review or args.suggest_crops):
        parser.error("Review and crop suggestions require pipeline mode")
    output = args.output or (MANIFEST.parents[1] / "outputs/experiments/member_b_quality" /
                             f"independent_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    options = dict(strategy=args.strategy, quality_weight=0.7, aesthetic_weight=0.3, quality_margin=0.2,
                   review=args.review, suggest_crops=args.suggest_crops)
    try:
        result = run(args.dataset, output, args.candidate, mode=args.mode, options=options)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"Evaluation stopped: {exc}\n")
    for row in result:
        print(f"{row['candidate']}: {row['hits']}/{row['groups']}")
    print(output / "comparison.csv")


if __name__ == "__main__":
    main()
