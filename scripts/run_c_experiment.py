"""Reproduce Member C's regression, latency, crop, and blinded testA experiments."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import PIL
from PIL import Image

from config.settings import AESTHETIC_WEIGHT, PROJECT_ROOT, QUALITY_WEIGHT, SUPPORTED_EXTENSIONS
from src.aesthetics import (
    NIMA_MODEL_ID, NIMA_REVISION, NIMA_WEIGHT_SHA256, NIMA_WEIGHT_URL,
    evaluate_aesthetics_batch, evaluate_crop_aesthetics, load_nima, read_scoring_image,
)
from src.cropping import generate_crops
from src.multimodal import (
    LLAMA_BUILD, QWEN_MODEL_ID, QWEN_REVISION, REVIEW_IMAGE_EDGE, REVIEW_LIMIT,
    REVIEW_PROMPT, REVIEW_SEED, LocalQwenReview, review_candidates,
)
from src.preprocessing import preprocess_images
from src.quality import evaluate_crop_quality, evaluate_quality_batch


BASE_FIELDS = {"quality": "quality_score", "aesthetic": "aesthetic_score", "combined": "combined_score"}
METHODS = (*BASE_FIELDS, "reviewed")
DEFAULT_SAMPLES = PROJECT_ROOT / "data" / "sample" / "real_cases"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "experiments" / "member_c"
DEFAULT_WORK = PROJECT_ROOT / ".run" / "member_c"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".writing-") as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".writing-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def _cpu_model():
    import torch

    torch.set_num_threads(4)
    return load_nima(cached=False)


def _manifest(input_dir: Path) -> dict[str, list[tuple[Path, str]]]:
    groups = {}
    for directory in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        entries = [
            (path, _sha256(path)) for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if entries:
            groups[directory.name] = sorted(entries, key=lambda entry: (entry[1], entry[0].name))
    if not groups:
        raise ValueError("No grouped candidate files")
    return groups


def _alias(index: int) -> str:
    return f"P{index:03d}"


def _dataset_fingerprint(groups: dict) -> dict:
    return {group_id: [digest for _, digest in entries] for group_id, entries in groups.items()}


def _stage_group(group_id: str, entries: list[tuple[Path, str]], work_dir: Path) -> list[dict]:
    sources = work_dir / "anonymous" / group_id
    sources.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (original, _) in enumerate(entries, 1):
        destination = sources / (_alias(index) + original.suffix.lower())
        shutil.copyfile(original, destination)
        paths.append(destination)
    return preprocess_images(paths, group_id=group_id, output_dir=work_dir / "processed")


def _score_group(records: list[dict], model) -> list[dict]:
    quality_by_id = {row["image_id"]: row for row in evaluate_quality_batch(records) if row["image_id"]}
    scores = []
    for aesthetic in evaluate_aesthetics_batch(records, model=model):
        quality = quality_by_id.get(aesthetic["image_id"], {})
        q_score = quality.get("quality_score")
        a_score = aesthetic["aesthetic_score"]
        combined = None
        if q_score is not None and a_score is not None:
            combined = QUALITY_WEIGHT * q_score + AESTHETIC_WEIGHT * a_score
        scores.append({
            "group_id": aesthetic["group_id"], "candidate_alias": aesthetic["source_id"],
            "image_id": aesthetic["image_id"], "quality_score": q_score, "aesthetic_score": a_score,
            "combined_score": combined, "aesthetic_model": aesthetic["model"],
            "quality_status": quality.get("status", "error"), "aesthetic_status": aesthetic["status"],
            "quality_error": "See preprocessing or quality status" if not quality else quality["error"],
            "aesthetic_error": aesthetic["error"] and aesthetic["error"].split(": ", 1)[0],
        })
    return scores


def _rank(scores: list[dict], field: str) -> list[dict]:
    eligible = [row for row in scores if row[field] is not None]
    return sorted(eligible, key=lambda row: (-row[field], row["candidate_alias"]))


def _prediction(group_id: str, records: list[dict], scores: list[dict]) -> tuple[dict, list[Path]]:
    result = {"group_id": group_id, "candidate_count": len(records)}
    for method, field in BASE_FIELDS.items():
        ranked = _rank(scores, field)
        result[f"{method}_id"] = ranked[0]["candidate_alias"] if ranked else None
        result[f"{method}_aesthetic"] = ranked[0]["aesthetic_score"] if ranked else None
    top = _rank(scores, BASE_FIELDS["combined"])[:REVIEW_LIMIT]
    files_by_id = {record["image_id"]: Path(record["image_path"]) for record in records if record["image_id"]}
    result["top_candidates"] = json.dumps([row["candidate_alias"] for row in top])
    return result, [files_by_id[row["image_id"]] for row in top]


def _finish_prediction(result: dict, paths: list[Path], scores: list[dict], reviewer) -> None:
    attempted = reviewer is not None and len(paths) >= 2
    sent = reviewer.requests_sent if reviewer is not None else 0
    started = perf_counter()
    if reviewer is None:
        decision = {"status": "disabled", "reason": "", "error": None}
    else:
        order_seed = REVIEW_SEED ^ int.from_bytes(hashlib.sha256(result["group_id"].encode()).digest()[:4], "big")
        decision = review_candidates(paths, complete=reviewer.complete, order_seed=order_seed)
    elapsed = (perf_counter() - started) * 1000
    selected = result["combined_id"]
    if decision["status"] == "success":
        selected = next(row["candidate_alias"] for row in scores if row["image_id"] == decision["selected_image_id"])
    aesthetic_by_alias = {row["candidate_alias"]: row["aesthetic_score"] for row in scores}
    result.update(
        reviewed_id=selected, reviewed_aesthetic=aesthetic_by_alias.get(selected),
        review_status=decision["status"], review_reason=decision["reason"], review_error=decision["error"],
        review_requested=int(attempted), review_sent=reviewer.requests_sent - sent if reviewer is not None else 0,
        review_ms=round(elapsed, 3) if attempted else None,
    )


def predict_test_set(
    input_dir: Path, out_dir: Path, work_dir: Path, *, review: bool = False, model=None,
) -> dict:
    groups = _manifest(input_dir)
    model = _cpu_model() if model is None else model
    model_id = model.model_id
    work_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    pending = []
    with TemporaryDirectory(dir=work_dir, prefix="blind-") as stage:
        for group_id, entries in groups.items():
            records = _stage_group(group_id, entries, Path(stage))
            group_scores = _score_group(records, model)
            result, top_paths = _prediction(group_id, records, group_scores)
            pending.append((result, top_paths, group_scores))
            scores.extend(group_scores)
        del model
        session = LocalQwenReview(log_path=work_dir / "testa-llama.log") if review else nullcontext()
        with session as reviewer:
            for row, paths, group_scores in pending:
                _finish_prediction(row, paths, group_scores, reviewer)
                print(f"{row['group_id']} {row['candidate_count']} photos, review {row['review_status']}", flush=True)
    predictions = out_dir / "testa_predictions.csv"
    _write_csv(out_dir / "testa_scores.csv", scores)
    _write_csv(predictions, [row for row, _, _ in pending])
    metadata = {
        "local_time": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "group_count": len(groups), "candidate_count": len(scores),
        "aesthetic_success_count": sum(row["aesthetic_status"] == "success" for row in scores),
        "quality_success_count": sum(row["quality_status"] == "success" for row in scores),
        "nima_model": model_id, "nima_revision": NIMA_REVISION,
        "quality_weight": QUALITY_WEIGHT, "aesthetic_weight": AESTHETIC_WEIGHT,
        "review_enabled": review, "review_model": QWEN_MODEL_ID, "review_revision": QWEN_REVISION,
        "llama_build": LLAMA_BUILD, "review_limit": REVIEW_LIMIT, "review_seed": REVIEW_SEED,
        "review_long_edge": REVIEW_IMAGE_EDGE, "review_prompt": REVIEW_PROMPT,
        "dataset": _dataset_fingerprint(groups), "predictions_sha256": _sha256(predictions),
        "scores_sha256": _sha256(out_dir / "testa_scores.csv"),
    }
    _write_json(predictions.with_suffix(".json"), metadata)
    return metadata


def _compare_group(row: dict, entries: list[tuple[Path, str]]) -> dict:
    sources = {_alias(index): path.stem for index, (path, _) in enumerate(entries, 1)}
    truth = [_alias(index) for index, (path, _) in enumerate(entries, 1) if path.name.casefold() == "gt.jpg"]
    if len(truth) != 1:
        raise ValueError(f"{row['group_id']} requires one ground truth file")
    true_id = truth[0]
    comparison = {
        "group_id": row["group_id"], "candidate_count": row["candidate_count"],
        "truth_source_id": sources[true_id], "truth_candidate_alias": true_id,
    }
    for method in METHODS:
        prediction = row[f"{method}_id"]
        comparison[f"{method}_source_id"] = sources[prediction] if prediction else None
        comparison[f"{method}_hit"] = int(prediction == true_id)
        comparison[f"{method}_selected_aesthetic"] = row[f"{method}_aesthetic"] or None
    top = json.loads(row["top_candidates"])
    comparison.update(
        candidate_source_ids=json.dumps([sources[candidate] for candidate in top]),
        truth_in_top_candidates=int(true_id in top),
        changed=int(row["combined_id"] != row["reviewed_id"]),
        review_status=row["review_status"], review_reason=row["review_reason"],
        review_error=row["review_error"],
        review_requested=int(row["review_requested"]), review_sent=int(row["review_sent"]),
        review_ms=row["review_ms"] or None,
    )
    return comparison


def _summarize(rows: list[dict], metadata: dict) -> dict:
    count = len(rows)
    results = {}
    for method in METHODS:
        hits = sum(row[f"{method}_hit"] for row in rows)
        coverage = sum(row[f"{method}_source_id"] is not None for row in rows)
        aesthetic = [float(row[f"{method}_selected_aesthetic"]) for row in rows
                     if row[f"{method}_selected_aesthetic"] is not None]
        results[method] = {
            "top1_hits": hits, "top1_rate": hits / count, "coverage_count": coverage,
            "coverage_rate": coverage / count, "selected_aesthetic_count": len(aesthetic),
            "mean_selected_aesthetic": mean(aesthetic) if aesthetic else None,
        }
    sent = sum(row["review_sent"] for row in rows)
    statuses = Counter(row["review_status"] for row in rows)
    corrected = sum(not row["combined_hit"] and row["reviewed_hit"] for row in rows)
    regressed = sum(row["combined_hit"] and not row["reviewed_hit"] for row in rows)
    elapsed = [float(row["review_ms"]) for row in rows if row["review_status"] == "success"]
    return {
        "group_count": count, "candidate_count": metadata["candidate_count"],
        "aesthetic_success_count": metadata["aesthetic_success_count"],
        "quality_success_count": metadata["quality_success_count"], "methods": results,
        "review": {
            "requested_groups": sum(row["review_requested"] for row in rows),
            "actual_model_requests": sent, "successes": statuses["success"],
            "success_rate": statuses["success"] / sent if sent else None,
            "statuses": dict(statuses), "changed_groups": sum(row["changed"] for row in rows),
            "corrected_groups": corrected, "regressed_groups": regressed,
            "top1_delta_percentage_points": 100 * (corrected - regressed) / count,
            "truth_in_candidates": sum(row["truth_in_top_candidates"] for row in rows),
            "median_success_ms": median(elapsed) if elapsed else None,
        },
        "prediction_sha256": metadata["predictions_sha256"],
    }


def evaluate_test_set(predictions: Path, truth_dir: Path, out_dir: Path) -> dict:
    metadata = json.loads(predictions.with_suffix(".json").read_text(encoding="utf-8"))
    if _sha256(predictions) != metadata["predictions_sha256"]:
        raise ValueError("The locked prediction file has changed")
    groups = _manifest(truth_dir)
    if _dataset_fingerprint(groups) != metadata["dataset"]:
        raise ValueError("The candidate files differ from the locked prediction run")
    prediction_rows = _read_csv(predictions)
    if [row["group_id"] for row in prediction_rows] != list(groups):
        raise ValueError("Prediction groups do not match the verified dataset")
    rows = [_compare_group(row, groups[row["group_id"]]) for row in prediction_rows]
    summary = _summarize(rows, metadata)
    _write_csv(out_dir / "testa_comparison.csv", rows)
    _write_json(out_dir / "summary.json", summary)
    return summary


def _sample_records(samples: Path, work_dir: Path) -> tuple[list[dict], list[str]]:
    manifest = _read_csv(samples / "cases_manifest.csv")
    records = preprocess_images(
        [samples / row["file_name"] for row in manifest],
        group_id="regression", output_dir=work_dir / "sample" / "processed",
    )
    return records, [row["expected_status"] for row in manifest]


def _pilot(samples: Path, work_dir: Path) -> dict:
    public_photo = samples / "05_face_astronaut.png"
    directory = work_dir / "pilot"
    directory.mkdir(parents=True, exist_ok=True)
    photo = read_scoring_image(public_photo)
    width, height = photo.size
    boxes = [(0, 0, width, height), (0, 0, int(width * .66), height),
             (int(width * .44), 0, width, int(height * .82))]
    paths = []
    for index, box in enumerate(boxes, 1):
        path = directory / f"view{index}.png"
        photo.crop(box).save(path)
        paths.append(path)
    records = preprocess_images(paths, group_id="pilot", output_dir=directory / "processed")
    candidates = [record["image_path"] for record in records]
    results = []
    with LocalQwenReview(log_path=work_dir / "pilot-llama.log") as reviewer:
        for count in (2, 3):
            before = reviewer.requests_sent
            started = perf_counter()
            result = review_candidates(candidates[:count], complete=reviewer.complete)
            result.update(candidates=count, requests=reviewer.requests_sent - before,
                          elapsed_ms=(perf_counter() - started) * 1000)
            results.append(result)
    return {"source": public_photo.name, "candidate_boxes": boxes, "results": results}


def run_sample(samples: Path, out_dir: Path, work_dir: Path, *, review: bool) -> dict:
    model = _cpu_model()
    records, expected = _sample_records(samples, work_dir)
    scores = evaluate_aesthetics_batch(records, model=model)
    actual = [row["status"] for row in scores]
    quality = {row["image_id"]: row for row in reversed(evaluate_quality_batch(records)) if row["image_id"]}
    for row in scores:
        row["quality_score"] = quality.get(row["image_id"], {}).get("quality_score")
        if row["status"] == "success" and row["image_id"] not in quality:
            raise RuntimeError("Failed to join a valid aesthetic row with B's results")
    _write_csv(out_dir / "aesthetics.csv", scores)
    summary = {"files": len(scores), "status_counts": dict(Counter(actual)), "expected_status_match": actual == expected}
    del model
    if review:
        summary["review_pilot"] = _pilot(samples, work_dir)
    _write_json(out_dir / "sample_summary.json", summary)
    return summary


def _processor() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
            return winreg.QueryValueEx(cpu, "ProcessorNameString")[0]
    return platform.processor()


def _bench(model, inputs: list[Image.Image]) -> dict:
    for _ in range(2):
        model.predict(inputs)
    samples = []
    for _ in range(5):
        started = perf_counter()
        model.predict(inputs)
        samples.append((perf_counter() - started) * 1000)
    return {
        "batch_size": len(inputs), "warmup_batches": 2,
        "batch_ms_samples": samples, "batch_ms_median": median(samples),
        "images_per_second": len(inputs) * len(samples) * 1000 / sum(samples),
    }


def run_benchmark(samples: Path, out_dir: Path, work_dir: Path) -> dict:
    import timm
    import torch
    import torchvision

    torch.set_num_threads(4)
    started = perf_counter()
    model = load_nima(cached=False)
    load_ms = (perf_counter() - started) * 1000
    records, _ = _sample_records(samples, work_dir)
    valid = [record for record in records if record["status"] == "success"]
    images = [read_scoring_image(record["image_path"]) for record in valid[:4]]
    latency = [_bench(model, images[:1]), _bench(model, images)]
    framing = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, record, image in zip(("landscape", "portrait"), valid[:2], images):
        size = image.size
        short = min(size)
        resized = tuple(int(side * model.input_size / short) for side in size)
        x, y = [int(round((side - model.input_size) / 2)) for side in resized]
        filename = f"nima_input_{label}.png"
        model.vision.to_pil_image(model.framed_input(image)).save(out_dir / filename)
        framing.append({
            "source_id": record["source_id"], "original_size": size, "resized_size": resized,
            "center_crop_box_on_resized": [x, y, x + model.input_size, y + model.input_size],
            "model_input_preview": filename,
        })
    summary = {
        "model": NIMA_MODEL_ID, "checkpoint_revision": NIMA_REVISION, "checkpoint_url": NIMA_WEIGHT_URL,
        "checkpoint_sha256": NIMA_WEIGHT_SHA256, "checkpoint_bytes": model.weights_path.stat().st_size,
        "parameters": sum(p.numel() for p in model.network.parameters()),
        "backbone": "inception_resnet_v2", "device": "CPU", "precision": "float32",
        "input": {"shape": [3, model.input_size, model.input_size], "mean": model.mean, "std": model.std,
                  "resize": "shorter side, bilinear with antialiasing", "center_crop": True},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "timm": timm.__version__,
                     "opencv": cv2.__version__, "pillow": PIL.__version__},
        "os": platform.platform(), "cpu": _processor(), "logical_cpus": os.cpu_count(),
        "torch_inference_threads": torch.get_num_threads(), "checkpoint_and_model_load_ms": load_ms,
        "timing_scope": "Warm runs include image tensor conversion, resize, crop, normalization, network, and list output. Image decoding and imports are outside these numbers.",
        "timings": latency, "framing_examples": framing,
    }
    _write_json(out_dir / "performance.json", summary)
    return summary


def run_crop(image_path: Path, group_id: str, out_dir: Path, work_dir: Path) -> dict:
    [parent] = preprocess_images([image_path], group_id=group_id, output_dir=work_dir / "crop" / "processed")
    if parent["status"] != "success":
        raise ValueError(parent["error"])
    candidates = generate_crops(parent["image_path"], output_dir=work_dir / "crop" / "candidates")
    quality = {row["crop_id"]: row for row in evaluate_crop_quality(parent, candidates)}
    scores = evaluate_crop_aesthetics(parent, candidates, model=_cpu_model())
    for row, candidate in zip(scores, candidates):
        row.update(source=candidate["source"], box=json.dumps(candidate["box"]),
                   width=candidate["width"], height=candidate["height"],
                   quality_score=quality[row["crop_id"]]["quality_score"],
                   face_detector=candidate["generation_stats"]["face_detector"])
    _write_csv(out_dir / "crop_aesthetics.csv", scores)
    return {"image_id": parent["image_id"], "candidates": len(scores),
            "successes": sum(row["status"] == "success" for row in scores),
            "face_detector": scores[0]["face_detector"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "benchmark", "predict", "evaluate", "crop"):
        command = commands.add_parser(name)
        command.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
        if name != "evaluate":
            command.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
        if name in {"sample", "benchmark"}:
            command.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
        if name in {"sample", "predict"}:
            command.add_argument("--review", action="store_true")
        if name == "predict":
            command.add_argument("--input-dir", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--predictions", type=Path, required=True)
            command.add_argument("--truth-dir", type=Path, required=True)
        if name == "crop":
            command.add_argument("--image", type=Path, required=True)
            command.add_argument("--group-id", required=True)
    args = parser.parse_args()
    if args.command == "sample":
        summary = run_sample(args.samples, args.out_dir, args.work_dir, review=args.review)
    elif args.command == "benchmark":
        summary = run_benchmark(args.samples, args.out_dir, args.work_dir)
    elif args.command == "predict":
        summary = predict_test_set(args.input_dir, args.out_dir, args.work_dir, review=args.review)
        summary.pop("dataset")
    elif args.command == "evaluate":
        summary = evaluate_test_set(args.predictions, args.truth_dir, args.out_dir)
    else:
        summary = run_crop(args.image, args.group_id, args.out_dir, args.work_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
