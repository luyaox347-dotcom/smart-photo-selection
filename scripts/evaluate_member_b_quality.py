"""Evaluate technical quality with selection_v2 rankings and fixed candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG, QualityConfig
from config.settings import SUPPORTED_EXTENSIONS
from src.preprocessing import preprocess_images
from src.quality import evaluate_quality_batch, export_quality_csv
from src.ranking import calculate_ranking

SEED = 20261214
TOLERANCE = 1e-9


def read_labels(path, groups):
    """Return ordered tiers and separately identified rejects for selected groups."""
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["group_id"].strip()
            if group not in groups:
                continue
            ranking = [part.strip() for part in row["ranked_image_ids"].split(">")]
            tied = [part.strip() for part in row["tie_image_ids"].split("|") if part.strip()]
            rejects = [part.strip() for part in row["reject_image_ids"].split("|") if part.strip()]
            ids = ranking + rejects
            if (group in labels or len(ids) != len(set(ids)) or set(ids) != set(groups[group])
                    or not set(tied).issubset(ranking) or len(tied) != len(set(tied))):
                raise ValueError(f"Inconsistent annotation or candidates for {group}")
            tiers = [(item,) for item in ranking]
            if tied:
                positions = sorted(ranking.index(item) for item in tied)
                if len(positions) < 2 or positions != list(range(positions[0], positions[-1] + 1)):
                    raise ValueError(f"Expected a contiguous tied tier for {group}")
                tiers[positions[0]:positions[-1] + 1] = [tuple(tied)]
            labels[group] = (tiers, rejects)
    if set(labels) != set(groups):
        raise ValueError("Some groups have no annotations")
    return labels


def inventory(root):
    groups = {}
    for split in ("train", "dev", "test"):
        groups[split] = {}
        for folder in sorted((root / split).glob("*")):
            if not folder.is_dir():
                continue
            files = sorted(
                p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            by_id = {p.stem: p for p in files}
            if len(by_id) != len(files) or len(by_id) < 2:
                raise ValueError(f"Invalid candidate list for {folder}")
            groups[split][folder.name] = by_id
    return groups


def audit(groups):
    """Flag cross-split duplicates and perceptual candidates for manual review."""
    photos, shared, formats, unreadable, matches = [], [], {}, [], []
    for split, group_map in groups.items():
        for group, files in group_map.items():
            shared.extend(
                (split, other, group) for other in groups
                if other < split and group in groups[other]
            )
            for path in files.values():
                file_hash = hashlib.sha256(path.read_bytes()).digest()
                pixel_hash = None
                signatures = []
                try:
                    with Image.open(path) as source:
                        tag = source.format
                        rgb = ImageOps.exif_transpose(source).convert("RGB")
                    formats[tag] = formats.get(tag, 0) + 1
                    pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).digest()
                    for size, axis in [((9, 8), 1), ((8, 9), 0)]:
                        gray = np.asarray(rgb.convert("L").resize(size, Image.Resampling.LANCZOS))
                        bits = np.diff(gray.astype(np.int16), axis=axis) > 0
                        signatures.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    unreadable.append(str(path))
                photos.append((split, path, file_hash, pixel_hash, signatures))
    for left, right in combinations(photos, 2):
        a, p, file_a, pixel_a, hashes_a = left
        b, q, file_b, pixel_b, hashes_b = right
        if a == b:
            continue
        distance = sum((x ^ y).bit_count() for x, y in zip(hashes_a, hashes_b))
        exact = file_a == file_b or (pixel_a is not None and pixel_a == pixel_b)
        if exact or (hashes_a and hashes_b and distance <= 10):
            matches.append(dict(left=str(p), right=str(q), exact=exact, distance=distance))
    return dict(shared_group_ids=shared, matches=matches, formats=formats, unreadable=unreadable,
                counts={s: dict(groups=len(g), images=sum(map(len, g.values()))) for s, g in groups.items()})


def split_for_exploration(groups):
    """Use declared dev if available. Otherwise partition the training pool by group."""
    if groups["dev"]:
        return groups["train"], groups["dev"]
    ids = sorted(groups["train"])
    if len(ids) < 4:
        raise ValueError("Need at least four annotated training groups for an exploratory split")
    random.Random(SEED).shuffle(ids)
    n_dev = max(1, round(0.4 * len(ids)))
    return ({key: groups["train"][key] for key in ids[n_dev:]},
            {key: groups["train"][key] for key in ids[:n_dev]})


def collect(groups, output, config=DEFAULT_QUALITY_CONFIG):
    started = perf_counter()
    rows = []
    for group, candidates in sorted(groups.items()):
        records = preprocess_images(candidates.values(), group_id=group, output_dir=output / "processed")
        rows.extend(evaluate_quality_batch(records, config=config))
    elapsed = perf_counter() - started
    export_quality_csv(rows, output / "scores.csv")
    return rows, elapsed


def evaluate(rows, labels, elapsed):
    grouped = {group: [] for group in labels}
    for row in rows:
        grouped[row["group_id"]].append(row)
    predictions = []
    concordant = discordant = model_only_ties = human_only_ties = pair_count = 0
    all_model_ties = candidate_pairs = 0
    for group, candidates in sorted(grouped.items()):
        tiers, rejects = labels[group]
        ranked = calculate_ranking(candidates, [], strategy="quality")
        source_ids = {r["image_id"]: r["source_id"] for r in candidates}
        scores = {source_ids[r["image_id"]]: r["quality_score"] for r in ranked}
        predicted = next(iter(scores), None)
        hit = predicted in tiers[0]
        top_tie = len(scores) > 1 and abs(next(iter(scores.values())) - list(scores.values())[1]) <= TOLERANCE
        failures = {r["source_id"]: r["error"] for r in candidates if r["status"] != "success"}
        if not scores.keys() & set(tiers[0]):
            hit = False
        predictions.append(dict(group_id=group, prediction=predicted, human_top=tiers[0],
                                hit=hit, top_tie=top_tie, reject_selected=predicted in rejects,
                                ranked_scores=scores, failures=failures))
        ranks = {item: index for index, tier in enumerate(tiers) for item in tier}
        for a, b in combinations(scores, 2):
            model_tie = abs(scores[a] - scores[b]) <= TOLERANCE
            candidate_pairs += 1
            all_model_ties += model_tie
            if a not in ranks or b not in ranks:
                continue
            human_order = np.sign(ranks[b] - ranks[a])
            if human_order:
                pair_count += 1
                concordant += not model_tie and human_order > 0
                discordant += not model_tie and human_order < 0
                model_only_ties += model_tie
            else:
                human_only_ties += not model_tie
    denominator = sqrt((concordant + discordant + model_only_ties)
                       * (concordant + discordant + human_only_ties))
    successful = [r for r in rows if r["status"] == "success"]
    hits = sum(r["hit"] for r in predictions)
    raw = [row["sharpness_raw"] for row in successful]
    return dict(
        images=len(rows), scored_images=len(successful), groups=len(predictions), hits=hits,
        top1=hits / len(predictions) if predictions else None,
        sharpness_full=sum(r["sharpness_score"] == 10 for r in successful),
        sharpness_percentiles=np.percentile(raw, [0, 25, 50, 75, 90, 100]).tolist() if raw else [],
        top_tie_groups=sum(r["top_tie"] for r in predictions),
        score_tied_pairs=all_model_ties, scored_candidate_pairs=candidate_pairs,
        strict_rank_pairs=pair_count, pair_accuracy=(concordant + 0.5 * model_only_ties) / pair_count if pair_count else None,
        kendall_tau_b=(concordant - discordant) / denominator if denominator else None,
        mean_scoring_ms=mean(r["read_time_ms"] + r["compute_time_ms"] for r in successful) if successful else None,
        elapsed_seconds=elapsed, predictions=predictions,
    )


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen-config", type=Path,
                        help="Run E00 and one frozen configuration on the declared test split")
    args = parser.parse_args()
    groups = inventory(args.dataset)
    if args.frozen_config:
        if not groups["test"]:
            parser.error("The declared test split is empty")
        config_data = json.loads(args.frozen_config.read_text(encoding="utf-8"))
        frozen = QualityConfig(**config_data.get("config", config_data))
        audit_result = audit(groups)
        if audit_result["shared_group_ids"] or audit_result["matches"]:
            parser.error("Cross-split overlap requires review before independent evaluation")
        labels = read_labels(args.dataset / "annotations.csv", groups["test"])
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "audit.json", audit_result)
        cv2.setNumThreads(1)
        for name, config in [("E00", DEFAULT_QUALITY_CONFIG), ("frozen", frozen)]:
            output = args.output / name
            rows, elapsed = collect(groups["test"], output, config)
            write_json(output / "summary.json", evaluate(rows, labels, elapsed))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    train, dev = split_for_exploration(groups)
    write_json(args.output / "audit.json", {
        "declared": audit(groups),
        "exploratory": audit(dict(train=train, dev=dev, test=groups["test"])),
        "split_seed": SEED, "train": sorted(train), "dev": sorted(dev),
    })
    for split, candidates in [("train", train), ("dev", dev)]:
        labels = read_labels(args.dataset / "annotations.csv", candidates)
        output = args.output / split
        rows, elapsed = collect(candidates, output)
        result = evaluate(rows, labels, elapsed)
        write_json(output / "summary.json", result)
        print(split, {k: v for k, v in result.items() if k != "predictions"})


if __name__ == "__main__":
    main()
