"""Audit local selection_v2 annotations and freeze group/scene folds."""

from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import io
import random
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_member_b_quality import audit, inventory, write_json

FIELDS = ("group_id", "ranked_image_ids", "tie_image_ids", "reject_image_ids", "primary_reason")
FOLD_SEED = 20261215


def load_table(root):
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.stem.lower() == "annotations")
    if len(paths) != 1:
        raise ValueError(f"Expected one annotations file, found {[p.name for p in paths]}")
    path = paths[0]
    raw = path.read_bytes()
    if raw.startswith(codecs.BOM_UTF8):
        encodings = ("utf-8-sig",)
    elif raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ("utf-32",)
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8", "gb18030")
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Unsupported annotation encoding in {path.name}")
    first = text.splitlines()[0] if text.splitlines() else ""
    for delimiter in (",", "\t", ";"):
        header = next(csv.reader([first], delimiter=delimiter))
        if set(FIELDS).issubset(header) and len(header) == len(set(header)):
            break
    else:
        raise ValueError(f"No supported ranking table header in {path.name}")
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)), {
        "file": path.name, "extension": path.suffix, "encoding": encoding, "delimiter": delimiter,
        "columns": header, "sha256": hashlib.sha256(raw).hexdigest(),
    }


def audit_labels(root, groups):
    rows, metadata = load_table(root)
    labels, reasons, issues = {}, {}, []
    counts = Counter((row.get("group_id") or "").strip() for row in rows)
    for row_number, row in enumerate(rows, start=1):
        group = (row.get("group_id") or "").strip()
        if None in row or any(row.get(key) is None for key in FIELDS):
            issues.append({"record": row_number, "group": group, "issue": "invalid column count"})
            continue
        ranked = [item.strip() for item in row["ranked_image_ids"].split(">")]
        tied = [item.strip() for item in row["tie_image_ids"].split("|")] if row["tie_image_ids"].strip() else []
        rejects = [item.strip() for item in row["reject_image_ids"].split("|")] if row["reject_image_ids"].strip() else []
        combined = ranked + rejects
        photo_ids = set(groups.get(group, {}))
        mismatches = sorted(photo_ids.symmetric_difference(combined))
        problems = []
        if group not in groups or not re.fullmatch(r"group_\d+", group):
            problems.append("unknown or invalid group")
        if counts[group] != 1:
            problems.append("duplicate group")
        if not all(combined) or len(combined) != len(set(combined)):
            problems.append("empty or duplicate ranked/rejected ID")
        if mismatches:
            problems.append(f"photo/annotation ID mismatch: {mismatches}")
        positions = [i for i, item in enumerate(ranked) if item in tied]
        if tied and (len(tied) < 2 or len(tied) != len(set(tied)) or len(positions) != len(tied)
                     or positions != list(range(positions[0], positions[-1] + 1))):
            problems.append("tie must identify a contiguous ranked tier")
        if problems:
            issues.extend({"record": row_number, "group": group, "issue": p} for p in problems)
            continue
        tiers = [(item,) for item in ranked]
        if tied:
            tiers[positions[0]:positions[-1] + 1] = [tuple(tied)]
        labels[group] = (tiers, rejects)
        reasons[group] = row["primary_reason"].strip()
    for group in sorted(groups.keys() - counts.keys()):
        issues.append({"group": group, "issue": "missing annotation"})
    strict = tied_pairs = rejected = ranked_images = rejected_cross_pairs = 0
    for tiers, rejects in labels.values():
        ranked_count = sum(map(len, tiers))
        ties = sum(comb(len(tier), 2) for tier in tiers)
        strict += comb(ranked_count, 2) - ties
        tied_pairs += ties
        rejected += len(rejects)
        rejected_cross_pairs += ranked_count * len(rejects)
        ranked_images += ranked_count
    metadata.update(records=len(rows), valid_groups=len(labels), ranked_images=ranked_images,
                    rejected_images=rejected, strict_pairs=strict, tied_pairs=tied_pairs,
                    ranked_vs_rejected_pairs=rejected_cross_pairs, issues=issues)
    return labels, reasons, metadata


def scene_folds(groups, manual_clusters):
    """Keep visually related takes and duplicate-linked groups in the same fold."""
    duplicate_audit = audit({group: {group: photos} for group, photos in groups.items()})
    links = [(Path(m["left"]).parent.name, Path(m["right"]).parent.name)
             for m in duplicate_audit["matches"]]
    components = {group: {group} for group in groups}
    for cluster in [*manual_clusters, *links]:
        if len(cluster) < 2 or not set(cluster).issubset(groups):
            raise ValueError(f"Invalid scene cluster: {cluster}")
        merged = set.union(*(components[group] for group in cluster))
        for group in merged:
            components[group] = merged
    scenes = sorted({tuple(sorted(scene)) for scene in components.values()})
    if len(scenes) < 5:
        raise ValueError("Five folds require at least five scene components")
    random.Random(FOLD_SEED).shuffle(scenes)
    scenes.sort(key=len, reverse=True)
    validation = [[] for _ in range(5)]
    for scene in scenes:
        min(validation, key=len).extend(scene)
    return {
        "seed": FOLD_SEED, "manual_clusters": manual_clusters, "scene_components": sorted(scenes),
        "duplicate_audit": duplicate_audit,
        "folds": [{"fold": i, "train": sorted(groups.keys() - set(val)), "validation": sorted(val)}
                  for i, val in enumerate(validation, 1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", nargs="+", action="append", default=[])
    args = parser.parse_args()
    parts = inventory(args.dataset)
    groups = parts["train"]
    labels, reasons, metadata = audit_labels(args.dataset, groups)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata["directory_counts"] = {
        key: {"groups": len(part), "images": sum(map(len, part.values()))}
        for key, part in parts.items()
    }
    write_json(args.output / "annotation_audit.json", metadata)
    if metadata["issues"]:
        raise ValueError("Annotation issues found; see annotation_audit.json")
    write_json(args.output / "annotations_resolved.json", {
        group: {"tiers": tiers, "rejects": rejects, "reason": reasons[group],
                "paths": {item: str(path) for item, path in groups[group].items()}}
        for group, (tiers, rejects) in labels.items()
    })
    write_json(args.output / "folds.json", scene_folds(groups, args.scene))
    print(metadata)


if __name__ == "__main__":
    main()
