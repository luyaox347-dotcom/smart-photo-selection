"""Fit a new E03 configuration from explicitly supplied training groups."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.quality import DEFAULT_QUALITY_CONFIG
from scripts.audit_member_b_annotations import audit_labels
from scripts.cross_validate_member_b_quality import fit_fold
from scripts.evaluate_member_b_quality import collect, inventory, write_json


def train(dataset: Path, output: Path, annotations_dir: Path | None = None) -> Path:
    """Fit only the train split and write a separate, reviewable configuration."""
    dataset, output = dataset.resolve(), output.resolve()
    if output.is_relative_to(dataset):
        raise ValueError("Training outputs must be outside the source dataset")
    groups = inventory(dataset)["train"]
    if not groups:
        raise ValueError("No training groups found")
    labels, _, audit = audit_labels(annotations_dir or dataset, groups)
    if audit["issues"]:
        raise ValueError(f"Invalid or non-training annotation rows: {audit['issues']}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    rows, _ = collect(groups, output / "training_scores")
    fitted, fit = fit_fold(rows, labels, DEFAULT_QUALITY_CONFIG, calibrate=True)
    target = output / "trained_config.json"
    write_json(target, {"config": asdict(fitted), "fit": fit, "annotation_audit": audit,
                        "groups": sorted(groups)})
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, help="Directory with a training-only annotations table")
    args = parser.parse_args()
    try:
        print(train(args.dataset, args.output, args.annotations_dir))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Training stopped: {exc}\n")


if __name__ == "__main__":
    main()
