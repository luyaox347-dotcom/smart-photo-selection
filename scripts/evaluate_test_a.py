"""Run the frozen base ranking on testA and compare predictions with GT.jpg."""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_selection


def evaluate(root: Path, output_dir: Path, strategy: str = "quality", quality_margin: float = 0.2) -> dict:
    rows = []
    for group in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("A")):
        gt = group / "GT.jpg"
        candidates = sorted(p for p in group.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not gt.is_file() or not candidates:
            rows.append({"group_id": group.name, "prediction_id": "", "ground_truth_id": gt.stem if gt.exists() else "", "correct": False, "status": "invalid_group", "error": "missing GT.jpg or candidate images", "candidate_count": len(candidates), "elapsed_seconds": 0})
            continue
        result = run_selection(candidates, output_dir=output_dir / group.name, group_id=group.name, review=False, suggest_crops=False, strategy=strategy, quality_margin=quality_margin)
        (output_dir / group.name / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        recommendation = result["recommendation"]
        # GT.jpg is an explicit candidate and the ground-truth choice for this benchmark.
        prediction = ""
        if recommendation:
            record = next((item for item in result["images"] if item.get("image_id") == recommendation["image_id"]), None)
            prediction = record.get("source_id", "") if record else ""
        truth = "GT"
        errors = "; ".join(f"{e.get('stage')}: {e.get('message')}" for e in result["errors"])
        rows.append({"group_id": group.name, "prediction_id": prediction, "ground_truth_id": truth,
                     "correct": bool(prediction and prediction == truth), "status": result["status"],
                     "error": errors, "candidate_count": len(candidates), "elapsed_seconds": result["elapsed_seconds"]})
    scored = [r for r in rows if r["status"] == "success"]
    hits = sum(r["correct"] for r in scored)
    summary = {"dataset": str(root), "group_count": len(rows), "scored_groups": len(scored), "hits": hits,
               "accuracy": hits / len(scored) if scored else None,
               "unscored_groups": [r["group_id"] for r in rows if r["status"] != "success"],
               "incorrect_groups": [r["group_id"] for r in scored if not r["correct"]],
               "mean_elapsed_seconds": sum(r["elapsed_seconds"] for r in rows) / len(rows) if rows else 0,
               "strategy": strategy, "quality_margin": quality_margin,
               "method": "GT.jpg included as a candidate; hit iff selected source_id is GT; multimodal review disabled"}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "testa_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["group_id"])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=Path("data/testA"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/testA"))
    parser.add_argument("--strategy", choices=["quality", "quality_then_aesthetic", "weighted"], default="quality")
    parser.add_argument("--quality-margin", type=float, default=0.2)
    args = parser.parse_args()
    summary = evaluate(args.dataset, args.output_dir, args.strategy, args.quality_margin)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
