from __future__ import annotations

"""End-to-end photo selection orchestration for A/B/C modules."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Iterable

from src.aesthetics import evaluate_aesthetics_batch
from src.cropping import generate_crops
from src.multimodal import LocalQwenReview, review_candidates
from src.preprocessing import preprocess_images
from src.quality import evaluate_crop_quality, evaluate_quality_batch
from src.ranking import calculate_ranking


def run_selection(
    image_paths: Iterable[str | Path], *, output_dir: str | Path | None = None,
    group_id: str | None = None, review: bool = False, suggest_crops: bool = True,
    quality_weight: float = 0.7, aesthetic_weight: float = 0.3,
    strategy: str = "quality", quality_margin: float = 0.2,
) -> dict:
    """Run preprocessing, real B/C scoring, ranking, optional review and crop suggestions."""
    started = perf_counter()
    paths = [Path(path) for path in image_paths]
    if output_dir is None:
        workspace = Path(".run") / "selection"
        workspace.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=workspace, prefix="batch-") as tmp:
            result = run_selection(paths, output_dir=tmp, group_id=group_id, review=review,
                                   suggest_crops=suggest_crops, quality_weight=quality_weight,
                                   aesthetic_weight=aesthetic_weight, strategy=strategy, quality_margin=quality_margin)
        return result
    images = preprocess_images(paths, group_id=group_id, output_dir=output_dir)
    quality = evaluate_quality_batch(images)
    aesthetics = evaluate_aesthetics_batch(images)
    quality_by_id = {r.get("image_id"): r for r in quality if r.get("image_id")}
    aesthetic_by_id = {r.get("image_id"): r for r in aesthetics if r.get("image_id")}
    errors = []
    for row in images:
        if row["status"] != "success":
            errors.append({"image_id": row.get("image_id"), "original_path": row["original_path"], "stage": "preprocessing", "message": row.get("error")})
        elif quality_by_id.get(row["image_id"], {}).get("status") != "success":
            errors.append({"image_id": row["image_id"], "original_path": row["original_path"], "stage": "quality", "message": quality_by_id[row["image_id"]].get("error")})
        elif aesthetic_by_id.get(row["image_id"], {}).get("status") != "success":
            errors.append({"image_id": row["image_id"], "original_path": row["original_path"], "stage": "aesthetics", "message": aesthetic_by_id[row["image_id"]].get("error")})
    ranking = calculate_ranking(quality, aesthetics, quality_weight, aesthetic_weight, strategy=strategy, quality_margin=quality_margin)
    review_result = None
    if review and ranking:
        path_by_id = {r["image_id"]: r["image_path"] for r in images if r.get("status") == "success"}
        try:
            with LocalQwenReview(log_path=Path(output_dir) / "qwen.log") as reviewer:
                review_result = review_candidates([path_by_id[r["image_id"]] for r in ranking[:3]], complete=reviewer.complete)
        except Exception as exc:
            review_result = {"selected_image_id": ranking[0]["image_id"], "status": "fallback", "reason": "复核不可用，保留基础排序第一名。", "error": str(exc)}
    recommendation = ranking[0] if ranking else None
    if review_result and review_result.get("selected_image_id"):
        selected = next((r for r in ranking if r["image_id"] == review_result["selected_image_id"]), None)
        if selected:
            recommendation = dict(selected, reason=review_result.get("reason", ""), review_status=review_result.get("status"))
    crop_suggestions = []
    if suggest_crops:
        for parent in images:
            if parent.get("status") != "success":
                continue
            try:
                crops = generate_crops(parent["image_path"], output_dir=Path(output_dir) / "crops")
                qrows = evaluate_crop_quality(parent, crops)
                crop_suggestions.extend(qrows)
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append({"image_id": parent["image_id"], "stage": "crops", "message": str(exc)})
    return {"images": images, "quality": quality, "aesthetics": aesthetics,
            "ranking": ranking, "recommendation": recommendation, "review": review_result,
            "crop_suggestions": crop_suggestions, "status": "success" if ranking else "error",
            "errors": errors, "elapsed_seconds": round(perf_counter() - started, 3)}
