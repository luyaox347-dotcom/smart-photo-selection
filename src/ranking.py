from math import isfinite


def calculate_ranking(
    quality_results: list[dict],
    aesthetics_results: list[dict],
    quality_weight: float = 0.7,
    aesthetic_weight: float = 0.3,
    *, strategy: str = "quality", quality_margin: float = 0.2,
) -> list[dict]:
    """按 image_id 合并评分并排序；两个分数均为 0-10。"""
    if strategy not in {"quality", "quality_then_aesthetic", "weighted"}:
        raise ValueError("未知排序策略")
    if not isfinite(quality_margin) or quality_margin < 0:
        raise ValueError("画质容差必须为有限非负数")
    if not 0 <= quality_weight <= 1 or not 0 <= aesthetic_weight <= 1:
        raise ValueError("权重必须在0到1之间")
    if abs(quality_weight + aesthetic_weight - 1.0) > 1e-8:
        raise ValueError("quality_weight 与 aesthetic_weight 之和必须为1")

    quality_by_id = {x["image_id"]: x for x in quality_results if x.get("status", "success") == "success" and x.get("quality_score") is not None}
    aesthetic_by_id = {x["image_id"]: x for x in aesthetics_results if x.get("status", "success") == "success" and x.get("aesthetic_score") is not None}
    common_ids = set(quality_by_id) if strategy != "weighted" else set(quality_by_id) & set(aesthetic_by_id)

    ranked = []
    for image_id in common_ids:
        q = float(quality_by_id[image_id]["quality_score"])
        a = float(aesthetic_by_id[image_id]["aesthetic_score"]) if image_id in aesthetic_by_id else None
        if not (isfinite(q) and 0 <= q <= 10 and (a is None or (isfinite(a) and 0 <= a <= 10))):
            raise ValueError(f"{image_id} 的评分必须在0到10之间")
        ranked.append({
            "image_id": image_id,
            "quality_score": q,
            "aesthetic_score": a,
            "final_score": round(quality_weight * q + aesthetic_weight * a, 4) if strategy == "weighted" else q,
            "quality_status": quality_by_id[image_id].get("status", "success"),
            "aesthetic_status": aesthetic_by_id.get(image_id, {}).get("status", "unavailable" if a is None else "success"),
        })

    ranked.sort(key=lambda x: (-x["final_score"], x["image_id"]))
    if strategy == "quality_then_aesthetic" and ranked:
        best = max(x["quality_score"] for x in ranked)
        for item in ranked:
            item["aesthetic_eligible"] = best - item["quality_score"] <= quality_margin + 1e-9
        eligible = [x for x in ranked if x["aesthetic_eligible"]]
        # Compare aesthetics only when every shortlisted candidate has a score.
        if all(x["aesthetic_score"] is not None for x in eligible):
            eligible.sort(key=lambda x: (-x["aesthetic_score"], -x["quality_score"], x["image_id"]))
        ranked = eligible + [x for x in ranked if not x["aesthetic_eligible"]]
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked
