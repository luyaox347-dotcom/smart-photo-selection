from src.ranking import calculate_ranking


def test_ranking_orders_by_weighted_score():
    quality = [
        {"image_id": "a", "quality_score": 8.0},
        {"image_id": "b", "quality_score": 6.0},
    ]
    aesthetics = [
        {"image_id": "a", "aesthetic_score": 7.0},
        {"image_id": "b", "aesthetic_score": 9.0},
    ]
    result = calculate_ranking(quality, aesthetics, strategy="weighted")
    assert result[0]["image_id"] == "a"
    assert result[0]["rank"] == 1
    assert result[0]["final_score"] == 7.7


def test_quality_does_not_require_aesthetics():
    result = calculate_ranking([{"image_id": "a", "quality_score": 8}], [])
    assert result[0]["image_id"] == "a"


def test_aesthetic_only_selects_within_quality_margin():
    quality = [{"image_id": k, "quality_score": q} for k, q in [("a", 8), ("b", 7.8), ("c", 7.7)]]
    aesthetics = [{"image_id": k, "aesthetic_score": a} for k, a in [("a", 5), ("b", 6), ("c", 10)]]
    result = calculate_ranking(quality, aesthetics, strategy="quality_then_aesthetic", quality_margin=0.2)
    assert [r["image_id"] for r in result] == ["b", "a", "c"]
    result = calculate_ranking(quality, aesthetics[1:], strategy="quality_then_aesthetic")
    assert result[0]["image_id"] == "a"
