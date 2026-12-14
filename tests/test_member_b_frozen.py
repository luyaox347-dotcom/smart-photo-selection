from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
from PIL import Image

from scripts.analyze_member_b_frozen import grade, pair_direction
from scripts import evaluate_member_b_frozen as test_runner
from scripts.train_member_b_quality import train
from src.member_b_frozen import load_frozen_candidates, score_frozen_batch
from src.quality import evaluate_quality, evaluate_quality_batch, export_quality_csv


def fixture_dataset(tmp_path):
    dataset = tmp_path / "dataset"
    group = dataset / "test" / "group_0021"
    group.mkdir(parents=True)
    rng = np.random.default_rng(42)
    for source in ("01", "02"):
        image = rng.integers(0, 255, (120, 160), dtype=np.uint8)
        Image.fromarray(image).save(group / f"{source}.png")
    (group.parent / "annotations.csv").write_text(
        "group_id,ranked_image_ids,tie_image_ids,reject_image_ids,primary_reason\n"
        "group_0021,01>02,,,smoke only\n", encoding="utf-8"
    )
    return dataset


def test_frozen_manifest_and_e00_match_production():
    models = load_frozen_candidates()
    assert list(models) == ["E00", "E01", "E03", "E06", "E06_strong"]
    assert models["E03"].config.sharpness_reference == 2049.2612403717876
    path = sorted(Path("data/sample/real_cases").glob("*.jpg"))[0]
    rows = [{"image_id": "record", "image_path": str(path), "status": "success"}]
    assert (score_frozen_batch(rows, models["E00"])[0]["quality_score"] ==
            evaluate_quality_batch(rows)[0]["quality_score"])


def test_all_frozen_candidates_write_independent_results(tmp_path):
    dataset = fixture_dataset(tmp_path)
    output = tmp_path / "results"
    summary = test_runner.run(dataset, output, None, mode="quality", options={})
    assert len(summary) == 5
    assert all(row["groups"] == 1 and row["scored_images"] == 2 for row in summary)
    assert (output / "E06_strong" / "scores.json").exists()
    with pytest.raises(FileExistsError):
        test_runner.run(dataset, output, None, mode="quality", options={})


def test_weighted_pipeline_uses_real_orchestration_and_restores_hooks(tmp_path, monkeypatch):
    dataset = fixture_dataset(tmp_path)
    output = tmp_path / "results"
    quality_hook = test_runner.pipeline.evaluate_quality_batch
    model = SimpleNamespace(model_id="simulated-test-model", weights_path="test-only")
    monkeypatch.setattr(test_runner, "load_nima", lambda: model)

    def score_aesthetics(records, *, model):
        return [{"image_id": row["image_id"], "status": "success", "aesthetic_score": float(i)}
                for i, row in enumerate(records, 1)]

    monkeypatch.setattr(test_runner, "evaluate_aesthetics_batch", score_aesthetics)
    result = test_runner.run(dataset, output, ["E00", "E06_strong"], mode="pipeline",
                             options={"strategy": "weighted", "suggest_crops": False, "review": False})
    assert len(result) == 2
    assert result[0]["pre_review_hits"] == result[0]["hits"]
    assert (output / "pipeline_vs_E00.csv").exists()
    assert test_runner.pipeline.evaluate_quality_batch is quality_hook


def test_known_scene_collision_stops_before_scoring(tmp_path):
    dataset = fixture_dataset(tmp_path)
    train = dataset / "train" / "group_0021"
    train.mkdir(parents=True)
    for source in ("01", "02"):
        (train / f"{source}.png").write_bytes((dataset / "test" / "group_0021" / f"{source}.png").read_bytes())
    output = tmp_path / "blocked"
    with pytest.raises(ValueError, match="Potential test leakage"):
        test_runner.run(dataset, output, None, mode="quality", options={})
    assert (output / "split_audit.json").exists()
    assert not (output / "comparison.csv").exists()


def test_order_reversal_is_graded_against_human_tier():
    before = pair_direction({"a": 1, "b": 2}, "a", "b")
    after = pair_direction({"a": 2, "b": 1}, "a", "b")
    assert grade(after, 1) > grade(before, 1)
    assert grade(after, -1) < grade(before, -1)
    assert grade(after, 0) == grade(before, 0)


def test_opt_in_path_and_batch_share_noise_results_and_csv(tmp_path):
    path = sorted(Path("data/sample/real_cases").glob("*.jpg"))[0]
    profiles = load_frozen_candidates()
    records = [{"image_id": "record", "image_path": str(path), "status": "success"}]
    for name in ("E06", "E06_strong"):
        batch = score_frozen_batch(records, profiles[name])[0]
        single = evaluate_quality(path, config=profiles[name].scoring_config)
        assert batch["status"] == single["status"] == "success"
        assert batch["quality_score"] == pytest.approx(single["quality_score"])
        columns = export_quality_csv([batch], tmp_path / f"{name}.csv").read_text(encoding="utf-8-sig")
        assert "sigma_flat,structural_sharpness_score,noise_score" in columns


def test_training_cli_function_writes_new_config_from_only_train_groups(tmp_path):
    dataset = fixture_dataset(tmp_path)
    (dataset / "test").rename(dataset / "train")
    config_path = train(dataset, tmp_path / "fit", dataset / "train")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["groups"] == ["group_0021"]
    assert payload["fit"]["strict_pairs"] == 1
    assert sum(payload["config"]["weights"]) == pytest.approx(1)
    assert load_frozen_candidates()["E00"].config.noise_fusion is None
