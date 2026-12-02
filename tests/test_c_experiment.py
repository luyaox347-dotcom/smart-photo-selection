import csv
import json

import pytest
from PIL import Image

from scripts.run_c_experiment import evaluate_test_set, predict_test_set


class BrightestProbe:
    model_id = "test-probe"

    def predict(self, images):
        return [
            [0.0] * 9 + [1.0] if image.getpixel((0, 0))[0] == 255 else [1.0] + [0.0] * 9
            for image in images
        ]


@pytest.fixture
def example(tmp_path):
    inputs = tmp_path / "input"
    group = inputs / "A01"
    group.mkdir(parents=True)
    Image.new("RGB", (32, 40), "white").save(group / "GT.jpg")
    Image.new("RGB", (40, 32), "black").save(group / "07.png")
    return inputs, tmp_path / "scores", tmp_path / "scratch"


def test_predict_anonymizes_both_candidates_then_evaluation_maps_ids(example):
    inputs, out, work = example
    predict_test_set(inputs, out, work, model=BrightestProbe())
    predictions = out / "testa_predictions.csv"
    blinded = predictions.read_text(encoding="utf-8")
    assert "GT" not in blinded
    with (out / "testa_scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["candidate_alias"] for row in rows} == {"P001", "P002"}
    assert sorted(float(row["aesthetic_score"]) for row in rows) == [0.0, 10.0]

    summary = evaluate_test_set(predictions, inputs, out)

    assert summary["methods"]["aesthetic"]["top1_hits"] == 1
    assert summary["methods"]["aesthetic"]["top1_rate"] == 1
    assert summary["review"]["success_rate"] is None
    with (out / "testa_comparison.csv").open(encoding="utf-8", newline="") as stream:
        [comparison] = list(csv.DictReader(stream))
    assert comparison["truth_source_id"] == comparison["aesthetic_source_id"] == "GT"
    assert predictions.read_text(encoding="utf-8") == blinded


def test_evaluation_detects_a_changed_dataset_or_prediction(example):
    inputs, out, work = example
    predict_test_set(inputs, out, work, model=BrightestProbe())
    predictions = out / "testa_predictions.csv"
    lock_file = predictions.with_suffix(".json")
    assert json.loads(lock_file.read_text(encoding="utf-8"))["predictions_sha256"]
    with predictions.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="prediction file"):
        evaluate_test_set(predictions, inputs, out)

    predict_test_set(inputs, out, work, model=BrightestProbe())
    Image.new("RGB", (10, 10), "blue").save(inputs / "A01" / "08.png")
    with pytest.raises(ValueError, match="candidate files"):
        evaluate_test_set(predictions, inputs, out)
