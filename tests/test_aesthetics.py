from pathlib import Path

import pytest
from PIL import Image

from src.aesthetics import (
    evaluate_aesthetics,
    evaluate_aesthetics_batch,
    evaluate_crop_aesthetics,
    nima_score,
)
from src.preprocessing import preprocess_images
from src.quality import evaluate_quality_batch


class ImageProbe:
    model_id = "test-probe"

    def predict(self, images):
        # Pixel-dependent scores make swapped and incorrectly cropped paths observable.
        return [
            [0.0] * 9 + [1.0] if image.getpixel((0, 0))[0] > 100 else [1.0] + [0.0] * 9
            for image in images
        ]


@pytest.mark.parametrize("probabilities, expected", [
    ([1.0] + [0.0] * 9, 0.0),
    ([0.1] * 10, 5.0),
    ([0.0] * 9 + [1.0], 10.0),
])
def test_nima_distribution_uses_fixed_rating_scale(probabilities, expected):
    assert nima_score(probabilities) == pytest.approx(expected)


def test_nonfinite_or_unnormalized_probabilities_are_rejected():
    for values in ([0.0] * 10, [float("nan")] * 10, [0.1] * 9, [-0.1, 1.1] + [0.0] * 8):
        with pytest.raises(ValueError):
            nima_score(values)


def test_batch_keeps_a_id_zero_score_and_failed_row(tmp_path):
    white = tmp_path / "照片 白.png"
    dark = tmp_path / "黑.png"
    bad = tmp_path / "损坏.jpg"
    Image.new("RGB", (70, 40), (255, 255, 255)).save(white)
    Image.new("RGB", (32, 68)).save(dark)
    bad.write_bytes(b"broken")
    records = preprocess_images([white, bad, dark], group_id="组_01", output_dir=tmp_path / "a")
    quality_by_id = {entry["image_id"]: entry for entry in reversed(evaluate_quality_batch(records))}
    scores = evaluate_aesthetics_batch(records, model=ImageProbe())

    assert [entry["image_id"] for entry in scores] == [entry["image_id"] for entry in records]
    assert [entry["aesthetic_score"] for entry in scores] == [10.0, None, 0.0]
    assert [entry["status"] for entry in scores] == ["success", "error", "success"]
    assert scores[1]["error"] == records[1]["error"]
    for entry in (scores[0], scores[2]):
        assert entry["source_id"] == quality_by_id[entry["image_id"]]["source_id"]
        assert entry["group_id"] == "组_01"
    assert evaluate_aesthetics_batch([records[2]], model=ImageProbe())[0]["aesthetic_score"] == 0.0


def test_single_and_batch_use_the_already_corrected_orientation(tmp_path):
    path = tmp_path / "旋转照片.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (70, 20)).save(path, exif=exif)

    class PortraitProbe:
        model_id = "portrait-probe"

        def predict(self, images):
            assert [image.size for image in images] == [(20, 70)]
            return [[0.1] * 10]

    records = preprocess_images([path], output_dir=tmp_path / "processed")
    single = evaluate_aesthetics(path, model=PortraitProbe(), output_dir=tmp_path / "single")
    scored = evaluate_aesthetics_batch(records, model=PortraitProbe())[0]
    assert single["image_id"] == scored["image_id"]
    assert single["aesthetic_score"] == scored["aesthetic_score"] == 5.0


def test_transparent_png_uses_same_gray_background_as_quality(tmp_path):
    path = tmp_path / "透明.png"
    Image.new("RGBA", (20, 10), (255, 255, 255, 0)).save(path)

    class GrayProbe:
        model_id = "gray-probe"

        def predict(self, images):
            assert images[0].mode == "RGB"
            assert images[0].getpixel((0, 0)) == (127, 127, 127)
            return [[0.1] * 10]

    [row] = preprocess_images([path], output_dir=tmp_path / "a")
    [score] = evaluate_aesthetics_batch([row], model=GrayProbe())
    assert score["aesthetic_score"] == 5.0


def test_missing_model_returns_error_for_only_viable_input(tmp_path, monkeypatch):
    path = tmp_path / "valid.png"
    Image.new("RGB", (10, 10)).save(path)
    records = preprocess_images([path, tmp_path / "missing.png"], output_dir=tmp_path / "a")
    monkeypatch.setenv("SMARTPHOTO_NIMA_WEIGHTS", str(tmp_path / "missing-model.pth"))

    scored = evaluate_aesthetics_batch(records)

    assert len(scored) == 2
    assert [row["aesthetic_score"] for row in scored] == [None, None]
    assert [row["status"] for row in scored] == ["error", "error"]
    assert "missing-model.pth" in scored[0]["error"]
    assert scored[1]["error"] == records[1]["error"]


def test_crop_scores_its_own_pixels_and_keeps_parent_id(tmp_path):
    original = tmp_path / "original.png"
    cropped = tmp_path / "crop.png"
    Image.new("RGB", (70, 30), (255, 255, 255)).save(original)
    Image.new("RGB", (30, 30)).save(cropped)
    [parent] = preprocess_images([original], output_dir=tmp_path / "a")
    candidate = {
        "image_id": parent["image_id"], "crop_id": "crop_01",
        "image_path": str(cropped), "source_image_path": parent["image_path"],
    }
    wrong_parent = dict(candidate, image_id="other", crop_id="wrong_parent")
    wrong_path = dict(candidate, source_image_path=original, crop_id="wrong_path")

    valid, mismatch, wrong_source = evaluate_crop_aesthetics(
        parent, [candidate, wrong_parent, wrong_path], model=ImageProbe()
    )

    assert valid["image_id"] == parent["image_id"]
    assert valid["crop_id"] == "crop_01"
    assert valid["aesthetic_score"] == 0.0
    assert Path(valid["image_path"]) == cropped
    assert all(row["status"] == "error" and row["aesthetic_score"] is None
               for row in (mismatch, wrong_source))
