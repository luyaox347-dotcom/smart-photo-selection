import base64
import json
from io import BytesIO

import pytest
from PIL import Image

from src.multimodal import review_candidates


@pytest.fixture
def photos(tmp_path):
    candidates = []
    for name, color in (("A01__GT__deadbeef", "red"), ("A01__03__cafebabe", "green"),
                        ("A01__07__cafecafe", "blue"), ("A01__11__addaddad", "yellow")):
        path = tmp_path / f"{name}.png"
        exif = Image.Exif()
        exif[305] = "field-must-not-leak"
        Image.new("RGB", (800, 400), color).save(path, exif=exif)
        candidates.append(path)
    return candidates


def test_returns_full_id_for_the_requested_pixels_after_shuffling(photos):
    def choose_green(payload):
        serialized = json.dumps(payload)
        assert all(path.stem not in serialized for path in photos)
        contents = payload["messages"][1]["content"]
        pairs = list(zip(contents[1::2], contents[2::2]))
        assert len(pairs) == 3
        for text, item in pairs:
            assert text["type"] == "text" and item["type"] == "image_url"
            uri = item["image_url"]["url"]
            with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
                assert image.size == (512, 256)
                assert not image.getexif()
                red, green, blue = image.getpixel((0, 0))
                if green > max(red, blue):
                    label = text["text"].split()[-1]
                    return json.dumps({"selected_label": label, "reason": "主体完整，边缘留有余量。"})
        pytest.fail("green photo not passed to the model")

    result = review_candidates(photos, complete=choose_green, order_seed=2)

    assert result["status"] == "success"
    assert result["selected_image_id"] == photos[1].stem
    assert result["confidence"] is None
    assert result["reason"] == "主体完整，边缘留有余量。"


@pytest.mark.parametrize("response", [
    '{"selected_label":"Z","reason":"有视觉依据"}',
    '{"selected_label":"A","reason":" "}',
    "Photo A",
])
def test_invalid_model_output_preserves_baseline(photos, response):
    result = review_candidates(photos[:2], complete=lambda payload: response)
    assert result["status"] == "fallback"
    assert result["selected_image_id"] == photos[0].stem
    assert result["error"]


@pytest.mark.parametrize("failure", [TimeoutError("timeout"), RuntimeError("out of memory")])
def test_backend_failure_returns_baseline_and_reason(photos, failure):
    def unable_to_complete(payload):
        raise failure

    result = review_candidates(photos[:2], complete=unable_to_complete)
    assert result["status"] == "fallback"
    assert result["selected_image_id"] == photos[0].stem
    assert str(failure) in result["error"]


def test_empty_and_single_candidate_do_not_call_model(photos):
    def unexpected_call(payload):
        pytest.fail("the review should not call the backend")

    empty = review_candidates([], complete=unexpected_call)
    single = review_candidates(photos[:1], complete=unexpected_call)
    assert empty["status"] == "error" and empty["selected_image_id"] is None
    assert single["status"] == "skipped" and single["selected_image_id"] == photos[0].stem


def test_missing_first_image_has_no_valid_recommendation(photos):
    photos[0].unlink()
    result = review_candidates(photos[:2], complete=lambda payload: pytest.fail("review started"))
    assert result["status"] == "error"
    assert result["selected_image_id"] is None
