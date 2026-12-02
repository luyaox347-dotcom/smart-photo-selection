import shutil
from pathlib import Path

import cv2

from src import cropping


PHOTO = Path(__file__).resolve().parents[1] / "data/sample/real_cases/05_face_astronaut.png"


def test_yunet_loads_from_unicode_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "交接 文件"
    model_dir.mkdir()
    weight = model_dir / cropping.YUNET_MODEL_PATH.name
    shutil.copyfile(cropping.YUNET_MODEL_PATH, weight)
    monkeypatch.setattr(cropping, "YUNET_MODEL_PATH", weight)

    results = cropping.generate_crops(PHOTO, output_dir=tmp_path / "crops")

    assert results[0]["generation_stats"]["face_detector"] == "yunet_2023mar"
    assert any(row["source"] == "face" for row in results)


def test_haar_fallback_loads_from_unicode_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "中文 Haar 文件"
    model_dir.mkdir()
    name = "haarcascade_frontalface_default.xml"
    shutil.copyfile(Path(cv2.data.haarcascades) / name, model_dir / name)
    monkeypatch.setattr(cv2.data, "haarcascades", str(model_dir))
    monkeypatch.setattr(cropping, "YUNET_MODEL_PATH", model_dir / "missing.onnx")

    results = cropping.generate_crops(PHOTO, output_dir=tmp_path / "crops")

    assert results[0]["generation_stats"]["face_detector"] == "haar_or_lbp_fallback"
    assert any(row["source"] == "face" for row in results)
