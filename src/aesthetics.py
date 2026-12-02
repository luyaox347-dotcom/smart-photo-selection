from __future__ import annotations

"""AVA-trained NIMA scores on Member A's normalized photo and crop records."""

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from hashlib import sha256
from math import fsum, isclose, isfinite
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from config.quality import DEFAULT_QUALITY_CONFIG
from config.settings import PROJECT_ROOT, SUPPORTED_EXTENSIONS
from src.preprocessing import preprocess_images


NIMA_MODEL_ID = "nima-inception-resnet-v2-ava"
NIMA_REVISION = "f480f1d8f73dfa374670097cb4098d4a13704165"
NIMA_WEIGHT_NAME = "NIMA_InceptionV2_ava-b0c77c00.pth"
NIMA_WEIGHT_SHA256 = "b0c77c00c789565be8e6af96c1641bbad716c1592bff1cdc749c6006b95bd34e"
NIMA_WEIGHT_BYTES = 218027161
NIMA_WEIGHT_URL = (
    "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/"
    f"{NIMA_REVISION}/{NIMA_WEIGHT_NAME}"
)


def nima_score(probabilities: Sequence[float]) -> float:
    """Map an AVA distribution on the integers 1 through 10 onto 0 through 10."""
    if len(probabilities) != 10 or any(not isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("NIMA must return ten finite, nonnegative rating probabilities")
    total = fsum(probabilities)
    if not isclose(total, 1.0, rel_tol=1e-5):
        raise ValueError("NIMA rating probabilities do not sum to one")
    mean = fsum(level * p for level, p in enumerate(probabilities, 1)) / total
    return min(10.0, max(0.0, 10.0 * (mean - 1.0) / 9.0))


def read_scoring_image(image_path: str | Path) -> Image.Image:
    """Decode normalized pixels as RGB without reapplying EXIF orientation."""
    path = Path(image_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError(f"Unexpected decoded format: {image.format}")
        if image.mode == "I" or image.mode.startswith("I;16"):
            pixels = np.asarray(image, dtype=np.float32)
            gray = np.rint(np.clip(pixels, 0, 65535) / 257).astype(np.uint8)
            return Image.fromarray(gray).convert("RGB")
        if "A" in image.getbands() or "transparency" in image.info:
            gray = DEFAULT_QUALITY_CONFIG.alpha_background
            background = Image.new("RGBA", image.size, (gray, gray, gray, 255))
            return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
        return image.convert("RGB")


def _verify_weights(path: Path) -> None:
    digest = sha256()
    with path.open("rb") as stream:
        if path.stat().st_size != NIMA_WEIGHT_BYTES:
            raise ValueError(f"Incorrect NIMA checkpoint size: {path}")
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != NIMA_WEIGHT_SHA256:
        raise ValueError(f"Incorrect NIMA checkpoint SHA-256: {path}")


class NimaModel:
    """CPU inference using the complete IQA-PyTorch AVA checkpoint."""

    model_id = NIMA_MODEL_ID

    def __init__(self, weights_path: Path) -> None:
        _verify_weights(weights_path)
        import timm
        import torch
        from torch import nn
        from torchvision.transforms import functional as vision

        class NimaNetwork(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = timm.create_model(
                    "inception_resnet_v2", pretrained=False, features_only=True
                )
                channels = self.base_model.feature_info.channels()[-1]
                self.global_pool = nn.AdaptiveAvgPool2d(1)
                self.classifier = nn.Sequential(
                    nn.Flatten(), nn.Dropout(p=0.0), nn.Linear(channels, 10), nn.Softmax(dim=-1)
                )

            def forward(self, batch):
                features = self.base_model(batch)[-1]
                return self.classifier(self.global_pool(features))

        self.weights_path = weights_path
        self.torch = torch
        self.vision = vision
        self.network = NimaNetwork()
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.network.load_state_dict(checkpoint["params"], strict=True)
        self.network.eval()
        config = self.network.base_model.pretrained_cfg
        self.input_size = config["input_size"][-1]
        self.mean = tuple(config["mean"])
        self.std = tuple(config["std"])

    def framed_input(self, image: Image.Image):
        """Return the RGB tensor after the same resize and center crop used at inference."""
        tensor = self.vision.to_tensor(image)
        resized = self.vision.resize(tensor, self.input_size, antialias=True)
        return self.vision.center_crop(resized, self.input_size)

    def predict(self, images: Sequence[Image.Image]) -> list[list[float]]:
        with self.torch.inference_mode():
            batch = self.torch.stack([
                self.vision.normalize(self.framed_input(image), self.mean, self.std)
                for image in images
            ])
            return self.network(batch).tolist()


@lru_cache(maxsize=1)
def _cached_nima(weights_path: Path) -> NimaModel:
    return NimaModel(weights_path)


def load_nima(*, cached: bool = True) -> NimaModel:
    """Load a verified local checkpoint. This entry point makes no network requests."""
    default = PROJECT_ROOT / "models" / "aesthetics" / NIMA_WEIGHT_NAME
    weights_path = Path(environ.get("SMARTPHOTO_NIMA_WEIGHTS", str(default))).resolve()
    return _cached_nima(weights_path) if cached else NimaModel(weights_path)


def _score_row(record: Mapping, crop: Mapping | None = None) -> dict:
    candidate = record if crop is None else crop
    return {
        "group_id": record.get("group_id"),
        "source_id": record.get("source_id"),
        "image_id": record.get("image_id"),
        "crop_id": candidate.get("crop_id"),
        "image_path": candidate.get("image_path"),
        "aesthetic_score": None,
        "model": NIMA_MODEL_ID,
        "status": "error",
        "error": None,
    }


def _fill_scores(rows: list[dict], model: NimaModel | None, batch_size: int) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    pending = [row for row in rows if row["error"] is None]
    if not pending:
        return
    try:
        if model is None:
            model = load_nima()
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        for row in pending:
            row["error"] = f"NIMA load failed: {exc}"
        return

    for start in range(0, len(pending), batch_size):
        ready = []
        images = []
        for row in pending[start:start + batch_size]:
            row["model"] = model.model_id
            try:
                images.append(read_scoring_image(row["image_path"]))
                ready.append(row)
            except (OSError, TypeError, ValueError, Image.DecompressionBombError) as exc:
                row["error"] = f"Image decode failed: {exc}"
        if not images:
            continue
        try:
            distributions = model.predict(images)
            if len(distributions) != len(ready):
                raise ValueError("Unexpected number of outputs from NIMA")
        except (OSError, ValueError, RuntimeError) as exc:
            for row in ready:
                row["error"] = f"NIMA inference failed: {exc}"
            continue
        for row, distribution in zip(ready, distributions):
            try:
                row.update(aesthetic_score=nima_score(distribution), status="success")
            except (TypeError, ValueError) as exc:
                row["error"] = str(exc)


def evaluate_aesthetics_batch(
    records: Iterable[Mapping], *, model: NimaModel | None = None, batch_size: int = 4,
) -> list[dict]:
    """Score whole-photo records in input order, with one output per input."""
    results = []
    for record in records:
        row = _score_row(record)
        if record.get("status") != "success":
            row["error"] = record.get("error") or "Upstream preprocessing failed"
        elif row["crop_id"] is not None:
            row["error"] = "Use evaluate_crop_aesthetics for crop records"
        elif not row["image_id"] or not row["image_path"]:
            row["error"] = "A successful preprocessing record requires image_id and image_path"
        results.append(row)
    _fill_scores(results, model, batch_size)
    return results


def evaluate_aesthetics(
    image_path: str | Path, *, model: NimaModel | None = None, output_dir: str | Path | None = None,
) -> dict:
    """Score an original photo by first running A's input validation and orientation correction."""
    if output_dir is None:
        workspace = PROJECT_ROOT / ".run" / "single_photo"
        workspace.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=workspace, prefix="smartphoto-nima-") as temporary:
            result = evaluate_aesthetics(image_path, model=model, output_dir=temporary)
        result["image_path"] = str(image_path)
        return result
    records = preprocess_images([image_path], output_dir=output_dir)
    return evaluate_aesthetics_batch(records, model=model, batch_size=1)[0]


def evaluate_crop_aesthetics(
    parent: Mapping, crops: Iterable[Mapping], *, model: NimaModel | None = None, batch_size: int = 4,
) -> list[dict]:
    """Score A's existing crop pixels while retaining the original photo's identity."""
    results = []
    for crop in crops:
        row = _score_row(parent, crop)
        if parent.get("status") != "success":
            row["error"] = parent.get("error") or "Upstream preprocessing failed"
        elif (
            not parent.get("image_id")
            or crop.get("image_id") != parent["image_id"]
            or not crop.get("crop_id")
            or not parent.get("image_path")
            or not crop.get("source_image_path")
            or Path(crop["source_image_path"]).resolve() != Path(parent["image_path"]).resolve()
        ):
            row["error"] = "Crop ID or source does not match its preprocessing record"
        elif not row["image_path"]:
            row["error"] = "Crop image path is missing"
        results.append(row)
    _fill_scores(results, model, batch_size)
    return results
