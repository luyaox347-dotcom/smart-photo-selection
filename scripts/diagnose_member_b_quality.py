"""Measure gradient sensitivity to controlled blur, noise, exposure and scale."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_member_b_quality import SEED
from scripts.run_member_b_optimization import baseline_rows
from src.quality import evaluate_quality


def features(gray, edge=512):
    height, width = gray.shape
    ratio = min(1.0, edge / max(height, width))
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    if size != (width, height):
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return {
        "laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "tenengrad": float(np.mean(dx * dx + dy * dy)),
    }


def controlled():
    # Identical stripes on the left and right stand for subject and background.
    coord = np.indices((512, 512))
    clean = (60 + 100 * ((coord[0] // 8 + coord[1] // 8) % 2)).astype(np.uint8)
    defocus = cv2.GaussianBlur(clean, (0, 0), 2.5)
    motion = cv2.blur(clean, (13, 1))
    subject_blur, background_blur = clean.copy(), clean.copy()
    subject_blur[:, :256] = defocus[:, :256]
    background_blur[:, 256:] = defocus[:, 256:]
    rng = np.random.default_rng(SEED)
    noisy_blur = np.clip(defocus + rng.normal(0, 24, clean.shape), 0, 255).astype(np.uint8)
    yield from (
        ("clean", clean), ("defocus", defocus), ("motion", motion),
        ("noisy_defocus", noisy_blur),
        ("dark", (clean * 0.45).astype(np.uint8)),
        ("clipped", np.minimum(clean.astype(np.int16) + 150, 255).astype(np.uint8)),
        ("128px_area", cv2.resize(clean, (128, 128), interpolation=cv2.INTER_AREA)),
        ("1024px_linear", cv2.resize(clean, (1024, 1024), interpolation=cv2.INTER_LINEAR)),
        ("subject_blur", subject_blur), ("background_blur", background_blur),
    )


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "controlled_features.csv", [
        dict(variant=name, **features(gray),
             subject_laplacian=features(gray[:, :gray.shape[1] // 2])["laplacian"])
        for name, gray in controlled()
    ])
    dev = baseline_rows(args.baseline / "dev" / "scores.csv")
    metrics = []
    mpo = []
    for row in dev:
        if row["status"] == "success":
            gray = cv2.imdecode(np.fromfile(row["image_path"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            metrics.append(dict(group_id=row["group_id"], source_id=row["source_id"],
                                **features(gray), width=gray.shape[1], height=gray.shape[0]))
        elif "MPO" in row["error"]:
            original = args.dataset / "train" / row["group_id"] / Path(row["original_path"]).name
            if not original.is_file():
                original = Path(row["original_path"])
            result = evaluate_quality(original)
            mpo.append(dict(group_id=row["group_id"], source_id=row["source_id"],
                            pipeline_status=row["status"], standalone_status=result["status"],
                            width=result["width"], height=result["height"], error=result["error"]))
    write_csv(args.output / "dev_features.csv", metrics)
    if mpo:
        write_csv(args.output / "mpo_compatibility.csv", mpo)


if __name__ == "__main__":
    main()
