import codecs

import pytest

from config.quality import DEFAULT_QUALITY_CONFIG
from scripts.audit_member_b_annotations import audit_labels
from scripts.cross_validate_member_b_quality import fit_fold, validate_folds


def test_annotation_audit_decodes_bom_and_separates_ties_and_rejects(tmp_path):
    data = (
        "group_id\tranked_image_ids\ttie_image_ids\treject_image_ids\tprimary_reason\n"
        "group_0001\t01>02>03\t01|02\t04\t并列\n"
    )
    (tmp_path / "annotations.tsv").write_bytes(codecs.BOM_UTF16_LE + data.encode("utf-16-le"))
    groups = {"group_0001": dict.fromkeys(("01", "02", "03", "04"))}
    labels, reasons, report = audit_labels(tmp_path, groups)
    assert report["encoding"] == "utf-16"
    assert report["extension"] == ".tsv"
    assert report["strict_pairs"] == 2
    assert report["tied_pairs"] == 1
    assert report["ranked_vs_rejected_pairs"] == 3
    assert report["issues"] == []
    assert reasons["group_0001"] == "并列"
    assert labels["group_0001"] == ([("01", "02"), ("03",)], ["04"])


def test_annotation_audit_rejects_unknown_and_missing_photo_ids(tmp_path):
    (tmp_path / "annotations.csv").write_text(
        "group_id,ranked_image_ids,tie_image_ids,reject_image_ids,primary_reason\n"
        "group_0001,01>99,,,example\n",
        encoding="utf-8",
    )
    labels, _, report = audit_labels(tmp_path, {"group_0001": dict.fromkeys(("01", "02"))})
    assert not labels
    assert "ID mismatch" in report["issues"][0]["issue"]


def test_fold_guard_rejects_scene_splits_and_weight_fit_rejects_validation_rows():
    ids = set("abcdef")
    folds = {"scene_components": [["a", "b"], *[[key] for key in "cdef"]],
             "folds": [{"fold": fold, "train": sorted(ids - set(val)), "validation": val}
                       for fold, val in enumerate(["ab", "c", "d", "e", "f"], 1)]}
    validate_folds(folds, ids)
    folds["folds"][0] = {"fold": 1, "train": sorted(ids - {"a"}), "validation": ["a"]}
    with pytest.raises(ValueError, match="Scene straddles"):
        validate_folds(folds, ids)
    with pytest.raises(ValueError, match="Only training groups"):
        fit_fold([{"group_id": "validation"}], {"train": ([("01",), ("02",)], [])},
                 DEFAULT_QUALITY_CONFIG, calibrate=True)
