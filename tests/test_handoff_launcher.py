import pytest

from scripts.member_c_handoff import _validate_testa


def test_accepts_quoted_relative_path_with_spaces_and_chinese(tmp_path, monkeypatch):
    dataset = tmp_path / "testA 照片"
    group = dataset / "A01"
    group.mkdir(parents=True)
    (group / "GT.jpg").touch()
    (group / "01.png").touch()
    monkeypatch.chdir(tmp_path)

    assert _validate_testa('"testA 照片"') == dataset.resolve()


def test_selecting_one_group_instead_of_dataset_has_clear_error(tmp_path):
    (tmp_path / "GT.jpg").touch()
    (tmp_path / "01.png").touch()

    with pytest.raises(ValueError, match="总文件夹"):
        _validate_testa(str(tmp_path))
