"""Config loading, overriding, hashing and TOML roundtrip."""

import pytest

from tgpre.config import Config, load_config, save_config


def test_defaults(cfg=None):
    c = Config()
    assert c.roi.mode == "full" and c.roi.drop_bottom_rows == 160  # standardized banner crop
    assert c.roi.top_rows == 1280  # legacy v1 stats crop, used only in top_rows mode
    assert c.intensity.representation == "max_rgb"
    assert c.thresholds.null_max_intensity == 15


def test_load_partial_toml(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[thresholds]\nnull_max_intensity = 42\n\n[processing]\nworkers = 8\n')
    c = load_config(p)
    assert c.thresholds.null_max_intensity == 42
    assert c.processing.workers == 8
    assert c.roi.top_rows == 1280  # untouched default


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[thresholds]\nnonexistent_key = 1\n")
    with pytest.raises(KeyError):
        load_config(p)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


def test_classification_hash_changes_with_thresholds():
    c1 = Config()
    c2 = Config()
    assert c1.classification_hash() == c2.classification_hash()
    c2.thresholds.null_max_intensity = 99
    assert c1.classification_hash() != c2.classification_hash()
    # processing settings do NOT affect classification
    c3 = Config()
    c3.processing.workers = 16
    assert c1.classification_hash() == c3.classification_hash()


def test_save_load_roundtrip(tmp_path):
    c = Config()
    c.thresholds.null_max_intensity = 33
    c.roi.mode = "full"
    c.processing.extensions = [".jpg", ".png"]
    p = tmp_path / "out.toml"
    save_config(c, p)
    c2 = load_config(p)
    assert c2.thresholds.null_max_intensity == 33
    assert c2.roi.mode == "full"
    assert c2.processing.extensions == [".jpg", ".png"]
    assert c2.classification_hash() == c.classification_hash()
