import json

from photosorter import settings


def test_defaults_when_no_file(home):
    cfg = settings.Settings.load()
    assert cfg.root_dir == "" and cfg.by_name is True


def test_roundtrip(home):
    cfg = settings.Settings(root_dir="D:/photos", auto_delay_ms=50,
                            use_neural=False)
    cfg.save()
    again = settings.Settings.load()
    assert again == cfg
    assert settings.settings_file().parent == home


def test_ml_parent_roundtrip(home):
    cfg = settings.Settings(ml_parent="E:/models")
    cfg.save()
    assert settings.Settings.load().ml_parent == "E:/models"


def test_bad_values_are_ignored(home):
    settings.settings_file().write_text(json.dumps({
        "root_dir": 5, "by_name": "yes", "auto_delay_ms": 99999,
        "unknown": 1}), encoding="utf-8")
    cfg = settings.Settings.load()
    assert cfg.root_dir == "" and cfg.by_name is True
    assert cfg.auto_delay_ms == 5000  # значение в допустимых пределах


def test_broken_file(home):
    settings.settings_file().write_text("{not json", encoding="utf-8")
    assert settings.Settings.load() == settings.Settings()
