"""Настройки программы и пути к служебным файлам."""
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "PhotoSorter"
log = logging.getLogger(__name__)


def data_dir():
    """Папка для настроек, кэша, модели и журнала (создаётся при вызове).

    Можно переопределить переменной окружения PHOTOSORTER_HOME.
    """
    override = os.environ.get("PHOTOSORTER_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        base = Path(local) / APP_NAME
    else:
        share = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
        base = Path(share) / "photosorter"
    base.mkdir(parents=True, exist_ok=True)
    return base


def settings_file():
    return data_dir() / "settings.json"


def cache_file():
    return data_dir() / "features.npz"


def model_file():
    return data_dir() / "finetuned_model.pt"


def log_file():
    return data_dir() / "photosorter.log"


@dataclass
class Settings:
    """Параметры, которые запоминаются между запусками."""

    root_dir: str = ""        # папка с категориями
    inbox_dir: str = ""       # папка с неотсортированными фото ("" - в корне)
    by_name: bool = True      # сначала сортировать по названию файла
    use_neural: bool = True   # использовать нейросеть, если она установлена
    auto_delay_ms: int = 300  # пауза между фото в режиме авто
    ml_parent: str = ""       # папка для нейросети ("" - папка данных программы)

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else settings_file()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        known = {f.name: f.type for f in fields(cls)}
        clean = {}
        for key, value in raw.items():
            if key in known and type(value) is known[key]:
                clean[key] = value
        settings = cls(**clean)
        settings.auto_delay_ms = max(1, min(settings.auto_delay_ms, 5000))
        return settings

    def save(self, path=None):
        path = Path(path) if path else settings_file()
        try:
            path.write_text(json.dumps(asdict(self), ensure_ascii=False,
                                       indent=2), encoding="utf-8")
        except OSError as error:
            log.warning("Не удалось сохранить настройки: %s", error)


def setup_logging():
    """Журнал работы пишется в файл photosorter.log (до 1 МБ, 2 копии)."""
    from logging.handlers import RotatingFileHandler

    handler = RotatingFileHandler(log_file(), maxBytes=1_000_000,
                                  backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
