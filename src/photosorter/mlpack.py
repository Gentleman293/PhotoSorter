"""Дополнительный пакет нейросети: загрузка, проверка, подключение, удаление.

Пакет (torch, torchvision, transformers, библиотеки CUDA) весит около 3,5 ГБ,
поэтому выкладывается на GitHub частями меньше 2 ГБ. Программа скачивает части,
проверяет контрольные суммы, склеивает архив, распаковывает его и подключает
при следующих запусках.

Пользователь может выбрать папку для нейросети: тогда пакет ставится в
<выбранная папка>/PhotoSorter-ML. Если папка не выбрана, используется
папка данных программы (data_dir()/ml).
"""
import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

from . import settings

log = logging.getLogger(__name__)

VERSION = "1.1.0"
RELEASE_BASE = "https://github.com/Gentleman293/photosorter/releases/download/ml-v1.1.0"
MANIFEST_URL = f"{RELEASE_BASE}/manifest.json"
# Нужно для загрузки, склейки и распаковки (архив хранится вместе с частями)
NEEDED_FREE_BYTES = 14 * 1024**3
# Сколько места нужно на диске, куда распаковывается сама нейросеть
TARGET_FREE_BYTES = 8 * 1024**3
SUBDIR = "PhotoSorter-ML"
MARKER = ".installed"
_dll_handles = []  # ссылки на add_dll_directory, иначе Windows их сбросит


class Cancelled(Exception):
    """Пользователь отменил установку."""


def default_ml_dir():
    """Стандартное место нейросети (совместимо с прежними версиями)."""
    return settings.data_dir() / "ml"


def ml_parent():
    """Выбранная пользователем папка для нейросети или None."""
    parent = (settings.Settings.load().ml_parent or "").strip()
    return Path(parent) if parent else None


def ml_dir():
    parent = ml_parent()
    if parent is None:
        return default_ml_dir()
    return parent / SUBDIR


def set_ml_parent(parent):
    """Запоминает папку, внутри которой будет создана PhotoSorter-ML.

    None или пустая строка возвращают стандартное расположение. Если выбрана
    сама папка PhotoSorter-ML, используется её родитель.
    """
    cfg = settings.Settings.load()
    if parent is None or not str(parent).strip():
        cfg.ml_parent = ""
        cfg.save()
        return ml_dir()
    path = Path(parent)
    if path.name.casefold() == SUBDIR.casefold():
        path = path.parent
    try:
        same = path.resolve() == settings.data_dir().resolve()
    except OSError:
        same = False
    cfg.ml_parent = "" if same else str(path)
    cfg.save()
    return ml_dir()


def is_installed(path=None):
    base = Path(path) if path is not None else ml_dir()
    return (base / MARKER).is_file() and (base / "torch").is_dir()


def activate():
    """Подключает пакет к поиску модулей. Вызывать до первого импорта torch."""
    if not is_installed():
        return False
    base = ml_dir()
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    if sys.platform == "win32":
        # base - на случай DLL в корне пакета; _MEIPASS - папка сборки
        # (там лежит python3.dll, нужный safetensors и tokenizers).
        folders = [base, base / "torch" / "lib",
                   *sorted((base / "nvidia").glob("*/bin"))]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            folders.append(Path(meipass))
        for folder in folders:
            if folder.is_dir():
                _dll_handles.append(os.add_dll_directory(str(folder)))
    return True


def uninstall():
    """Удаляет установленный пакет нейросети. Возвращает True, если удалил.

    Удаляется только папка с маркером .installed, который ставит программа:
    чужие каталоги (если путь в настройках поменяли вручную) не трогаем.
    """
    target = ml_dir()
    if not target.exists():
        return False
    if not (target / MARKER).is_file():
        raise OSError(f"Папка {target} не является установленной нейросетью "
                      "PhotoSorter — удаление отменено.")
    try:
        resolved = target.resolve()
        home = Path.home().resolve()
        data = settings.data_dir().resolve()
        root_dir = Path(resolved.anchor)
    except OSError:
        resolved, home, data, root_dir = target, None, None, None
    if resolved in (home, data, root_dir) or resolved.parent == resolved:
        raise OSError(f"Нельзя удалить папку {target}: выберите другое место "
                      "для нейросети.")
    shutil.rmtree(target)
    log.info("Пакет нейросети удалён: %s", target)
    return True


def _existing_ancestor(path):
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe


def fetch_manifest(url=MANIFEST_URL):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, dest, expected_sha, progress, cancel, done, total):
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as f:
        while True:
            if cancel.is_set():
                raise Cancelled()
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(f"Загрузка: {done / total:.0%}")
    if _sha256_file(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"файл {dest.name} повреждён при загрузке, повторите")
    tmp.replace(dest)
    return done


def install(manifest, progress=print, cancel=None, base=RELEASE_BASE):
    """Скачивает и распаковывает пакет. Бросает исключение при ошибке."""
    cancel = cancel or threading.Event()
    target_dir = ml_dir()
    if target_dir.exists():
        if not target_dir.is_dir():
            raise OSError(f"Путь {target_dir} занят файлом. "
                          "Выберите другую папку для нейросети.")
        if any(target_dir.iterdir()) and not (target_dir / MARKER).is_file():
            raise OSError(f"Папка {target_dir} уже не пуста. "
                          "Выберите другую папку для нейросети.")
    free = shutil.disk_usage(settings.data_dir()).free
    if free < NEEDED_FREE_BYTES:
        raise OSError("Нужно около 14 ГБ свободного места на диске с профилем, "
                      f"сейчас свободно {free / 1024**3:.1f} ГБ")
    probe = _existing_ancestor(target_dir)
    try:
        free_target = shutil.disk_usage(probe).free
    except OSError:
        free_target = None
    if free_target is not None and free_target < TARGET_FREE_BYTES:
        raise OSError("Нужно около 8 ГБ свободного места на диске с папкой "
                      f"нейросети, сейчас свободно {free_target / 1024**3:.1f} ГБ")

    stage = settings.data_dir() / "ml_download"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        total = sum(part["size"] for part in manifest["parts"])
        done, part_files = 0, []
        for part in manifest["parts"]:
            target = stage / part["name"]
            done = _download(f"{base}/{part['name']}", target, part["sha256"],
                             progress, cancel, done, total)
            part_files.append(target)

        progress("Сборка архива...")
        archive = stage / "ml.zip"
        with open(archive, "wb") as joined:
            for part in part_files:
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, joined, 1 << 20)
        if _sha256_file(archive) != manifest["sha256"]:
            raise ValueError("архив повреждён, повторите установку")

        progress("Распаковка (это займёт несколько минут)...")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True)
        # Маркер пишем до распаковки: если она прервётся, папку можно будет
        # безопасно заменить при следующей попытке.
        (target_dir / MARKER).write_text(manifest.get("version", VERSION),
                                         encoding="utf-8")
        with zipfile.ZipFile(archive) as z:
            z.extractall(target_dir)
        log.info("Пакет нейросети установлен: %s", target_dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
