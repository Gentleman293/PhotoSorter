"""Дополнительный пакет нейросети: загрузка с GitHub Releases, проверка, подключение.

Пакет (torch, torchvision, transformers, библиотеки CUDA) весит около 3,5 ГБ,
поэтому выкладывается на GitHub частями меньше 2 ГБ. Программа скачивает части,
проверяет контрольные суммы, склеивает архив, распаковывает его в папку данных
и подключает при следующих запусках.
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
MARKER = ".installed"
_dll_handles = []  # ссылки на add_dll_directory, иначе Windows их сбросит


class Cancelled(Exception):
    """Пользователь отменил установку."""


def ml_dir():
    return settings.data_dir() / "ml"


def is_installed():
    base = ml_dir()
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
    shutil.rmtree(ml_dir(), ignore_errors=True)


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
    free = shutil.disk_usage(settings.data_dir()).free
    if free < NEEDED_FREE_BYTES:
        raise OSError("Нужно около 14 ГБ свободного места на диске с профилем, "
                      f"сейчас свободно {free / 1024**3:.1f} ГБ")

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
        target_dir = ml_dir()
        shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(target_dir)
        (target_dir / MARKER).write_text(manifest.get("version", VERSION),
                                         encoding="utf-8")
        log.info("Пакет нейросети установлен: %s", target_dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
