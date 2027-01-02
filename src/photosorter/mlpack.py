"""Дополнительный пакет нейросети: загрузка, проверка, подключение, удаление.

Пакет (torch, torchvision, transformers, библиотеки CUDA) весит около 3,5 ГБ,
поэтому выкладывается на GitHub частями меньше 2 ГБ. Программа скачивает части,
проверяет контрольные суммы, склеивает архив, распаковывает его и подключает
при следующих запусках.

Временные файлы загрузки хранятся рядом с папкой нейросети — на том же диске,
который выбрал пользователь, чтобы не занимать диск профиля. Если папка не
выбрана, используется папка данных программы (data_dir()/ml).
"""
import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import settings

log = logging.getLogger(__name__)

VERSION = "1.1.0"
RELEASE_BASE = "https://github.com/Gentleman293/photosorter/releases/download/ml-v1.1.0"
MANIFEST_URL = f"{RELEASE_BASE}/manifest.json"
# Запас свободного места на диске с папкой нейросети для распаковки
# (распакованный пакет занимает около 5,6 ГБ).
EXTRACT_FREE_BYTES = 6 * 1024**3
CHUNK = 1 << 20
DOWNLOAD_ATTEMPTS = 5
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


def stage_dir(target=None):
    """Временная папка загрузки — рядом с папкой нейросети (на том же диске)."""
    folder = Path(target) if target is not None else ml_dir()
    return folder.parent / (folder.name + "_download")


def has_partial_download(target=None):
    stage = stage_dir(target)
    try:
        return stage.is_dir() and any(stage.iterdir())
    except OSError:
        return False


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
    stage = stage_dir(target)
    shutil.rmtree(target)
    shutil.rmtree(stage, ignore_errors=True)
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
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _part_ok(path, part):
    try:
        return (path.is_file()
                and path.stat().st_size == int(part["size"])
                and _sha256_file(path) == part["sha256"])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _wait(cancel, seconds):
    end = time.monotonic() + seconds
    while True:
        if cancel.is_set():
            raise Cancelled()
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.2, left))


def _download(url, dest, expected_sha, progress, cancel, done, total,
              expected_size=None, attempts=DOWNLOAD_ATTEMPTS):
    """Скачивает файл с докачкой и повторами. Возвращает общий прогресс."""
    tmp = dest.with_name(dest.name + ".part")
    base = done
    last_error = None

    def report(done_now):
        progress(f"Загрузка: {min(1.0, done_now / total):.0%}")

    for attempt in range(attempts):
        if cancel.is_set():
            raise Cancelled()
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            if expected_size is not None and have > expected_size:
                tmp.unlink(missing_ok=True)
                have = 0
            if expected_size is not None and have == expected_size and have > 0:
                if _sha256_file(tmp) == expected_sha:
                    tmp.replace(dest)
                    return base + have
                tmp.unlink(missing_ok=True)
                have = 0
            headers = {"User-Agent": "PhotoSorter"}
            if have > 0:
                headers["Range"] = f"bytes={have}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", None)
                if status is None:
                    status = (response.getcode() if hasattr(response, "getcode")
                              else 200)
                if have > 0 and status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    have = 0
                with open(tmp, mode) as f:
                    while True:
                        if cancel.is_set():
                            raise Cancelled()
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if expected_size is not None and have > expected_size:
                            raise ValueError(
                                f"файл {dest.name} больше ожидаемого размера")
                        report(base + have)
            if expected_size is not None and have < expected_size:
                raise IOError(f"загрузка прервана: получено {have} из "
                              f"{expected_size} байт")
            if _sha256_file(tmp) != expected_sha:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"файл {dest.name} повреждён при загрузке")
            tmp.replace(dest)
            report(base + have)
            return base + have
        except Cancelled:
            raise
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code == 416:
                tmp.unlink(missing_ok=True)
            elif error.code in (404, 410):
                raise ValueError(
                    f"файл {dest.name} не найден на GitHub (код {error.code}). "
                    "Проверьте подключение к интернету или повторите позже."
                ) from error
            elif error.code not in (403, 408, 425, 429, 500, 502, 503, 504):
                raise OSError(f"Не удалось скачать {dest.name}: {error}") from error
        except ValueError:
            raise  # повреждённый файл или неверный размер — повтор не поможет
        except Exception as error:  # обрыв соединения, таймаут и т.п.
            last_error = error
        if attempt + 1 < attempts:
            delay = min(8.0, 1.5 * (2 ** attempt))
            progress(f"Сбой загрузки, повтор через {delay:.0f} с "
                     f"({attempt + 1} из {attempts - 1})...")
            _wait(cancel, delay)
    raise OSError(f"Не удалось скачать {dest.name} после {attempts} попыток: "
                  f"{last_error}")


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
    parts = list(manifest.get("parts") or [])
    if not parts:
        raise ValueError("В описании пакета нет частей для загрузки")
    total = sum(int(part["size"]) for part in parts)
    stage = stage_dir(target_dir)
    archive = stage / "ml.zip"
    archive_sha = manifest.get("sha256", "")
    archive_ok = archive.is_file() and _sha256_file(archive) == archive_sha

    done = 0
    if not archive_ok:
        for part in parts:
            if _part_ok(stage / part["name"], part):
                done += int(part["size"])
    remaining = max(0, total - done)
    required = (EXTRACT_FREE_BYTES if archive_ok
                else remaining + EXTRACT_FREE_BYTES)
    probe = _existing_ancestor(stage)
    if not probe.exists():
        raise OSError(f"Диск {probe} недоступен. Подключите его или выберите "
                      "другую папку для нейросети.")
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        free = None
    if free is not None and free < required:
        root = Path(probe.anchor) if probe.anchor else probe
        raise OSError(
            f"Недостаточно свободного места на диске {root}: нужно около "
            f"{required / 1024**3:.1f} ГБ, сейчас свободно "
            f"{free / 1024**3:.1f} ГБ. Выберите папку на диске со свободным "
            "местом. Временные файлы загрузки хранятся на том же диске, что и "
            "папка нейросети.")

    success = False
    try:
        if archive_ok:
            for part in parts:
                (stage / part["name"]).unlink(missing_ok=True)
                (stage / (part["name"] + ".part")).unlink(missing_ok=True)
        else:
            stage.mkdir(parents=True, exist_ok=True)
            archive.unlink(missing_ok=True)
            if done:
                progress(f"Загрузка: {done / total:.0%}")
            for part in parts:
                if cancel.is_set():
                    raise Cancelled()
                dest = stage / part["name"]
                if _part_ok(dest, part):
                    continue
                dest.unlink(missing_ok=True)
                done = _download(f"{base}/{part['name']}", dest, part["sha256"],
                                 progress, cancel, done, total,
                                 expected_size=int(part["size"]))
            progress("Сборка архива...")
            with open(archive, "wb") as joined:
                for part in parts:
                    if cancel.is_set():
                        raise Cancelled()
                    src_path = stage / part["name"]
                    with open(src_path, "rb") as src:
                        shutil.copyfileobj(src, joined, CHUNK)
                    # Части больше не нужны: удаляем, чтобы не занимать диск дважды.
                    try:
                        src_path.unlink()
                    except OSError:
                        pass
            if _sha256_file(archive) != archive_sha:
                archive.unlink(missing_ok=True)
                raise ValueError("архив повреждён, повторите установку")

        progress("Распаковка (это займёт несколько минут)...")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True)
        try:
            with zipfile.ZipFile(archive) as z:
                z.extractall(target_dir)
            (target_dir / MARKER).write_text(manifest.get("version", VERSION),
                                             encoding="utf-8")
        except BaseException:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        success = True
        log.info("Пакет нейросети установлен: %s", target_dir)
    except Cancelled:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        if success:
            shutil.rmtree(stage, ignore_errors=True)
