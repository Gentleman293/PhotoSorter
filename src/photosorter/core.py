"""Работа с файлами и папками: категории, поиск фото, перенос."""
import json
import logging
from pathlib import Path

from PIL import Image

log = logging.getLogger(__name__)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".jfif"}
# Папки, которые не считаются категориями (регистр не важен).
IGNORED_FOLDERS = {"_thumbs", "system volume information"}
HINTS_FILE = "photosorter.json"


def normalize(text):
    """Только буквы и цифры в нижнем регистре."""
    return "".join(c for c in text.lower() if c.isalnum())


def get_photos(folder):
    """Фото прямо в папке (вложенные папки не просматриваются)."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS
                  and not p.name.startswith("._"))


def list_categories(root):
    """Подпапки корневой папки, считающиеся категориями."""
    return sorted(
        p for p in Path(root).iterdir()
        if p.is_dir() and p.name.lower() not in IGNORED_FOLDERS
        and not p.name.startswith(("$", ".")))


def load_hints(root):
    """Необязательные подсказки из файла photosorter.json в корневой папке.

    Формат: {"Категория": {"aliases": ["слово"], "prompts": ["description"]}}
    Неверный файл игнорируется (ошибка пишется в журнал).
    """
    path = Path(root) / HINTS_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        log.warning("Не удалось прочитать %s: %s", path, error)
        return {}
    if not isinstance(data, dict):
        return {}
    hints = {}
    for name, value in data.items():
        if not isinstance(value, dict):
            continue
        entry = {}
        for key in ("aliases", "prompts"):
            items = value.get(key, [])
            if isinstance(items, list):
                entry[key] = [str(i) for i in items if str(i).strip()]
        hints[normalize(name)] = entry
    return hints


def aliases_for(folders, hints):
    """{папка: [слова]} для поиска по названию файла."""
    return {f: hints.get(normalize(f.name), {}).get("aliases", [])
            for f in folders}


def prompts_for(folders, hints):
    """{папка: [описания]} для нейросети. По умолчанию - название папки."""
    result = {}
    for folder in folders:
        own = hints.get(normalize(folder.name), {}).get("prompts")
        if own:
            result[folder] = own
        else:
            result[folder] = [f"a photo of {folder.name.replace('_', ' ')}"]
    return result


def detect(photo, folders, aliases=None):
    """Папка по названию файла, только если совпадение ровно одно."""
    aliases = aliases or {}
    name = normalize(photo.stem)
    found = []
    for folder in folders:
        words = [normalize(folder.name)]
        words += [normalize(w) for w in aliases.get(folder, [])]
        if any(w and w in name for w in words):
            found.append(folder)
    return found[0] if len(found) == 1 else None


def free_path(folder, name):
    """Путь, который не затрёт существующий файл."""
    target = Path(folder) / name
    number = 1
    while target.exists():
        target = Path(folder) / f"{Path(name).stem}_{number}{Path(name).suffix}"
        number += 1
    return target


def pad_square(img):
    """Вся картинка целиком на квадратном сером фоне, без обрезки."""
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas
