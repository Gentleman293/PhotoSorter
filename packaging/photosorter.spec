# -*- mode: python ; coding: utf-8 -*-
"""Сборка PyInstaller.

Лёгкая версия (по умолчанию): ручная сортировка и сортировка по названию файла.
Полная версия с нейросетью:  PHOTOSORTER_FULL=1 (очень большая, 3 ГБ и более).
"""
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

here = Path(SPECPATH)
full = os.environ.get("PHOTOSORTER_FULL") == "1"

import importlib.util
import sys

from PyInstaller.utils.hooks import collect_submodules

datas, binaries, hiddenimports = [], [], []

# safetensors и tokenizers из пакета нейросети собраны как abi3-расширения и
# импортируют python3.dll (стабильный ABI). PyInstaller копирует только
# python312.dll, поэтому python3.dll нужно добавить в сборку вручную.
if os.name == "nt":
    python3_dll = Path(sys.base_prefix) / "python3.dll"
    if not python3_dll.is_file():
        raise SystemExit(f"Не найден {python3_dll}: нужен python3.dll для "
                         "расширений safetensors/tokenizers")
    binaries.append((str(python3_dll), "."))

# torch и transformers лежат отдельно (папка ml) и во время работы импортируют
# модули, которых PyInstaller не видит: стандартную библиотеку (timeit,
# unittest.mock ...), а также numpy и Pillow из самой программы.
# Поэтому включаем их целиком, вместе со вложенными модулями.
SKIP_STDLIB = {"this", "antigravity", "__hello__", "__phello__", "lib2to3",
               "idlelib", "turtledemo", "test"}


def not_a_test(name):
    return not any(part in ("test", "tests", "idle_test") for part in name.split("."))


for module in sorted(sys.stdlib_module_names) + ["numpy", "PIL"]:
    if module in SKIP_STDLIB:
        continue
    hiddenimports.append(module)
    spec = importlib.util.find_spec(module)
    if spec is not None and spec.submodule_search_locations:
        hiddenimports += collect_submodules(module, filter=not_a_test)

excludes = ["pytest", "IPython", "matplotlib", "scipy", "pandas"]
if full:
    for package in ("torch", "torchvision", "transformers", "tokenizers",
                    "safetensors", "huggingface_hub"):
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
else:
    excludes += ["torch", "torchvision", "transformers", "tokenizers",
                 "safetensors", "huggingface_hub"]

icon = here / "icon.ico"
a = Analysis(
    [str(here / "entry.py")],
    pathex=[str(here.parent / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PhotoSorter",
    console=False,
    icon=str(icon) if icon.exists() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="PhotoSorter",
)
