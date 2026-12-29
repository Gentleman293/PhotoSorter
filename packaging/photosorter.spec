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

import sys

datas, binaries, hiddenimports = [], [], []

# torch и transformers импортируют стандартные модули (например, timeit),
# которые PyInstaller не видит статически. Включаем всю стандартную библиотеку,
# кроме модулей, которые ломают сборку или не нужны программе.
SKIP_STDLIB = {"this", "antigravity", "__hello__", "__phello__", "lib2to3"}
hiddenimports += sorted(
    m for m in sys.stdlib_module_names
    if m not in SKIP_STDLIB and not m.startswith(("idlelib", "turtledemo", "test"))
)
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
