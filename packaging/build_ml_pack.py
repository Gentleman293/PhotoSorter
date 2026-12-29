"""Собирает пакет нейросети для релиза ml-v1.1.0.

Запуск (Windows x64, Python 3.12):  python packaging/build_ml_pack.py dist_ml
На выходе: ml-1.1.0.zip.001, .002, ... (части по 1,8 ГБ) и manifest.json.
Версии torch подобраны под RTX 50-й серии (CUDA 12.8); перед релизом проверьте,
что они есть на https://download.pytorch.org/whl/cu128.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

VERSION = "1.1.0"
PART_SIZE = int(1.8 * 1024**3)
PACKAGES = ["torch==2.7.1", "torchvision==0.22.1", "transformers>=4.40,<5"]
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(out_dir):
    out = Path(out_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    stage = out / "stage"
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(stage),
                    "--no-compile", "--index-url", CUDA_INDEX,
                    "--extra-index-url", "https://pypi.org/simple", *PACKAGES],
                   check=True)
    shutil.rmtree(stage / "bin", ignore_errors=True)
    for junk in stage.rglob("__pycache__"):
        shutil.rmtree(junk, ignore_errors=True)

    archive = out / "ml.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(stage).as_posix())
    shutil.rmtree(stage)

    parts = []
    with open(archive, "rb") as src:
        index = 1
        while True:
            chunk = src.read(PART_SIZE)
            if not chunk:
                break
            name = f"ml-{VERSION}.zip.{index:03d}"
            (out / name).write_bytes(chunk)
            parts.append({"name": name, "size": len(chunk),
                          "sha256": hashlib.sha256(chunk).hexdigest()})
            index += 1
    manifest = {"version": VERSION,
                "sha256": sha256_file(archive), "parts": parts}
    archive.unlink()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done:", ", ".join(p["name"] for p in parts))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dist_ml")
