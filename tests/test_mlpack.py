import hashlib
import io
import json
import sys
import threading
import urllib.error
import zipfile

import pytest

from photosorter import mlpack

BASE = "https://example.invalid/pack"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@pytest.fixture(autouse=True)
def small_disk_requirement(monkeypatch):
    monkeypatch.setattr(mlpack, "NEEDED_FREE_BYTES", 0)
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Вместо сети: urlopen отдаёт файлы из папки served по имени из адреса.

    Настоящий HTTP-сервер в тестах не используется: на раннерах Windows
    он аварийно завершал процесс.
    """
    served = tmp_path / "served"
    served.mkdir()

    def fake_urlopen(url, timeout=None):
        path = served / url.rsplit("/", 1)[-1]
        if not path.is_file():
            raise urllib.error.HTTPError(url, 404, "нет файла", None, None)
        return FakeResponse(path.read_bytes())

    monkeypatch.setattr(mlpack.urllib.request, "urlopen", fake_urlopen)
    return served, BASE


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_pack(served, tmp_path, broken=False):
    """Фальшивый пакет: torch/__init__.py в архиве, разбитый на две части."""
    archive = tmp_path / "pack.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("torch/__init__.py", "X = 1\n")
        z.writestr("transformers/__init__.py", "")
    data = archive.read_bytes()
    half = len(data) // 2
    entries = []
    for i, chunk in enumerate((data[:half], data[half:]), 1):
        name = f"ml-test.zip.{i:03d}"
        (served / name).write_bytes(chunk)
        entries.append({"name": name, "size": len(chunk), "sha256": sha(chunk)})
    if broken:
        bad = served / entries[1]["name"]
        bad.write_bytes(bad.read_bytes()[:-1] + b"x")
    return {"version": "test", "sha256": sha(data), "parts": entries}


def test_fetch_manifest(server, tmp_path):
    served, base = server
    manifest = make_pack(served, tmp_path)
    (served / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert mlpack.fetch_manifest(f"{base}/manifest.json") == manifest


def test_fetch_manifest_missing_file(server):
    served, base = server
    with pytest.raises(urllib.error.HTTPError):
        mlpack.fetch_manifest(f"{base}/absent.json")


def test_install_then_activate(server, tmp_path, home):
    served, base = server
    manifest = make_pack(served, tmp_path)
    assert not mlpack.is_installed()
    mlpack.install(manifest, base=base)
    assert mlpack.is_installed()
    assert mlpack.activate()
    assert (mlpack.ml_dir() / "torch" / "__init__.py").read_text() == "X = 1\n"
    assert str(mlpack.ml_dir()) in sys.path
    assert not (home / "ml_download").exists()     # временные файлы убраны


def test_corrupt_part_is_rejected(server, tmp_path, home):
    served, base = server
    manifest = make_pack(served, tmp_path, broken=True)
    with pytest.raises(ValueError, match="повреждён"):
        mlpack.install(manifest, base=base)
    assert not mlpack.is_installed()
    assert not (home / "ml_download").exists()


def test_cancel_stops_download(server, tmp_path, home):
    served, base = server
    manifest = make_pack(served, tmp_path)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(mlpack.Cancelled):
        mlpack.install(manifest, base=base, cancel=cancel)
    assert not mlpack.is_installed()


def test_low_disk_space_is_reported(server, tmp_path, home, monkeypatch):
    served, base = server
    monkeypatch.setattr(mlpack, "NEEDED_FREE_BYTES", 10**15)
    with pytest.raises(OSError, match="свободного места"):
        mlpack.install(make_pack(served, tmp_path), base=base)


def test_uninstall_removes_pack(server, tmp_path, home):
    served, base = server
    mlpack.install(make_pack(served, tmp_path), base=base)
    mlpack.uninstall()
    assert not mlpack.is_installed() and not mlpack.ml_dir().exists()
