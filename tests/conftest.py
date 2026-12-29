import numpy as np
import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Служебные файлы программы - во временную папку."""
    monkeypatch.setenv("PHOTOSORTER_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def make_image(path, color, seed=0, size=(40, 30)):
    """Картинка с заданным преобладающим цветом и случайным шумом."""
    rng = np.random.default_rng(seed)
    data = np.clip(np.array(color) + rng.normal(0, 25, (*size[::-1], 3)), 0, 255)
    Image.fromarray(data.astype("uint8")).save(path)
    return path


COLORS = {"red": (220, 40, 40), "green": (40, 200, 40), "blue": (40, 40, 220)}


@pytest.fixture
def library(tmp_path):
    """Папка с тремя категориями по 12 фото и 6 новыми фото рядом."""
    root = tmp_path / "library"
    seed = 0
    for name, color in COLORS.items():
        (root / name).mkdir(parents=True)
        for i in range(12):
            seed += 1
            make_image(root / name / f"{i}.png", color, seed)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    truth = {}
    for name, color in list(COLORS.items()) * 2:
        seed += 1
        path = make_image(inbox / f"new_{seed}.png", color, seed)
        truth[path] = root / name
    return root, inbox, truth
