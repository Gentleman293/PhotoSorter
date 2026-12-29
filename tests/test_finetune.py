import threading
import types

import numpy as np
import pytest

try:
    import torch
    from torch import nn
except Exception:  # torch не установлен или повреждён
    pytest.skip("нужен рабочий torch", allow_module_level=True)

from conftest import COLORS, make_image  # noqa: E402

from photosorter import core, finetune, recognition  # noqa: E402


class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.f = nn.Linear(hidden, hidden)

    def forward(self, x):
        return x + torch.tanh(self.f(x))


class FakeBackbone(nn.Module):
    """Маленькая замена DINOv2 с тем же интерфейсом (для быстрых тестов)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden)
        self.patch = nn.Conv2d(3, hidden, 56, 56)
        self.encoder = types.SimpleNamespace(
            layer=nn.ModuleList(Block(hidden) for _ in range(6)))
        self.layernorm = nn.LayerNorm(hidden)

    def forward(self, pixel_values):
        tokens = self.patch(pixel_values).flatten(2).transpose(1, 2)
        x = torch.cat([tokens.mean(1, keepdim=True), tokens], 1)
        for block in self.encoder.layer:
            x = block(x)
        return types.SimpleNamespace(last_hidden_state=self.layernorm(x))


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(finetune, "make_backbone",
                        lambda name, pretrained: FakeBackbone())
    monkeypatch.setattr(finetune, "EPOCHS", 25)
    monkeypatch.setattr(finetune, "HEAD_LR", 1e-2)
    monkeypatch.setattr(finetune, "BACKBONE_LR", 3e-3)
    monkeypatch.setattr(finetune, "LABEL_SMOOTHING", 0.0)
    monkeypatch.setattr(finetune, "BATCH_SIZE", 16)
    monkeypatch.setattr(finetune, "THREADS", 2)


def test_training_saves_working_model(library, fast, tmp_path):
    root, inbox, truth = library
    messages = []
    path = finetune.train_model(root, tmp_path / "m.pt", log=messages.append)
    assert path and path.exists()
    assert any("Итог" in m for m in messages)

    model, data = finetune.load_saved(path, "cpu")
    assert sorted(data["classes"]) == ["blue", "green", "red"]
    assert 0 <= data["accuracy"] <= 1 and data["val_size"] > 0
    photos = core.get_photos(inbox)
    from PIL import Image

    images = [Image.open(p).convert("RGB") for p in photos]
    probs = finetune.predict(model, data, images, "cpu")
    assert probs.shape == (len(photos), 3)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-4)
    names = data["classes"]
    guessed = [names[i] for i in probs.argmax(1)]
    assert guessed == [truth[p].name for p in photos]


def test_recognize_uses_saved_model(library, fast, tmp_path):
    root, inbox, truth = library
    path = finetune.train_model(root, tmp_path / "m.pt", log=lambda m: None)

    class Rep(recognition.Reporter):
        infos = []

        def info(self, title, text):
            self.infos.append(title)

    folders = core.list_categories(root)
    result = recognition.recognize(folders, core.get_photos(inbox), {}, Rep(),
                                   model_path=path)
    assert result.guesses and all(
        result.guesses[p] == truth[p] for p in result.guesses)
    assert Rep.infos == ["Проверка распознавания"]


def test_changed_folder_list_falls_back(library, fast, tmp_path, monkeypatch):
    root, inbox, _ = library
    path = finetune.train_model(root, tmp_path / "m.pt", log=lambda m: None)
    (root / "extra").mkdir()
    monkeypatch.setattr(recognition, "load_embedder",
                        lambda: (_ for _ in ()).throw(RuntimeError("stop")))
    infos, warns = [], []

    class Rep(recognition.Reporter):
        def info(self, title, text):
            infos.append(title)

        def warn(self, title, text):
            warns.append(title)

    recognition.recognize(core.list_categories(root), core.get_photos(inbox),
                          {}, Rep(), model_path=path,
                          cache_path=tmp_path / "c.npz")
    assert "Дообученная модель" in infos      # сообщили, что папки изменились
    assert "Распознавание недоступно" in warns  # и перешли на обычный путь


def test_stop_event_cancels_training(library, fast, tmp_path):
    root, _, _ = library
    stop = threading.Event()
    stop.set()
    assert finetune.train_model(root, tmp_path / "m.pt", log=lambda m: None,
                                stop=stop) is None
    assert not (tmp_path / "m.pt").exists()


def test_needs_two_categories(tmp_path, fast):
    (tmp_path / "only").mkdir()
    for i in range(12):
        make_image(tmp_path / "only" / f"{i}.png", COLORS["red"], i)
    messages = []
    assert finetune.train_model(tmp_path, tmp_path / "m.pt",
                                log=messages.append) is None
    assert any("хотя бы две папки" in m for m in messages)


def test_pick_threshold_respects_target_error():
    conf = np.concatenate([np.full(30, 0.95), np.full(30, 0.7)])
    correct = np.concatenate([np.ones(30, bool), np.zeros(30, bool)])
    threshold, share, errors = finetune.pick_threshold(conf, correct)
    assert threshold == pytest.approx(0.95) and share == pytest.approx(0.5)
    assert errors == 0


def test_validation_split_keeps_copies_together():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(10, 16))
    feats = np.repeat(base, 2, axis=0) + rng.normal(0, 1e-3, (20, 16))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    y = np.zeros(20, dtype=int)
    val = finetune.split_validation(feats, y, 1)
    for i in range(0, 20, 2):
        assert val[i] == val[i + 1]
    assert 0 < val.sum() < 20
