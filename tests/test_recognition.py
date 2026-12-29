import numpy as np
import pytest

from photosorter import core, recognition


class Recorder(recognition.Reporter):
    def __init__(self):
        self.infos, self.warns, self.steps = [], [], []

    def progress(self, text):
        self.steps.append(text)

    def info(self, title, text):
        self.infos.append((title, text))

    def warn(self, title, text):
        self.warns.append((title, text))


def stub_embedder(images):
    """Вместо нейросети: средний цвет + шум, зависящий от самой картинки."""
    out = []
    for img in images:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        mean = arr.mean(axis=(0, 1)) / 255
        noise = np.random.default_rng(int(arr.sum()) % 2**32).normal(0, 0.15, 13)
        vec = np.concatenate([mean * 3, noise])
        out.append(vec / np.linalg.norm(vec))
    return np.array(out, dtype=np.float32)


@pytest.fixture
def stub(monkeypatch):
    calls = []

    def load():
        def embed(images):
            calls.append(len(images))
            return stub_embedder(images)
        return embed

    monkeypatch.setattr(recognition, "load_embedder", load)
    monkeypatch.setattr(recognition, "load_text_vectors", lambda p: {})
    return calls


def test_recognize_sorts_new_photos_correctly(library, stub, home):
    root, inbox, truth = library
    folders = core.list_categories(root)
    queue = core.get_photos(inbox)
    reporter = Recorder()
    result = recognition.recognize(folders, queue, {}, reporter,
                                   use_finetuned=False)
    assert set(result.guesses) == set(queue)
    assert all(result.guesses[p] == truth[p] for p in queue)
    assert reporter.infos and "Точность на проверке" in reporter.infos[0][1]
    assert all(truth[p] == f for p, f in result.sure)


def test_cache_prevents_second_run_of_model(library, stub, home):
    root, inbox, _ = library
    folders = core.list_categories(root)
    queue = core.get_photos(inbox)
    recognition.recognize(folders, queue, {}, Recorder(), use_finetuned=False)
    first = sum(stub)
    stub.clear()
    recognition.recognize(folders, queue, {}, Recorder(), use_finetuned=False)
    assert first > 0 and sum(stub) == 0


def test_too_few_examples_gives_message_not_crash(tmp_path, stub, home):
    from conftest import make_image

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    make_image(tmp_path / "a" / "1.png", (255, 0, 0))
    queue = [make_image(tmp_path / "new.png", (255, 0, 0))]
    reporter = Recorder()
    result = recognition.recognize([tmp_path / "a", tmp_path / "b"], queue, {},
                                   reporter, use_finetuned=False)
    assert result.guesses == {} and result.sure == []
    assert reporter.infos and "Мало примеров" in reporter.infos[0][0]


def test_model_failure_is_reported(library, monkeypatch, home):
    root, inbox, _ = library

    def broken():
        raise RuntimeError("нет сети")

    monkeypatch.setattr(recognition, "load_embedder", broken)
    reporter = Recorder()
    result = recognition.recognize(core.list_categories(root),
                                   core.get_photos(inbox), {}, reporter,
                                   use_finetuned=False)
    assert result.guesses == {}
    assert reporter.warns and "нет сети" in reporter.warns[0][1]


def test_text_vectors_are_used_when_available(library, monkeypatch, home):
    root, inbox, truth = library
    monkeypatch.setattr(recognition, "load_embedder", lambda: stub_embedder)
    folders = core.list_categories(root)
    # описания совпадают с цветами: красный, зелёный, синий
    axis = {"red": 0, "green": 1, "blue": 2}
    vectors = {}
    for f in folders:
        v = np.zeros(16)
        v[axis[f.name]] = 1
        vectors[f] = v.tolist()
    monkeypatch.setattr(recognition, "load_text_vectors", lambda p: vectors)
    result = recognition.recognize(folders, core.get_photos(inbox),
                                   {f: ["x"] for f in folders}, Recorder(),
                                   use_finetuned=False)
    assert all(result.guesses[p] == truth[p] for p in truth)


def test_make_folds_keeps_duplicates_together():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(6, 16))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    # 6 разных картинок, каждая в 3 почти одинаковых копиях
    X = np.repeat(base, 3, axis=0) + rng.normal(0, 1e-3, (18, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.zeros(18, dtype=int)
    fold, dup = recognition.make_folds(X, y, 1)
    assert dup == 12
    for start in range(0, 18, 3):
        assert len(set(fold[start:start + 3])) == 1


def test_calibrate_reports_sane_numbers():
    rng = np.random.default_rng(1)
    centers = np.eye(3, 16) * 3
    X = np.vstack([c + rng.normal(0, 0.4, (40, 16)) for c in centers])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.repeat(np.arange(3), 40)
    stats = recognition.calibrate(X, y, 3)
    assert stats["accuracy"] > 0.9
    assert 0 <= stats["share"] <= 1 and stats["errors"] <= recognition.TARGET_ERROR
    assert stats["threshold"] >= recognition.MIN_CONFIDENCE
