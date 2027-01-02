import time

import pytest

tk = pytest.importorskip("tkinter")

from conftest import make_image  # noqa: E402

from photosorter import core, gui, mlpack, recognition, settings  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("нет дисплея (в Linux запускайте через xvfb-run)")
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def dialogs(monkeypatch):
    """Подменяет окна сообщений: запоминает вызовы, на вопросы отвечает ДА."""
    log = {"info": [], "warn": [], "error": [], "ask": []}
    monkeypatch.setattr(gui.messagebox, "showinfo",
                        lambda t, m: log["info"].append((t, m)))
    monkeypatch.setattr(gui.messagebox, "showwarning",
                        lambda t, m: log["warn"].append((t, m)))
    monkeypatch.setattr(gui.messagebox, "showerror",
                        lambda t, m: log["error"].append((t, m)))
    monkeypatch.setattr(gui.messagebox, "askyesno",
                        lambda t, m: log["ask"].append((t, m)) or True)
    return log


def pump(root, condition, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        root.update()
        if condition():
            return True
        time.sleep(0.005)
    return False


def build(root, tmp_path, count=5, **cfg_args):
    cats = tmp_path / "cats"
    for name in ("a", "b"):
        (cats / name).mkdir(parents=True)
    for i in range(count):
        make_image(cats / f"p{i}.png", (200, 50, 50), i)
    cfg = settings.Settings(root_dir=str(cats), by_name=False,
                            use_neural=False, auto_delay_ms=1, **cfg_args)
    folders = core.list_categories(cats)
    app = gui.SorterApp(root, folders, core.get_photos(cats), cfg)
    app.busy = False
    app.show()
    return app, cats


def test_choose_skip_and_undo(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path)
    app.choose(app.folders[0])           # p0 -> a
    app.choose(None)                     # p1 пропущен
    app.choose(app.folders[1])           # p2 -> b
    assert [p.name for p in (cats / "a").iterdir()] == ["p0.png"]
    assert [p.name for p in (cats / "b").iterdir()] == ["p2.png"]
    assert len(app.queue) == 2
    app.undo()
    assert not (cats / "b" / "p2.png").exists()
    assert (cats / "p2.png").exists() and app.queue[0].name == "p2.png"


def test_keyboard_digits_and_space(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path)

    class Event:
        def __init__(self, keysym, char=""):
            self.keysym, self.char, self.keycode = keysym, char, 0

    app.on_key(Event("1", "1"))
    app.on_key(Event("space"))
    app.on_key(Event("9", "9"))          # такой категории нет - ничего
    assert (cats / "a" / "p0.png").exists() and len(app.queue) == 3
    app.on_key(Event("BackSpace"))
    assert len(app.queue) == 4


def test_repeat_auto_mode_moves_everything(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path, count=6)
    app.toggle_auto()
    app.choose(app.folders[0])
    assert pump(root, lambda: not app.queue)
    assert len(list((cats / "a").iterdir())) == 6
    assert app.auto is False             # в конце режим выключается


def test_auto_can_be_stopped(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path, count=6)
    app.toggle_auto()
    app.choose(app.folders[1])
    app.toggle_auto()                    # выключили до срабатывания таймера
    moved = len(list((cats / "b").iterdir()))
    root.update()
    time.sleep(0.05)
    root.update()
    assert len(list((cats / "b").iterdir())) == moved
    assert app.auto is False


def test_smart_mode_follows_guesses_and_skips_unknown(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path, count=4)
    a, b = app.folders
    photos = list(app.queue)
    app.guesses = {photos[0]: a, photos[1]: b, photos[3]: a}
    app.toggle_smart()
    assert pump(root, lambda: not app.queue)
    assert (cats / "a" / "p0.png").exists() and (cats / "b" / "p1.png").exists()
    assert (cats / "a" / "p3.png").exists()
    assert (cats / "p2.png").exists()    # без подсказки - остался на месте


def test_smart_mode_without_guesses_shows_message(root, tmp_path, dialogs):
    app, _ = build(root, tmp_path)
    app.toggle_smart()
    assert app.smart is False and dialogs["info"]


def test_busy_blocks_actions(root, tmp_path, dialogs):
    app, cats = build(root, tmp_path)
    app.busy = True
    app.choose(app.folders[0])
    app.undo()
    assert len(app.queue) == 5 and not list((cats / "a").iterdir())


def test_move_error_is_reported_and_stops_auto(root, tmp_path, dialogs,
                                               monkeypatch):
    app, _ = build(root, tmp_path)
    monkeypatch.setattr(gui.shutil, "move",
                        lambda *a: (_ for _ in ()).throw(PermissionError("x")))
    app.toggle_auto()
    app.choose(app.folders[0])
    assert dialogs["error"] and app.auto is False and len(app.queue) == 5


def test_name_matching_then_manual(root, tmp_path, dialogs):
    cats = tmp_path / "cats"
    (cats / "nature").mkdir(parents=True)
    (cats / "city").mkdir()
    make_image(cats / "nature_01.png", (0, 200, 0))
    make_image(cats / "IMG_5.png", (0, 200, 0))
    cfg = settings.Settings(root_dir=str(cats), by_name=True, use_neural=False)
    app = gui.launch(root, cfg)
    assert (cats / "nature" / "nature_01.png").exists()
    assert [p.name for p in app.queue] == ["IMG_5.png"] and not app.busy
    assert dialogs["ask"]


def test_launch_with_recognition_thread(root, tmp_path, dialogs, monkeypatch):
    """Распознавание идёт в потоке; сообщения показывает окно."""
    cats = tmp_path / "cats"
    for name in ("a", "b"):
        (cats / name).mkdir(parents=True)
    for i in range(3):
        make_image(cats / f"p{i}.png", (10, 10, 10), i)
    monkeypatch.setattr(gui, "neural_available", lambda: True)

    def fake(folders, queue, prompts, reporter, **kw):
        reporter.progress("шаг")
        reporter.info("Проверка", "всё хорошо")
        return recognition.Result(
            guesses={p: folders[0] for p in queue},
            sure=[(queue[0], folders[1])])

    monkeypatch.setattr(gui.recognition, "recognize", fake)
    cfg = settings.Settings(root_dir=str(cats), by_name=False,
                            use_neural=True, auto_delay_ms=1)
    app = gui.launch(root, cfg)
    assert app.busy
    assert pump(root, lambda: not app.busy)
    assert dialogs["info"] == [("Проверка", "всё хорошо")]
    assert (cats / "b" / "p0.png").exists()          # уверенное перенесено
    assert app.guesses[core.get_photos(cats)[0]] == app.folders[0]
    assert len(app.queue) == 2


def test_recognition_error_leaves_manual_mode(root, tmp_path, dialogs,
                                              monkeypatch):
    cats = tmp_path / "cats"
    for name in ("a", "b"):
        (cats / name).mkdir(parents=True)
    make_image(cats / "p.png", (1, 2, 3))
    monkeypatch.setattr(gui, "neural_available", lambda: True)

    def broken(*a, **k):
        raise RuntimeError("сбой")

    monkeypatch.setattr(gui.recognition, "recognize", broken)
    app = gui.launch(root, settings.Settings(root_dir=str(cats), by_name=False,
                                             use_neural=True))
    assert pump(root, lambda: not app.busy)
    assert dialogs["warn"] and "сбой" in dialogs["warn"][0][1]


def test_launch_without_photos_closes_with_message(root, tmp_path, dialogs):
    cats = tmp_path / "cats"
    (cats / "a").mkdir(parents=True)
    cfg = settings.Settings(root_dir=str(cats))
    assert gui.launch(root, cfg) is None
    assert dialogs["info"]


def test_start_frame_validation_and_save(root, tmp_path, dialogs):
    cats = tmp_path / "cats"
    (cats / "a").mkdir(parents=True)
    started = []
    frame = gui.StartFrame(root, settings.Settings(), started.append)
    frame.start()                                    # пусто
    assert dialogs["error"] and not started
    frame.root_var.set(str(cats))
    frame.delay_var.set("abc")
    frame.start()
    assert len(dialogs["error"]) == 2
    frame.delay_var.set("50")
    frame.neural_var.set(False)
    frame.start()
    assert started and started[0].root_dir == str(cats)
    assert settings.Settings.load().auto_delay_ms == 50


def test_start_frame_rejects_folder_without_categories(root, tmp_path, dialogs):
    empty = tmp_path / "empty"
    empty.mkdir()
    frame = gui.StartFrame(root, settings.Settings(root_dir=str(empty)),
                           lambda c: None)
    assert frame.collect() is None
    assert "подпапок" in dialogs["error"][0][1]


def test_ml_window_deletes_installed_pack(root, dialogs):
    target = mlpack.ml_dir()
    (target / "torch").mkdir(parents=True)
    (target / mlpack.MARKER).write_text("test", encoding="utf-8")
    changed = []
    window = gui.MLInstallWindow(root, on_change=lambda: changed.append(1))
    root.update()
    window.delete_ml()
    assert not target.exists() and not mlpack.is_installed()
    assert changed and "не установлена" in window.status._text
    window.destroy()


def test_ml_window_reenables_install_after_error(root, dialogs, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("сеть недоступна")

    monkeypatch.setattr(gui.mlpack, "fetch_manifest", broken)
    window = gui.MLInstallWindow(root)
    root.update()
    window.begin()
    assert pump(root, lambda: window.start_button.state() == ("!disabled",),
                timeout=3)
    assert window.stop_button.state() == ("disabled",)
    assert any("сеть недоступна" in text for _title, text in dialogs["warn"]) \
        or "Ошибка" in window.text.get("1.0", "end")
    window.destroy()
