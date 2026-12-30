import time

import pytest

tk = pytest.importorskip("tkinter")

from PIL import Image  # noqa: E402

from photosorter import glass  # noqa: E402

pytestmark = pytest.mark.gui

BACKDROP = Image.new("RGBA", (260, 46), (240, 244, 255, 255))


@pytest.fixture
def root():
    window = None
    error = None
    for _ in range(5):
        try:
            window = tk.Tk()
            break
        except tk.TclError as exc:  # Tk иногда не успевает за предыдущим окном
            error = exc
            time.sleep(0.15)
    if window is None:
        pytest.skip(f"нет дисплея (в Linux запускайте через xvfb-run): {error}")
    window.withdraw()
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass


def wait_for(root, condition, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        root.update()
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def test_button_text_states_and_command(root):
    calls = []
    button = glass.GlassButton(root, "Кнопка", lambda: calls.append(1))
    button.set_backdrop(BACKDROP)
    button.invoke()
    assert calls == [1]
    button.state(["disabled"])
    button.invoke()
    assert calls == [1]
    assert button.state() == ("disabled",)
    button.config(text="Другая", state="normal")
    button.invoke()
    assert calls == [1, 1]
    assert button.state() == ("!disabled",)
    assert button._text == "Другая"
    button.destroy()


def test_toggle_click_animates_and_follows_variable(root):
    var = tk.BooleanVar(value=False)
    toggle = glass.GlassToggle(root, var)
    toggle.set_backdrop(Image.new("RGBA", (50, 28), (240, 244, 255, 255)))
    assert toggle.get() is False
    toggle._click()
    assert var.get() is True
    assert wait_for(root, lambda: abs(toggle._pos - 1.0) < 1e-6)
    var.set(False)
    assert wait_for(root, lambda: abs(toggle._pos) < 1e-6)
    toggle.set_enabled(False)
    toggle._click()
    assert var.get() is False
    toggle.set_enabled(True)
    toggle.set(True)
    assert wait_for(root, lambda: var.get() is True and
                    abs(toggle._pos - 1.0) < 1e-6)
    toggle.destroy()


def test_entry_roundtrip_and_focus(root):
    var = tk.StringVar(value="")
    entry = glass.GlassEntry(root, var)
    entry.set_backdrop(Image.new("RGBA", (260, 46), (240, 244, 255, 255)))
    entry.insert(0, "abc")
    assert entry.get() == "abc" and var.get() == "abc"
    var.set("xyz")
    assert entry.get() == "xyz"
    entry.delete(0, "end")
    assert entry.get() == ""
    entry.entry.event_generate("<FocusIn>")
    root.update()
    entry.entry.event_generate("<FocusOut>")
    root.update()
    entry.destroy()


def test_label_updates_text(root):
    label = glass.GlassLabel(root, "старое")
    label.set_backdrop(Image.new("RGBA", (200, 30), (240, 244, 255, 255)))
    label.config(text="новое")
    assert label._text == "новое"
    label.destroy()


def test_rounded_photo_has_transparent_corners():
    img = Image.new("RGB", (100, 60), (200, 50, 50))
    out = glass.rounded_photo(img, radius=12, shadow_pad=10)
    assert out.mode == "RGBA" and out.size == (120, 80)
    assert out.getpixel((0, 0))[3] < 10
    assert out.getpixel((60, 40))[3] == 255
