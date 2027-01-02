"""«Жидкое стекло» для интерфейса: скруглённые кнопки, переключатели и панели.

Стандартные элементы Tk на Windows прямоугольные, поэтому кнопки,
переключатели, поля и панели рисуются здесь через Pillow (со сглаженными
краями) и показываются на tk.Canvas. Панели размывают фон под собой, а
элементы управления берут фон под собой как подложку, поэтому их скруглённые
углы не выделяются прямоугольниками.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

log = logging.getLogger(__name__)

TEXT = (32, 42, 68)
MUTED = (98, 111, 139)
HINT = (124, 136, 162)
ACCENT = (97, 108, 255)
ACCENT_DARK = (126, 92, 245)
WARN = (164, 96, 44)
WHITE = (255, 255, 255)
BASE = "#EAF1FF"
TEXT_HEX = "#202A44"
MUTED_HEX = "#626F8B"
ACCENT_HEX = "#616CFF"

_FONT_FILES = {
    "regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"),
    "semibold": ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf",
                 "DejaVuSans-Bold.ttf", "Helvetica.ttc"),
    "bold": ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf",
             "DejaVuSans-Bold.ttf", "Helvetica.ttc"),
}
_FONT_DIRS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts"),
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts"),
)
_font_index = None
_font_cache = {}
_tk_family = None
_aurora_cache = {}


def _fonts():
    """Индекс доступных шрифтов (строится один раз)."""
    global _font_index
    if _font_index is None:
        _font_index = {}
        for folder in _FONT_DIRS:
            try:
                paths = (folder.rglob("*.tt[fc]") if folder.name == "fonts"
                         else folder.glob("*"))
                for path in paths:
                    if path.is_file():
                        _font_index.setdefault(path.name.lower(), path)
            except OSError:
                pass
    return _font_index


def load_font(size, weight="regular"):
    """Шрифт Pillow в пикселях (с кэшем)."""
    px = max(1, int(round(size)))
    key = (px, weight)
    if key in _font_cache:
        return _font_cache[key]
    index = _fonts()
    font = None
    for name in _FONT_FILES.get(weight, _FONT_FILES["regular"]):
        path = index.get(name)
        if path is None:
            continue
        try:
            font = ImageFont.truetype(str(path), px)
            break
        except OSError:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=px)
        except TypeError:  # старый Pillow
            font = ImageFont.load_default()
    _font_cache[key] = font
    return font


def tk_family(widget):
    """Семейство шрифта для обычных полей ввода Tk."""
    global _tk_family
    if _tk_family is None:
        try:
            families = set(tkfont.families(widget))
        except tk.TclError:
            families = set()
        for name in ("Segoe UI Variable Text", "Segoe UI", "Inter",
                     "DejaVu Sans", "Arial", "Helvetica"):
            if name in families:
                _tk_family = name
                break
        else:
            _tk_family = tkfont.nametofont("TkDefaultFont").actual("family")
    return _tk_family


def tk_font(widget, px, weight="normal"):
    return tkfont.Font(root=widget, family=tk_family(widget),
                       size=-max(1, int(round(px))), weight=weight)


def dpi_scale(widget):
    try:
        return max(1.0, widget.winfo_fpixels("1i") / 96.0)
    except tk.TclError:
        return 1.0


def _rounded(w, h, r, ss=4):
    """Сглаженная маска скруглённого прямоугольника."""
    w, h = max(1, int(round(w))), max(1, int(round(h)))
    r = min(max(0.0, r), w / 2, h / 2)
    if r < 0.5:
        return Image.new("L", (w, h), 255)
    big = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(big).rounded_rectangle(
        (0, 0, w * ss - 1, h * ss - 1), radius=r * ss, fill=255)
    return big.resize((w, h), Image.LANCZOS)


def _circle(d, ss=4):
    d = max(1, int(round(d)))
    big = Image.new("L", (d * ss, d * ss), 0)
    ImageDraw.Draw(big).ellipse((0, 0, d * ss - 1, d * ss - 1), fill=255)
    return big.resize((d, d), Image.LANCZOS)


def _outline(w, h, r, thickness=1.0, ss=4):
    """Сглаженная маска рамки толщиной thickness."""
    w, h = max(1, int(round(w))), max(1, int(round(h)))
    r = min(r, w / 2, h / 2)
    big = Image.new("L", (w * ss, h * ss), 0)
    draw = ImageDraw.Draw(big)
    draw.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1),
                           radius=r * ss, fill=255)
    t = max(1.0, thickness) * ss
    draw.rounded_rectangle((t, t, w * ss - 1 - t, h * ss - 1 - t),
                           radius=max(0.0, r - thickness) * ss, fill=0)
    return big.resize((w, h), Image.LANCZOS)


def _paste_color(img, xy, color, mask, size=None):
    w, h = size if size else mask.size
    layer = Image.new("RGB", (int(w), int(h)), color)
    img.paste(layer, (int(xy[0]), int(xy[1])), mask)


def _vertical_gradient(w, h, top, bottom):
    w, h = max(1, int(w)), max(1, int(h))
    grad = Image.linear_gradient("L").resize((w, h), Image.BILINEAR)
    return Image.composite(Image.new("RGB", (w, h), bottom),
                           Image.new("RGB", (w, h), top), grad)


def _sheen(w, h, strength, part=0.55):
    """Белый блик сверху панели: альфа-градиент."""
    g = Image.new("L", (1, max(1, int(h))), 0)
    px = g.load()
    for y in range(g.height):
        t = max(0.0, 1.0 - y / max(1.0, g.height * part))
        px[0, y] = int(strength * t)
    return g.resize((max(1, int(w)), max(1, int(h))))


def fit_text(font, text, max_width):
    """Обрезает длинный текст с многоточием."""
    text = str(text)
    if font.getlength(text) <= max_width:
        return text
    ellipsis = "…"
    while text and font.getlength(text + ellipsis) > max_width:
        text = text[:-1]
    return text.rstrip() + ellipsis


def wrap_text(text, font, max_width):
    """Переносит текст по словам под заданную ширину (Pillow-шрифт)."""
    lines = []
    for paragraph in str(text).split("\n"):
        words = paragraph.split(" ")
        line = ""
        for word in words:
            probe = f"{line} {word}" if line else word
            if line and font.getlength(probe) > max_width:
                lines.append(line)
                line = word
            else:
                line = probe
        lines.append(line)
    return lines


def aurora_background(w, h):
    """Мягкий переливающийся фон (градиент + размытые цветные пятна)."""
    key = (int(w), int(h))
    if key in _aurora_cache:
        return _aurora_cache[key].copy()
    sw, sh = max(96, int(w) // 3), max(72, int(h) // 3)
    top_color, bottom_color = (240, 245, 255), (228, 233, 255)
    grad = Image.linear_gradient("L").resize((sw, sh), Image.BICUBIC)
    img = Image.composite(Image.new("RGB", (sw, sh), bottom_color),
                          Image.new("RGB", (sw, sh), top_color), grad)
    overlay = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    blobs = (
        ((0.06, 0.06, 0.52, 0.52), (120, 137, 255), 155),
        ((0.94, 0.10, 0.46, 0.48), (104, 210, 255), 140),
        ((0.98, 0.80, 0.42, 0.52), (255, 150, 208), 120),
        ((0.02, 0.96, 0.52, 0.46), (118, 231, 202), 135),
        ((0.55, 0.50, 0.44, 0.40), (174, 148, 255), 100),
    )
    for (cx, cy, rx, ry), color, alpha in blobs:
        blob = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        ImageDraw.Draw(blob).ellipse(
            (int((cx - rx) * sw), int((cy - ry) * sh),
             int((cx + rx) * sw), int((cy + ry) * sh)), fill=color + (alpha,))
        overlay = Image.alpha_composite(overlay, blob)
    overlay = overlay.filter(ImageFilter.GaussianBlur(max(sw, sh) * 0.085))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    out = img.convert("RGB").resize((int(w), int(h)), Image.BICUBIC).convert("RGBA")
    if len(_aurora_cache) > 4:
        _aurora_cache.clear()
    _aurora_cache[key] = out
    return out.copy()


def draw_glass_panel(base, box, radius, *, tint=(255, 255, 255), frost=165,
                     blur=26, shadow=True, shadow_alpha=70, border_alpha=205,
                     sheen=64):
    """Рисует полупрозрачную «замороженную» панель на фоне base (RGBA)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(base.width, x1), min(base.height, y1)
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return
    r = min(radius, w / 2, h / 2)
    if shadow:
        pad = int(max(8, blur * 0.8))
        sh = Image.new("L", (w + pad * 2, h + pad * 2), 0)
        sh.paste(_rounded(w, h, r, ss=2), (pad, pad + max(2, int(r * 0.28))))
        sh = sh.filter(ImageFilter.GaussianBlur(max(2.0, pad * 0.45)))
        sh = sh.point(lambda v: int(v * shadow_alpha / 255))
        sx, sy = x0 - pad, y0 - pad
        bx0, by0 = max(0, sx), max(0, sy)
        bx1 = min(base.width, sx + sh.width)
        by1 = min(base.height, sy + sh.height)
        if bx1 > bx0 and by1 > by0:
            _paste_color(base, (bx0, by0), (32, 45, 100),
                         sh.crop((bx0 - sx, by0 - sy, bx1 - sx, by1 - sy)))
    region = base.crop((x0, y0, x1, y1)).convert("RGB")
    blurred = region.filter(ImageFilter.GaussianBlur(max(1.0, blur)))
    face = Image.blend(blurred, Image.new("RGB", (w, h), tint),
                       max(0.0, min(1.0, frost / 255.0))).convert("RGBA")
    if sheen:
        white = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        white.putalpha(_sheen(w, h, sheen))
        face = Image.alpha_composite(face, white)
    base.paste(face, (x0, y0), _rounded(w, h, r, ss=4))
    if border_alpha:
        line = _outline(w, h, r, 1.2, ss=4).point(
            lambda v: int(v * border_alpha / 255))
        _paste_color(base, (x0, y0), (255, 255, 255), line)


def draw_pill(base, box, radius, *, fill=(255, 255, 255), alpha=110,
              border_alpha=180):
    """Небольшая стеклянная «капсула» (например, метка версии)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(base.width, x1), min(base.height, y1)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return
    r = min(radius, w / 2, h / 2)
    region = base.crop((x0, y0, x1, y1)).convert("RGB")
    face = Image.blend(region, Image.new("RGB", (w, h), fill),
                       alpha / 255.0).convert("RGBA")
    base.paste(face, (x0, y0), _rounded(w, h, r, ss=4))
    if border_alpha:
        line = _outline(w, h, r, 1.1, ss=4).point(
            lambda v: int(v * border_alpha / 255))
        _paste_color(base, (x0, y0), (255, 255, 255), line)


def draw_orb(base, cx, cy, radius):
    """Маленький глянцевый шарик-логотип."""
    d = max(8, int(round(radius * 2)))
    grad = _vertical_gradient(d, d, (126, 152, 255), (162, 108, 250)).convert("RGBA")
    hl = Image.new("L", (d, d), 0)
    ImageDraw.Draw(hl).ellipse((d * 0.18, d * 0.10, d * 0.62, d * 0.50),
                               fill=170)
    hl = hl.filter(ImageFilter.GaussianBlur(max(1.0, d * 0.07)))
    white = Image.new("RGBA", (d, d), (255, 255, 255, 255))
    white.putalpha(hl)
    grad = Image.alpha_composite(grad, white)
    mask = _circle(d)
    pad = int(max(3, radius * 0.4))
    sh = Image.new("L", (d + pad * 2, d + pad * 2), 0)
    sh.paste(mask, (pad, pad + pad // 2))
    sh = sh.filter(ImageFilter.GaussianBlur(max(1.5, pad * 0.8))).point(
        lambda v: int(v * 90 / 255))
    x = int(round(cx)) - d // 2
    y = int(round(cy)) - d // 2
    _paste_color(base, (x - pad, y - pad), (80, 80, 200), sh)
    base.paste(grad, (x, y), mask)


def rounded_photo(image, radius=16, shadow_pad=14, shadow_alpha=100):
    """Скругляет фото и добавляет мягкую тень. Возвращает RGBA с полями под тень."""
    image = image.convert("RGBA")
    w, h = image.size
    pad = int(round(shadow_pad))
    out = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    sh = Image.new("L", out.size, 0)
    sh.paste(_rounded(w, h, radius, ss=2), (pad, pad + max(2, int(pad * 0.35))))
    sh = sh.filter(ImageFilter.GaussianBlur(max(2.0, pad * 0.5))).point(
        lambda v: int(v * shadow_alpha / 255))
    shadow = Image.new("RGBA", out.size, (18, 28, 70, 255))
    shadow.putalpha(sh)
    out = Image.alpha_composite(out, shadow)
    rounded = image.copy()
    rounded.putalpha(_rounded(w, h, radius, ss=4))
    out.alpha_composite(rounded, (pad, pad))
    line = _outline(w, h, radius, 1.2).point(lambda v: int(v * 120 / 255))
    white = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    white.putalpha(line)
    out.alpha_composite(white, (pad, pad))
    return out


def _top_hwnd(window):
    """HWND верхнего уровня окна Tk (Windows)."""
    if sys.platform != "win32":
        return None
    try:
        frame = window.wm_frame()
        if frame:
            value = int(frame, 16)
            if value:
                return value
    except (tk.TclError, ValueError, TypeError):
        pass
    try:
        parent = ctypes.windll.user32.GetParent(
            ctypes.c_void_p(window.winfo_id()))
        return int(parent) if parent else int(window.winfo_id())
    except Exception:
        return None


def make_frameless(window):
    """Убирает системную рамку и заголовок; окно остаётся в панели задач."""
    window.overrideredirect(True)
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = _top_hwnd(window)
        if not hwnd:
            return
        user32 = ctypes.windll.user32
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.SetWindowLongW.restype = ctypes.c_long
        user32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                          ctypes.c_long]
        user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int,
                                        ctypes.c_uint]
        gwl_exstyle, gwl_style = -20, -16
        ws_ex_appwindow, ws_ex_toolwindow = 0x00040000, 0x00000080
        ws_minimizebox, ws_sysmenu = 0x00020000, 0x00080000
        ex = user32.GetWindowLongW(hwnd, gwl_exstyle)
        ex = (ex & ~ws_ex_toolwindow) | ws_ex_appwindow
        user32.SetWindowLongW(hwnd, gwl_exstyle, ex)
        style = user32.GetWindowLongW(hwnd, gwl_style)
        style |= ws_minimizebox | ws_sysmenu
        user32.SetWindowLongW(hwnd, gwl_style, style)
        user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0020)
    except Exception:
        log.exception("Не удалось оформить окно без системной рамки")


def apply_rounded_region(window, radius):
    """Обрезает окно по скруглённому прямоугольнику (Windows)."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = _top_hwnd(window)
        if not hwnd:
            return
        w, h = window.winfo_width(), window.winfo_height()
        if w < 8 or h < 8:
            return
        gdi = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        gdi.CreateRoundRectRgn.restype = ctypes.c_void_p
        gdi.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 6
        gdi.DeleteObject.restype = ctypes.c_int
        gdi.DeleteObject.argtypes = [ctypes.c_void_p]
        user32.SetWindowRgn.restype = ctypes.c_int
        user32.SetWindowRgn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int]
        r = max(0, int(round(radius)))
        region = gdi.CreateRoundRectRgn(0, 0, int(w) + 1, int(h) + 1,
                                        r * 2, r * 2)
        if region and not user32.SetWindowRgn(hwnd, region, True):
            gdi.DeleteObject(region)
    except Exception:
        log.debug("Не удалось скруглить окно", exc_info=True)


def minimize_window(window):
    """Сворачивает окно без системной рамки (остаётся кнопка в панели задач)."""
    if sys.platform == "win32":
        try:
            hwnd = _top_hwnd(window)
            if hwnd:
                user32 = ctypes.windll.user32
                user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
                user32.ShowWindow(ctypes.c_void_p(hwnd), 6)  # SW_MINIMIZE
                return
        except Exception:
            pass
    try:
        window.iconify()
    except tk.TclError:
        pass


def center_window(window, width, height, parent=None):
    """Ставит окно по центру экрана или родительского окна."""
    try:
        sw, sh = window.winfo_screenwidth(), window.winfo_screenheight()
        x, y = (sw - width) // 2, (sh - height) // 2
        if parent is not None:
            try:
                px, py = parent.winfo_rootx(), parent.winfo_rooty()
                pw, ph = parent.winfo_width(), parent.winfo_height()
                if pw > 50 and ph > 50:
                    x = px + (pw - width) // 2
                    y = py + (ph - height) // 2
            except tk.TclError:
                pass
        x = max(0, min(x, max(0, sw - width)))
        y = max(0, min(y, max(0, sh - height - 48)))
        window.geometry(f"{int(width)}x{int(height)}+{int(x)}+{int(y)}")
    except tk.TclError:
        pass


def bind_drag(widget, window):
    """Перетаскивание окна за указанный виджет (шапку/фон)."""
    state = {"dx": 0, "dy": 0, "active": False}

    def press(event):
        state["dx"] = event.x_root - window.winfo_x()
        state["dy"] = event.y_root - window.winfo_y()
        state["active"] = True

    def move(event):
        if state["active"]:
            window.geometry(
                f"+{event.x_root - state['dx']}+{event.y_root - state['dy']}")

    def release(_event=None):
        state["active"] = False

    widget.bind("<ButtonPress-1>", press, add="+")
    widget.bind("<B1-Motion>", move, add="+")
    widget.bind("<ButtonRelease-1>", release, add="+")


def bind_move_resize(canvas, window, scale=1.0, min_size=(800, 560),
                     edge=8):
    """Перетаскивание окна за фон и изменение размера за края/углы."""
    state = {"mode": None, "dx": 0, "dy": 0, "x": 0, "y": 0, "w": 0, "h": 0,
             "sx": 0, "sy": 0, "left": False, "right": False,
             "top": False, "bottom": False}

    def edges_at(event):
        w, h = window.winfo_width(), window.winfo_height()
        e = max(4, int(round(edge * scale)))
        left, right = event.x <= e, event.x >= w - e
        top, bottom = event.y <= e, event.y >= h - e
        return left, right, top, bottom

    def press(event):
        left, right, top, bottom = edges_at(event)
        if left or right or top or bottom:
            state.update(mode="resize", left=left, right=right, top=top,
                         bottom=bottom, sx=event.x_root, sy=event.y_root,
                         x=window.winfo_x(), y=window.winfo_y(),
                         w=window.winfo_width(), h=window.winfo_height())
        else:
            state.update(mode="move",
                         dx=event.x_root - window.winfo_x(),
                         dy=event.y_root - window.winfo_y())

    def motion(event):
        mode = state["mode"]
        if mode == "move":
            window.geometry(
                f"+{event.x_root - state['dx']}+{event.y_root - state['dy']}")
        elif mode == "resize":
            dx = event.x_root - state["sx"]
            dy = event.y_root - state["sy"]
            x, y, w, h = state["x"], state["y"], state["w"], state["h"]
            min_w, min_h = min_size
            if state["right"]:
                w = max(min_w, w + dx)
            if state["bottom"]:
                h = max(min_h, h + dy)
            if state["left"]:
                new_w = max(min_w, w - dx)
                x += w - new_w
                w = new_w
            if state["top"]:
                new_h = max(min_h, h - dy)
                y += h - new_h
                h = new_h
            window.geometry(f"{int(w)}x{int(h)}+{int(x)}+{int(y)}")

    def release(_event=None):
        state["mode"] = None

    def hover(event):
        left, right, top, bottom = edges_at(event)
        cursor = ""
        if (left and top) or (right and bottom):
            cursor = "size_nw_se"
        elif (right and top) or (left and bottom):
            cursor = "size_ne_sw"
        elif left or right:
            cursor = "size_we"
        elif top or bottom:
            cursor = "size_ns"
        try:
            canvas.configure(cursor=cursor)
        except tk.TclError:
            pass

    canvas.bind("<ButtonPress-1>", press, add="+")
    canvas.bind("<B1-Motion>", motion, add="+")
    canvas.bind("<ButtonRelease-1>", release, add="+")
    canvas.bind("<Motion>", hover, add="+")


class GlassButton(tk.Canvas):
    """Скруглённая кнопка. Понимает config(text=...), state([...]) как ttk."""

    def __init__(self, master, text="", command=None, *, style="secondary",
                 font_size=14, radius=None, focusable=True, scale=None):
        super().__init__(master, bd=0, highlightthickness=0, bg=BASE,
                         takefocus=1 if focusable else 0,
                         cursor="hand2" if focusable else "arrow")
        self._s = scale if scale is not None else dpi_scale(master)
        self._text = str(text)
        self._command = command
        self._style = style
        self._font_size = font_size * self._s
        self._radius = None if radius is None else radius * self._s
        self._enabled = True
        self._hover = False
        self._pressed = False
        self._focus = False
        self._prominent = False
        self._backdrop = None
        self._pw, self._ph = int(120 * self._s), int(44 * self._s)
        self._photo = None
        self._img_item = None
        self.configure(width=self._pw, height=self._ph)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<FocusIn>", self._on_focus_in)
        self.bind("<FocusOut>", self._on_focus_out)
        self.bind("<Return>", self._on_key)
        self.bind("<space>", self._on_key)
        self._render()

    # --- состояние
    def set_backdrop(self, crop):
        self._backdrop = crop.convert("RGBA")
        self._pw, self._ph = self._backdrop.size
        self.configure(width=self._pw, height=self._ph)
        self._render()

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        changed = False
        if "text" in kw:
            self._text = str(kw.pop("text"))
            changed = True
        if "command" in kw:
            self._command = kw.pop("command")
        if "state" in kw:
            self._set_enabled(str(kw.pop("state")) not in ("disabled", "readonly"))
            changed = True
        if "style" in kw:
            self._style = kw.pop("style")
            changed = True
        if "prominent" in kw:
            self._prominent = bool(kw.pop("prominent"))
            changed = True
        if "font_size" in kw:
            self._font_size = float(kw.pop("font_size")) * self._s
            changed = True
        if kw:
            super().configure(**kw)
        if changed:
            self._render()

    config = configure

    def _set_enabled(self, enabled):
        self._enabled = bool(enabled)
        if not self._enabled:
            self._hover = False
            self._pressed = False
        self.configure(cursor="hand2" if self._enabled else "arrow")

    def state(self, spec=None):
        if spec is None:
            return ("!disabled",) if self._enabled else ("disabled",)
        if isinstance(spec, str):
            spec = spec.split()
        for token in spec:
            token = str(token)
            if token in ("disabled", "readonly"):
                self._set_enabled(False)
            elif token in ("!disabled", "!readonly"):
                self._set_enabled(True)
        self._render()

    def instate(self, spec):
        if isinstance(spec, str):
            spec = spec.split()
        for token in spec:
            token = str(token)
            if token == "disabled" and self._enabled:
                return False
            if token == "!disabled" and not self._enabled:
                return False
        return True

    def invoke(self):
        if self._enabled and self._command is not None:
            self._command()

    # --- события
    def _on_enter(self, _event=None):
        if self._enabled:
            self._hover = True
            self._render()

    def _on_leave(self, _event=None):
        self._hover = False
        self._pressed = False
        self._render()

    def _on_press(self, _event=None):
        if self._enabled:
            self._pressed = True
            self._render()

    def _on_release(self, _event=None):
        if not self._enabled:
            return
        was_pressed = self._pressed
        self._pressed = False
        self._render()
        if was_pressed and self._hover:
            self.invoke()

    def _on_focus_in(self, _event=None):
        self._focus = True
        self._render()

    def _on_focus_out(self, _event=None):
        self._focus = False
        self._render()

    def _on_key(self, _event=None):
        if self._enabled:
            self._pressed = True
            self._render()
            self.after(60, self._finish_key)
        return "break"

    def _finish_key(self):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        self._pressed = False
        self._render()
        self.invoke()

    # --- отрисовка
    def _render(self):
        w, h = max(2, int(self._pw)), max(2, int(self._ph))
        s = self._s
        if self._backdrop is not None and self._backdrop.size == (w, h):
            img = self._backdrop.copy()
        else:
            img = Image.new("RGBA", (w, h), (238, 243, 253, 255))
        enabled, style = self._enabled, self._style
        hover = self._hover and enabled
        pressed = self._pressed and enabled
        accent_face = style in ("primary", "danger") or (
            self._prominent and style in ("secondary", "category") and enabled)
        gx, top, bottom = int(round(2.0 * s)), int(round(1.0 * s)), int(round(4.5 * s))
        fx0, fy0, fx1, fy1 = gx, top, w - gx, h - bottom
        fw, fh = fx1 - fx0, fy1 - fy0
        if fw < 6 or fh < 6:
            self._show(img)
            return
        r = self._radius if self._radius is not None else min(16 * s, fh * 0.36)
        r = min(r, fh / 2, fw / 2)
        # тень
        if style != "ghost" and not pressed:
            sh = Image.new("L", (w, h), 0)
            sh.paste(_rounded(fw, fh, r, ss=2), (fx0, fy0 + int(round(2.5 * s))))
            sh = sh.filter(ImageFilter.GaussianBlur(max(1.0, 2.6 * s)))
            alpha = 100 if accent_face else (50 if enabled else 22)
            sh = sh.point(lambda v: int(v * alpha / 255))
            if style == "danger":
                shadow_color = (176, 48, 72)
            elif accent_face:
                shadow_color = (86, 74, 214)
            else:
                shadow_color = (40, 55, 110)
            _paste_color(img, (0, 0), shadow_color, sh)
        mask = _rounded(fw, fh, r, ss=4)
        if accent_face:
            if style == "danger":
                if pressed:
                    c_top, c_bottom = (222, 58, 86), (196, 40, 70)
                elif hover:
                    c_top, c_bottom = (255, 132, 148), (250, 88, 114)
                else:
                    c_top, c_bottom = (250, 106, 124), (236, 62, 94)
            else:
                if pressed:
                    c_top, c_bottom = (88, 100, 236), (120, 84, 222)
                elif hover:
                    c_top, c_bottom = (122, 136, 255), (156, 114, 255)
                else:
                    c_top, c_bottom = (107, 120, 255), (140, 98, 250)
            face = _vertical_gradient(fw, fh, c_top, c_bottom).convert("RGBA")
            gloss = Image.new("RGBA", (fw, fh), (255, 255, 255, 255))
            gloss.putalpha(_sheen(fw, fh, 58))
            face = Image.alpha_composite(face, gloss)
            img.paste(face, (fx0, fy0), mask)
            line = _outline(fw, fh, r, 1.2 * s).point(lambda v: int(v * 110 / 255))
            _paste_color(img, (fx0, fy0), (255, 255, 255), line)
            text_color = WHITE if enabled else (224, 228, 242)
        elif style == "ghost":
            alpha = 0.0
            if enabled:
                alpha = 0.52 if hover else 0.30 if pressed else 0.0
            if pressed:
                alpha = 0.30
            if alpha > 0:
                region = img.crop((fx0, fy0, fx1, fy1)).convert("RGB")
                face = Image.blend(region, Image.new("RGB", (fw, fh), WHITE),
                                   alpha).convert("RGBA")
                img.paste(face, (fx0, fy0), mask)
                line = _outline(fw, fh, r, 1.2 * s).point(
                    lambda v: int(v * 160 / 255))
                _paste_color(img, (fx0, fy0), (255, 255, 255), line)
            text_color = TEXT if enabled else (154, 162, 180)
        else:  # secondary / category
            if not enabled:
                alpha = 0.28
            elif pressed:
                alpha = 0.44
            elif hover:
                alpha = 0.80
            else:
                alpha = 0.55
            region = img.crop((fx0, fy0, fx1, fy1)).convert("RGB")
            face = Image.blend(region, Image.new("RGB", (fw, fh), WHITE),
                               alpha).convert("RGBA")
            img.paste(face, (fx0, fy0), mask)
            line = _outline(fw, fh, r, 1.2 * s).point(
                lambda v: int(v * (235 if hover else 205) / 255))
            _paste_color(img, (fx0, fy0), (255, 255, 255), line)
            if hover and enabled:
                glow = _outline(fw, fh, r, 1.6 * s).point(lambda v: int(v * 120 / 255))
                _paste_color(img, (fx0, fy0), ACCENT, glow)
            text_color = TEXT if enabled else (150, 158, 176)
        if self._focus:
            ring = _outline(w - 2, h - 2, r + 1, 1.6 * s).point(
                lambda v: int(v * 210 / 255))
            _paste_color(img, (1, 1), ACCENT, ring)
        weight = "semibold" if (accent_face or style == "secondary") else "regular"
        font = load_font(self._font_size, weight)
        text = fit_text(font, self._text, max(8.0, fw - 16 * s))
        dy = 1 * s if pressed else 0
        ImageDraw.Draw(img).text(
            (fx0 + fw / 2, fy0 + fh / 2 + dy), text, font=font,
            fill=text_color, anchor="mm")
        self._show(img)

    def _show(self, img):
        self._photo = ImageTk.PhotoImage(img)
        if self._img_item is None:
            self._img_item = self.create_image(0, 0, anchor="nw",
                                               image=self._photo)
        else:
            self.itemconfigure(self._img_item, image=self._photo)


class GlassToggle(tk.Canvas):
    """Скруглённый переключатель-пилюля, связанный с BooleanVar."""

    def __init__(self, master, variable, *, scale=None):
        self._s = scale if scale is not None else dpi_scale(master)
        self._pw, self._ph = int(round(50 * self._s)), int(round(28 * self._s))
        super().__init__(master, width=self._pw, height=self._ph, bd=0,
                         highlightthickness=0, bg=BASE, takefocus=1,
                         cursor="hand2")
        self._var = variable
        self._pos = 1.0 if bool(variable.get()) else 0.0
        self._target = self._pos
        self._enabled = True
        self._hover = False
        self._backdrop = None
        self._photo = None
        self._img_item = None
        self._after = None
        self._trace = None
        try:
            self._trace = variable.trace_add("write", self._on_var)
        except Exception:
            pass
        self.bind("<Button-1>", self._click)
        self.bind("<Return>", self._key)
        self.bind("<space>", self._key)
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._render()

    def set_backdrop(self, crop):
        self._backdrop = crop.convert("RGBA")
        self._pw, self._ph = self._backdrop.size
        self.configure(width=self._pw, height=self._ph)
        self._render()

    def set_enabled(self, enabled=True):
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if self._enabled else "arrow")
        self._render()

    def get(self):
        return bool(self._var.get())

    def set(self, value):
        self._var.set(bool(value))

    def _on_var(self, *_args):
        try:
            target = 1.0 if bool(self._var.get()) else 0.0
        except tk.TclError:
            return
        if abs(target - self._target) < 1e-9:
            return
        self._target = target
        if self._after is not None:
            try:
                self.after_cancel(self._after)
            except tk.TclError:
                pass
        start = self._pos
        t0 = time.perf_counter()

        def step():
            self._after = None
            try:
                if not self.winfo_exists():
                    return
            except tk.TclError:
                return
            t = min(1.0, (time.perf_counter() - t0) / 0.16)
            eased = 1 - (1 - t) ** 3
            self._pos = start + (self._target - start) * eased
            self._render()
            if t < 1:
                self._after = self.after(15, step)

        step()

    def _click(self, _event=None):
        if not self._enabled:
            return
        try:
            self.focus_set()
        except tk.TclError:
            pass
        self._var.set(not bool(self._var.get()))

    def _key(self, _event=None):
        self._click()
        return "break"

    def _enter(self, _event=None):
        if self._enabled:
            self._hover = True
            self._render()

    def _leave(self, _event=None):
        self._hover = False
        self._render()

    def _on_destroy(self, _event=None):
        if self._after is not None:
            try:
                self.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None
        if self._trace is not None:
            try:
                self._var.trace_remove("write", self._trace)
            except (tk.TclError, ValueError):
                pass
            self._trace = None

    def _render(self):
        w, h = max(2, int(self._pw)), max(2, int(self._ph))
        s = self._s
        if self._backdrop is not None and self._backdrop.size == (w, h):
            img = self._backdrop.copy()
        else:
            img = Image.new("RGBA", (w, h), (238, 243, 253, 255))
        tx, ty = int(round(2 * s)), int(round(2 * s))
        tw, th = w - 2 * tx, h - 2 * ty
        if tw < 6 or th < 6:
            self._show(img)
            return
        r = th / 2
        mask = _rounded(tw, th, r, ss=4)
        region = img.crop((tx, ty, tx + tw, ty + th)).convert("RGB")
        if self._pos > 0.02 and self._enabled:
            top, bottom = (110, 124, 255), (140, 98, 250)
            if self._hover:
                top, bottom = (124, 138, 255), (156, 114, 255)
            track = _vertical_gradient(tw, th, top, bottom).convert("RGBA")
            if self._pos < 0.98:
                off = Image.blend(region, Image.new("RGB", (tw, th), (158, 172, 198)),
                                  0.58).convert("RGBA")
                track = Image.blend(off, track, self._pos)
            img.paste(track, (tx, ty), mask)
        else:
            alpha = 0.62 if self._enabled else 0.30
            if self._hover and self._enabled:
                alpha = 0.72
            off = Image.blend(region, Image.new("RGB", (tw, th), (158, 172, 198)),
                              alpha).convert("RGBA")
            img.paste(off, (tx, ty), mask)
        line = _outline(tw, th, r, 1.1 * s).point(lambda v: int(v * 150 / 255))
        _paste_color(img, (tx, ty), (255, 255, 255), line)
        # бегунок
        d = th - 6 * s
        kx = tx + 3 * s + self._pos * (tw - 6 * s - d)
        ky = ty + 3 * s
        kd = max(4, int(round(d)))
        kx_i, ky_i = int(round(kx)), int(round(ky))
        sh = Image.new("L", (w, h), 0)
        sh.paste(_circle(kd, ss=2), (kx_i, ky_i + int(round(1.5 * s))))
        sh = sh.filter(ImageFilter.GaussianBlur(max(1.0, 2.0 * s))).point(
            lambda v: int(v * 80 / 255))
        _paste_color(img, (0, 0), (30, 42, 90), sh)
        knob = Image.new("RGBA", (kd, kd), (255, 255, 255, 255))
        if not self._enabled:
            knob = Image.new("RGBA", (kd, kd), (238, 241, 248, 255))
        gloss = Image.new("RGBA", (kd, kd), (255, 255, 255, 255))
        gloss.putalpha(_sheen(kd, kd, 40, part=0.5))
        knob = Image.alpha_composite(knob, gloss)
        img.paste(knob, (kx_i, ky_i), _circle(kd, ss=4))
        self._show(img)

    def _show(self, img):
        self._photo = ImageTk.PhotoImage(img)
        if self._img_item is None:
            self._img_item = self.create_image(0, 0, anchor="nw",
                                               image=self._photo)
        else:
            self.itemconfigure(self._img_item, image=self._photo)


class GlassEntry(tk.Canvas):
    """Скруглённое поле ввода: tk.Entry внутри нарисованной стеклянной капсулы."""

    def __init__(self, master, textvariable=None, *, font_size=14,
                 justify="left", scale=None):
        super().__init__(master, bd=0, highlightthickness=0, bg=BASE)
        self._s = scale if scale is not None else dpi_scale(master)
        self._pw, self._ph = int(320 * self._s), int(46 * self._s)
        self._backdrop = None
        self._photo = None
        self._img_item = None
        self._focus = False
        self._font_size = font_size * self._s
        self._entry = tk.Entry(
            self, textvariable=textvariable, relief="flat", bd=0,
            highlightthickness=0, bg="#F3F6FD", fg=TEXT_HEX,
            insertbackground=ACCENT_HEX, insertwidth=max(1, int(1.6 * self._s)),
            selectbackground="#8A96FF", selectforeground="#FFFFFF",
            font=tk_font(self, self._font_size), justify=justify)
        self._win = self.create_window(0, 0, anchor="w", window=self._entry)
        self._entry.bind("<FocusIn>", self._on_focus_in, add="+")
        self._entry.bind("<FocusOut>", self._on_focus_out, add="+")
        self.bind("<Button-1>", lambda _e: self._entry.focus_set())
        self._render()

    @property
    def entry(self):
        return self._entry

    def get(self):
        return self._entry.get()

    def delete(self, first, last=None):
        self._entry.delete(first, last)

    def insert(self, index, text):
        self._entry.insert(index, text)

    def focus_set(self):
        self._entry.focus_set()

    def set_backdrop(self, crop):
        self._backdrop = crop.convert("RGBA")
        self._pw, self._ph = self._backdrop.size
        self.configure(width=self._pw, height=self._ph)
        self._render()

    def _on_focus_in(self, _event=None):
        self._focus = True
        self._render()

    def _on_focus_out(self, _event=None):
        self._focus = False
        self._render()

    def _render(self):
        w, h = max(2, int(self._pw)), max(2, int(self._ph))
        s = self._s
        if self._backdrop is not None and self._backdrop.size == (w, h):
            img = self._backdrop.copy()
        else:
            img = Image.new("RGBA", (w, h), (238, 243, 253, 255))
        gx, gy, gb = int(round(3.0 * s)), int(round(1.5 * s)), int(round(5.0 * s))
        x0, y0, x1, y1 = gx, gy, w - gx, h - gb
        fw, fh = x1 - x0, y1 - y0
        if fw < 10 or fh < 10:
            self._show(img)
            return
        r = min(13 * s, fh / 2)
        if self._focus:
            glow = _outline(fw + int(4 * s), fh + int(4 * s), r + 2 * s,
                            max(1.6, 2.2 * s)).point(lambda v: int(v * 140 / 255))
            glow = glow.filter(ImageFilter.GaussianBlur(max(1.0, 1.2 * s)))
            _paste_color(img, (x0 - int(2 * s), y0 - int(2 * s)), ACCENT, glow)
        region = img.crop((x0, y0, x1, y1)).convert("RGB")
        alpha = 0.88 if self._focus else 0.68
        face = Image.blend(region, Image.new("RGB", (fw, fh), WHITE), alpha)
        img.paste(face.convert("RGBA"), (x0, y0), _rounded(fw, fh, r, ss=4))
        if self._focus:
            line = _outline(fw, fh, r, max(1.2, 1.6 * s)).point(
                lambda v: int(v * 235 / 255))
            _paste_color(img, (x0, y0), ACCENT, line)
        else:
            line = _outline(fw, fh, r, max(1.0, 1.2 * s)).point(
                lambda v: int(v * 215 / 255))
            _paste_color(img, (x0, y0), (255, 255, 255), line)
        # цвет фона Entry под цвет поля (чтобы не было видно прямоугольника)
        pad_x = int(round(16 * s))
        try:
            mean = face.crop((pad_x, fh // 4, max(pad_x + 4, fw - pad_x),
                              max(fh // 4 + 4, fh * 3 // 4))).resize(
                (1, 1), Image.BOX).getpixel((0, 0))
            hex_color = "#%02x%02x%02x" % mean
            if self._entry.cget("bg") != hex_color:
                self._entry.configure(bg=hex_color)
        except Exception:
            pass
        eh = max(8, int(round(self._font_size * 1.5)))
        self.coords(self._win, pad_x, h / 2.0)
        self.itemconfigure(self._win, width=max(10, w - 2 * pad_x), height=eh)
        self._show(img)

    def _show(self, img):
        self._photo = ImageTk.PhotoImage(img)
        if self._img_item is None:
            self._img_item = self.create_image(0, 0, anchor="nw",
                                               image=self._photo)
            self.tag_lower(self._img_item)
        else:
            self.itemconfigure(self._img_item, image=self._photo)


class GlassLabel(tk.Canvas):
    """Надпись на фоне-подложке (как часть стеклянной панели)."""

    def __init__(self, master, text="", *, font_size=14, color=TEXT,
                 semibold=False, heading=False, scale=None):
        super().__init__(master, bd=0, highlightthickness=0, bg=BASE)
        self._s = scale if scale is not None else dpi_scale(master)
        self._text = str(text)
        self._font_size = font_size
        self._color = color
        self._semibold = semibold
        self._heading = heading
        self._pw, self._ph = int(200 * self._s), int(30 * self._s)
        self._backdrop = None
        self._photo = None
        self._img_item = None
        self._render()

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        if "text" in kw:
            self._text = str(kw.pop("text"))
            self._render()
        if kw:
            super().configure(**kw)

    config = configure

    def set_backdrop(self, crop):
        self._backdrop = crop.convert("RGBA")
        self._pw, self._ph = self._backdrop.size
        self.configure(width=self._pw, height=self._ph)
        self._render()

    def _lines(self):
        s = self._s
        if self._heading:
            raw = self._text.split("\n")
            lines = [(raw[0], self._font_size * s, "semibold", TEXT)]
            for line in raw[1:]:
                color = ACCENT_DARK if line.startswith("Похоже на:") else MUTED
                lines.append((line, max(10.0, self._font_size - 3) * s,
                              "regular", color))
            return lines
        return [(part, self._font_size * s,
                 "semibold" if self._semibold else "regular", self._color)
                for part in self._text.split("\n")]

    def _render(self):
        w, h = max(2, int(self._pw)), max(2, int(self._ph))
        if self._backdrop is not None and self._backdrop.size == (w, h):
            img = self._backdrop.copy()
        else:
            img = Image.new("RGBA", (w, h), (238, 243, 253, 255))
        lines = [(load_font(size, weight), text, color)
                 for text, size, weight, color in self._lines() if text]
        if lines:
            gap = int(round(5 * self._s))
            heights = [max(f.getbbox("Ag")[3], f.size) for f, _, _ in lines]
            total = sum(heights) + gap * (len(lines) - 1)
            y = max(0.0, (h - total) / 2.0)
            draw = ImageDraw.Draw(img)
            for (font, text, color), line_h in zip(lines, heights):
                draw.text((0, y), text, font=font, fill=color, anchor="lt")
                y += line_h + gap
        self._photo = ImageTk.PhotoImage(img)
        if self._img_item is None:
            self._img_item = self.create_image(0, 0, anchor="nw",
                                               image=self._photo)
        else:
            self.itemconfigure(self._img_item, image=self._photo)


class PhotoView(tk.Canvas):
    """Область показа фото с «замороженным» стеклом под изображением."""

    def __init__(self, master, *, scale=None):
        super().__init__(master, bd=0, highlightthickness=0, bg="#F1F5FD")
        self._s = scale if scale is not None else dpi_scale(master)
        self._pw, self._ph = int(800 * self._s), int(480 * self._s)
        self._backdrop = None
        self._content = None
        self._text = ""
        self._photo = None
        self._img_item = None

    def set_backdrop(self, crop):
        self._backdrop = crop.convert("RGBA")
        self._pw, self._ph = self._backdrop.size
        self.configure(width=self._pw, height=self._ph)
        self._render()

    def inner_size(self):
        s = self._s
        w, h = self._pw, self._ph
        if w < 80 or h < 80:
            return int(760 * s), int(480 * s)
        pad = int(round(10 * s))
        return max(60, w - 2 * pad), max(60, h - 2 * pad)

    def show(self, image=None, text=""):
        self._content = image
        self._text = str(text)
        self._render()

    def _render(self):
        w, h = max(2, int(self._pw)), max(2, int(self._ph))
        if self._backdrop is not None and self._backdrop.size == (w, h):
            img = self._backdrop.copy()
        else:
            img = Image.new("RGBA", (w, h), (242, 246, 254, 255))
        if self._content is not None:
            content = self._content
            cw, ch = content.size
            if cw > w or ch > h:
                content = content.crop((0, 0, min(cw, w), min(ch, h)))
                cw, ch = content.size
            x, y = max(0, (w - cw) // 2), max(0, (h - ch) // 2)
            img.alpha_composite(content.convert("RGBA"), (x, y))
        elif self._text:
            font = load_font(14 * self._s, "regular")
            lines = wrap_text(self._text, font, max(60, w - int(40 * self._s)))
            line_h = int(14 * self._s * 1.45)
            total = line_h * len(lines)
            y = max(0.0, (h - total) / 2.0)
            draw = ImageDraw.Draw(img)
            for line in lines:
                draw.text((w / 2, y + line_h / 2), line, font=font,
                          fill=MUTED, anchor="mm")
                y += line_h
        self._photo = ImageTk.PhotoImage(img)
        if self._img_item is None:
            self._img_item = self.create_image(0, 0, anchor="nw",
                                               image=self._photo)
        else:
            self.itemconfigure(self._img_item, image=self._photo)
