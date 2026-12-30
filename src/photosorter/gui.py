"""Графический интерфейс: стартовое окно и окно сортировки."""
import importlib.util
import logging
import queue
import shutil
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageDraw, ImageOps, ImageTk

from . import __version__, core, recognition, settings
from .glass import (
    ACCENT_DARK,
    BASE,
    HINT,
    MUTED,
    TEXT,
    WARN,
    GlassButton,
    GlassEntry,
    GlassLabel,
    GlassToggle,
    PhotoView,
    apply_window_style,
    aurora_background,
    dpi_scale,
    draw_glass_panel,
    draw_orb,
    draw_pill,
    load_font,
    rounded_photo,
    tk_font,
    wrap_text,
)

log = logging.getLogger(__name__)

APP_TITLE = "Сортировщик фото"


def _draw(chrome, xy, text, font, fill=TEXT, anchor="lt"):
    ImageDraw.Draw(chrome).text(xy, text, font=font, fill=fill, anchor=anchor)


def _place(widget, chrome, box):
    """Ставит виджет на canvas и даёт ему подложку — кусок фона под ним."""
    x, y, w, h = (int(round(v)) for v in box)
    if w < 2 or h < 2:
        return
    widget.place(x=x, y=y, width=w, height=h)
    crop = chrome.crop((x, y, x + w, y + h))
    if hasattr(widget, "set_backdrop"):
        widget.set_backdrop(crop)
    if isinstance(widget, tk.Text):
        mean = crop.convert("RGB").resize((1, 1), Image.BOX).getpixel((0, 0))
        widget.configure(bg="#%02x%02x%02x" % mean)


def _fit_scale(widget, design_w, design_h):
    """Масштаб интерфейса по DPI, но так, чтобы окно поместилось на экран."""
    s = dpi_scale(widget)
    try:
        sw, sh = widget.winfo_screenwidth(), widget.winfo_screenheight()
        s = min(s, max(0.72, (sw - 60) / design_w),
                max(0.72, (sh - 140) / design_h))
    except tk.TclError:
        pass
    return s


def neural_available():
    """Есть ли библиотеки для распознавания (torch и transformers)."""
    try:
        return all(importlib.util.find_spec(name) is not None
                   for name in ("torch", "transformers"))
    except (ImportError, ValueError):
        return False


def is_key(event, code, latin, cyrillic):
    """Клавиша в любой раскладке: код (Windows) или имя символа."""
    if sys.platform == "win32" and event.keycode == code:
        return True
    return event.keysym in (latin, latin.upper(), *cyrillic)


class QueueReporter(recognition.Reporter):
    """Передаёт сообщения из рабочего потока в окно через очередь."""

    def __init__(self):
        self.events = queue.Queue()

    def progress(self, text):
        self.events.put(("progress", text))

    def _ask(self, kind, title, text):
        done = threading.Event()
        self.events.put((kind, title, text, done))
        done.wait()  # поток ждёт, пока окно покажет сообщение

    def info(self, title, text):
        self._ask("info", title, text)

    def warn(self, title, text):
        self._ask("warn", title, text)


# ---------------------------------------------------------------- старт

class StartFrame(tk.Canvas):
    """Выбор папок и режимов перед началом сортировки."""

    def __init__(self, root, cfg, on_start):
        super().__init__(root, bg=BASE, highlightthickness=0, bd=0)
        self.root, self.cfg, self.on_start = root, cfg, on_start
        self.pack(fill="both", expand=True)
        root.title(APP_TITLE)
        root.configure(bg=BASE)
        apply_window_style(root)
        self.s = _fit_scale(self, 820, 660)
        geometry = f"{int(round(820 * self.s))}x{int(round(660 * self.s))}"
        root.geometry(geometry)
        root.minsize(int(round(820 * self.s)), int(round(660 * self.s)))

        self.root_var = tk.StringVar(value=cfg.root_dir)
        self.inbox_var = tk.StringVar(value=cfg.inbox_dir)
        self.name_var = tk.BooleanVar(value=cfg.by_name)
        self.neural = neural_available()
        self.neural_var = tk.BooleanVar(value=cfg.use_neural and self.neural)
        self.delay_var = tk.StringVar(value=str(cfg.auto_delay_ms))

        self.root_entry = GlassEntry(self, self.root_var, scale=self.s)
        self.browse_root_button = GlassButton(self, "Обзор...", self.browse_root,
                                              scale=self.s)
        self.inbox_entry = GlassEntry(self, self.inbox_var, scale=self.s)
        self.browse_inbox_button = GlassButton(self, "Обзор...",
                                               self.browse_inbox, scale=self.s)
        self.name_toggle = GlassToggle(self, self.name_var, scale=self.s)
        self.neural_toggle = GlassToggle(self, self.neural_var, scale=self.s)
        if not self.neural:
            self.neural_toggle.set_enabled(False)
        self.delay_entry = GlassEntry(self, self.delay_var, justify="center",
                                      scale=self.s)
        self.start_button = GlassButton(self, "Начать", self.start,
                                        style="primary", scale=self.s)
        self.train_button = GlassButton(self, "Дообучить модель...", self.train,
                                        scale=self.s)
        self.ml_button = GlassButton(self, "Установить нейросеть",
                                     self.install_ml, scale=self.s)
        self.about_button = GlassButton(self, "О программе", self.about,
                                        style="ghost", scale=self.s)
        if not self.neural:
            self.train_button.state(["disabled"])
        if self.neural:
            self.ml_button.state(["disabled"])

        self._chrome = None
        self._chrome_photo = None
        self._bg_item = None
        self._job = None
        self._last_size = (0, 0)
        self.bind("<Configure>", self._on_configure)

    def destroy(self):
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None
        super().destroy()

    def _on_configure(self, event):
        size = (event.width, event.height)
        if size == self._last_size:
            return
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
        self._job = self.after(20, self._rebuild)

    def _rebuild(self):
        self._job = None
        w, h = self.winfo_width(), self.winfo_height()
        if w < 100 or h < 100:
            return
        s = self.s
        chrome = aurora_background(w, h)
        m = int(round(18 * s))
        px0, py0, px1, py1 = m, m, w - m, h - m
        draw_glass_panel(chrome, (px0, py0, px1, py1), int(round(34 * s)),
                         frost=168, blur=int(round(28 * s)), sheen=64)
        left = px0 + int(round(40 * s))
        right = px1 - int(round(40 * s))
        row_h = int(round(46 * s))
        f_title = load_font(27 * s, "semibold")
        f_sub = load_font(13.5 * s, "regular")
        f_label = load_font(14 * s, "semibold")
        f_hint = load_font(12.5 * s, "regular")
        f_text = load_font(14 * s, "regular")
        f_chip = load_font(12 * s, "semibold")
        f_btn = load_font(14 * s, "semibold")

        def Y(design):
            return py0 + design * s

        _draw(chrome, (left, Y(28)), "Сортировщик фото", f_title)
        _draw(chrome, (left + s, Y(69)),
              "Раскладывайте фотографии по категориям — вручную или с нейросетью",
              f_sub, MUTED)
        ver = f"v{__version__}"
        chip_w = f_chip.getlength(ver) + 24 * s
        chip_h = 28 * s
        chip = (right - chip_w, Y(30), right, Y(30) + chip_h)
        draw_pill(chrome, chip, chip_h / 2, alpha=110, border_alpha=180)
        _draw(chrome, (right - chip_w / 2, Y(30) + chip_h / 2), ver, f_chip,
              ACCENT_DARK, "mm")

        # Поля и кнопки обзора
        browse_w = max(int(round(106 * s)),
                       int(f_text.getlength("Обзор...") + 46 * s))
        bx = right - browse_w
        entry_w = bx - 12 * s - left
        _draw(chrome, (left, Y(112)), "Папка с категориями", f_label)
        _place(self.root_entry, chrome, (left, Y(140), entry_w, row_h))
        _place(self.browse_root_button, chrome,
               (bx, Y(140), browse_w, row_h))
        _draw(chrome, (left + 2 * s, Y(195)),
              "Каждая подпапка — одна категория", f_hint, HINT)
        _draw(chrome, (left, Y(230)), "Папка с фото для сортировки", f_label)
        _place(self.inbox_entry, chrome, (left, Y(258), entry_w, row_h))
        _place(self.browse_inbox_button, chrome,
               (bx, Y(258), browse_w, row_h))
        _draw(chrome, (left + 2 * s, Y(313)),
              "Если пусто — фото лежат прямо в папке с категориями",
              f_hint, HINT)

        # Переключатели
        tw, th = int(round(50 * s)), int(round(28 * s))
        t1y = Y(350) + int(round(2 * s))
        tx = left + int(round(2 * s))
        _place(self.name_toggle, chrome, (tx, t1y, tw, th))
        _draw(chrome, (tx + tw + 14 * s, t1y + th / 2),
              "Сначала сортировать по названию файла", f_text, TEXT, "lm")
        t2y = Y(396) + int(round(2 * s))
        _place(self.neural_toggle, chrome, (tx, t2y, tw, th))
        neural_text = "Использовать нейросеть"
        _draw(chrome, (tx + tw + 14 * s, t2y + th / 2), neural_text,
              f_text, TEXT, "lm")
        if not self.neural:
            nx = tx + tw + 14 * s + f_text.getlength(neural_text) + 14 * s
            _draw(chrome, (nx, t2y + th / 2),
                  "не установлена — нажмите «Установить нейросеть»",
                  f_hint, WARN, "lm")

        # Пауза
        delay_y = Y(456)
        delay_label = "Пауза в режиме авто:"
        _draw(chrome, (left + 2 * s, delay_y + 21 * s), delay_label,
              f_text, TEXT, "lm")
        dx = left + 2 * s + f_text.getlength(delay_label) + 14 * s
        _place(self.delay_entry, chrome, (dx, delay_y, 84 * s, 42 * s))
        _draw(chrome, (dx + 84 * s + 10 * s, delay_y + 21 * s), "мс",
              f_text, MUTED, "lm")

        # Кнопки внизу
        btn_h = int(round(46 * s))
        btn_y = py1 - int(round(24 * s)) - btn_h

        def width_of(text, extra):
            return int(round(f_btn.getlength(text) + extra * s))

        about_w = width_of("О программе", 40)
        _place(self.about_button, chrome,
               (right - about_w, btn_y, about_w, btn_h))
        x = left
        start_w = max(int(round(132 * s)), width_of("Начать", 56))
        _place(self.start_button, chrome, (x, btn_y, start_w, btn_h))
        x += start_w + 12 * s
        train_w = width_of("Дообучить модель...", 40)
        _place(self.train_button, chrome, (x, btn_y, train_w, btn_h))
        x += train_w + 12 * s
        ml_w = width_of("Установить нейросеть", 40)
        _place(self.ml_button, chrome, (x, btn_y, ml_w, btn_h))

        self._chrome = chrome
        self._chrome_photo = ImageTk.PhotoImage(chrome)
        if self._bg_item is None:
            self._bg_item = self.create_image(0, 0, anchor="nw",
                                              image=self._chrome_photo)
        else:
            self.itemconfigure(self._bg_item, image=self._chrome_photo)
        self._last_size = (w, h)

    def browse_root(self):
        path = filedialog.askdirectory(title="Папка с категориями",
                                       initialdir=self.root_var.get() or None)
        if path:
            self.root_var.set(path)

    def browse_inbox(self):
        path = filedialog.askdirectory(
            title="Папка с неотсортированными фото",
            initialdir=self.inbox_var.get() or self.root_var.get() or None)
        if path:
            self.inbox_var.set(path)

    def collect(self):
        """Проверяет поля. Возвращает Settings или None (с сообщением)."""
        root_dir = self.root_var.get().strip()
        inbox_dir = self.inbox_var.get().strip()
        if not root_dir or not Path(root_dir).is_dir():
            messagebox.showerror("Ошибка", "Укажите существующую папку "
                                 "с категориями.")
            return None
        if not core.list_categories(root_dir):
            messagebox.showerror(
                "Ошибка", "В выбранной папке нет подпапок-категорий. "
                "Создайте по папке на каждую категорию.")
            return None
        if inbox_dir and not Path(inbox_dir).is_dir():
            messagebox.showerror("Ошибка", "Папка с фото для сортировки "
                                 "не найдена.")
            return None
        try:
            delay = int(self.delay_var.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Пауза должна быть целым числом "
                                 "миллисекунд.")
            return None
        cfg = settings.Settings(
            root_dir=root_dir, inbox_dir=inbox_dir,
            by_name=self.name_var.get(),
            use_neural=self.neural_var.get(),
            auto_delay_ms=max(1, min(delay, 5000)))
        cfg.save()
        return cfg

    def start(self):
        cfg = self.collect()
        if cfg:
            self.destroy()
            self.on_start(cfg)

    def train(self):
        root_dir = self.root_var.get().strip()
        if not root_dir or not Path(root_dir).is_dir():
            messagebox.showerror("Ошибка", "Сначала укажите папку "
                                 "с категориями.")
            return
        TrainWindow(self.root, root_dir)

    def install_ml(self):
        MLInstallWindow(self.root)

    def about(self):
        messagebox.showinfo(
            "О программе",
            f"{APP_TITLE} {__version__}\n\n"
            "Раскладывает фото по папкам-категориям вручную, по названию "
            "файла и с помощью нейросети.\n\n"
            f"Файлы программы: {settings.data_dir()}")


class TrainWindow(tk.Toplevel):
    """Окно дообучения нейросети на папках пользователя."""

    def __init__(self, parent, root_dir):
        super().__init__(parent)
        self.root_dir = root_dir
        self.title("Дообучение нейросети")
        self.configure(bg=BASE)
        apply_window_style(self)
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.thread = None
        self.s = _fit_scale(self, 760, 520)
        self.geometry(f"{int(round(760 * self.s))}x{int(round(520 * self.s))}")
        self.minsize(int(round(760 * self.s)), int(round(520 * self.s)))
        s = self.s
        self.bg = tk.Canvas(self, bg=BASE, highlightthickness=0, bd=0)
        self.bg.pack(fill="both", expand=True)
        self.begin_button = GlassButton(self.bg, "Начать обучение",
                                        self.begin, style="primary",
                                        scale=self.s)
        self.stop_button = GlassButton(self.bg, "Остановить", self.stop.set,
                                       scale=self.s)
        self.stop_button.state(["disabled"])
        self.text = tk.Text(
            self.bg, height=18, wrap="word", state="disabled", relief="flat",
            bd=0, highlightthickness=0, font=tk_font(self.bg, 12.5 * s),
            fg="#202A44", bg="#F2F5FC", padx=int(14 * s), pady=int(10 * s),
            spacing1=int(2 * s), spacing3=int(2 * s))
        self._chrome = None
        self._chrome_photo = None
        self._bg_item = None
        self._job = None
        self._last_size = (0, 0)
        self.bg.bind("<Configure>", self._on_configure)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def destroy(self):
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None
        super().destroy()

    def _on_configure(self, event):
        if (event.width, event.height) == self._last_size:
            return
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
        self._job = self.after(20, self._rebuild)

    def _rebuild(self):
        self._job = None
        w, h = self.bg.winfo_width(), self.bg.winfo_height()
        if w < 100 or h < 100:
            return
        s = self.s
        chrome = aurora_background(w, h)
        m = int(round(18 * s))
        draw_glass_panel(chrome, (m, m, w - m, h - m), int(round(32 * s)),
                         frost=168, blur=int(round(26 * s)), sheen=60)
        left = m + int(round(40 * s))
        f_title = load_font(21 * s, "semibold")
        f_hint = load_font(12.5 * s, "regular")
        f_btn = load_font(13.5 * s, "semibold")
        _draw(chrome, (left, m + 26 * s), "Дообучение нейросети", f_title)
        _draw(chrome, (left, m + 64 * s),
              "Нужна видеокарта NVIDIA; на процессоре обучение идёт очень долго.",
              f_hint, MUTED)
        by = m + 98 * s
        bh = int(round(44 * s))
        bw1 = int(round(f_btn.getlength("Начать обучение") + 52 * s))
        bw2 = int(round(f_btn.getlength("Остановить") + 44 * s))
        _place(self.begin_button, chrome, (left, by, bw1, bh))
        _place(self.stop_button, chrome, (left + bw1 + 10 * s, by, bw2, bh))
        card = (m + int(round(28 * s)), by + bh + int(round(18 * s)),
                w - m - int(round(28 * s)), h - m - int(round(28 * s)))
        draw_glass_panel(chrome, card, int(round(20 * s)), frost=150,
                         blur=int(round(20 * s)), shadow=False, sheen=40)
        pad = int(round(14 * s))
        _place(self.text, chrome, (card[0] + pad, card[1] + pad,
                                   card[2] - card[0] - 2 * pad,
                                   card[3] - card[1] - 2 * pad))
        self._chrome = chrome
        self._chrome_photo = ImageTk.PhotoImage(chrome)
        if self._bg_item is None:
            self._bg_item = self.bg.create_image(0, 0, anchor="nw",
                                                 image=self._chrome_photo)
        else:
            self.bg.itemconfigure(self._bg_item, image=self._chrome_photo)
        self._last_size = (w, h)

    def write(self, line):
        self.text.config(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")
        self.text.config(state="disabled")

    def begin(self):
        try:
            from . import finetune
        except Exception as error:
            messagebox.showerror("Ошибка", "Не удалось подключить "
                                 f"нейросеть:\n{error}")
            return
        self.stop.clear()
        self.begin_button.state(["disabled"])
        self.stop_button.config(state="normal")

        def work():
            try:
                finetune.train_model(self.root_dir, log=self.events.put,
                                     stop=self.stop)
            except Exception as error:
                log.exception("Ошибка дообучения")
                self.events.put(f"Ошибка: {error}")

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.poll()

    def poll(self):
        try:
            while True:
                self.write(self.events.get_nowait())
        except queue.Empty:
            pass
        if self.thread.is_alive():
            self.after(200, self.poll)
        else:
            self.begin_button.state(["!disabled"])
            self.stop_button.config(state="disabled")
            self.write("Готово.")

    def close(self):
        if self.thread and self.thread.is_alive():
            if not messagebox.askyesno("Обучение идёт",
                                       "Остановить обучение и закрыть окно?"):
                return
            self.stop.set()
        self.destroy()


class MLInstallWindow(tk.Toplevel):
    """Загрузка и установка пакета нейросети с GitHub."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Установка нейросети")
        self.configure(bg=BASE)
        apply_window_style(self)
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.thread = None
        self.s = _fit_scale(self, 720, 480)
        self.geometry(f"{int(round(720 * self.s))}x{int(round(480 * self.s))}")
        self.minsize(int(round(720 * self.s)), int(round(480 * self.s)))
        s = self.s
        self.bg = tk.Canvas(self, bg=BASE, highlightthickness=0, bd=0)
        self.bg.pack(fill="both", expand=True)
        self.start_button = GlassButton(self.bg, "Установить", self.begin,
                                        style="primary", scale=self.s)
        self.stop_button = GlassButton(self.bg, "Отменить", self.cancel.set,
                                       scale=self.s)
        self.stop_button.state(["disabled"])
        self.status = GlassLabel(self.bg, "", font_size=13, color=MUTED,
                                 scale=self.s)
        self.text = tk.Text(
            self.bg, height=12, wrap="word", state="disabled", relief="flat",
            bd=0, highlightthickness=0, font=tk_font(self.bg, 12.5 * s),
            fg="#202A44", bg="#F2F5FC", padx=int(14 * s), pady=int(10 * s),
            spacing1=int(2 * s), spacing3=int(2 * s))
        self._chrome = None
        self._chrome_photo = None
        self._bg_item = None
        self._job = None
        self._last_size = (0, 0)
        self.bg.bind("<Configure>", self._on_configure)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def destroy(self):
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None
        super().destroy()

    def _on_configure(self, event):
        if (event.width, event.height) == self._last_size:
            return
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
        self._job = self.after(20, self._rebuild)

    def _rebuild(self):
        self._job = None
        w, h = self.bg.winfo_width(), self.bg.winfo_height()
        if w < 100 or h < 100:
            return
        s = self.s
        chrome = aurora_background(w, h)
        m = int(round(18 * s))
        draw_glass_panel(chrome, (m, m, w - m, h - m), int(round(32 * s)),
                         frost=168, blur=int(round(26 * s)), sheen=60)
        left = m + int(round(40 * s))
        right = w - m - int(round(40 * s))
        f_title = load_font(21 * s, "semibold")
        f_hint = load_font(12.5 * s, "regular")
        f_btn = load_font(13.5 * s, "semibold")
        _draw(chrome, (left, m + 24 * s), "Установка нейросети", f_title)
        hint = ("Загрузится около 3,5 ГБ, на диске с профилем нужно около "
                "14 ГБ свободно и интернет. Драйвер видеокарты NVIDIA должен "
                "быть установлен отдельно.")
        y = m + 62 * s
        line_h = int(round(12.5 * s * 1.45))
        for line in wrap_text(hint, f_hint, right - left):
            _draw(chrome, (left, y), line, f_hint, MUTED)
            y += line_h
        by = y + 14 * s
        bh = int(round(44 * s))
        bw1 = int(round(f_btn.getlength("Установить") + 52 * s))
        bw2 = int(round(f_btn.getlength("Отменить") + 44 * s))
        _place(self.start_button, chrome, (left, by, bw1, bh))
        _place(self.stop_button, chrome, (left + bw1 + 10 * s, by, bw2, bh))
        sy = by + bh + 10 * s
        _place(self.status, chrome, (left, sy, right - left, 28 * s))
        card = (m + int(round(28 * s)), sy + 28 * s + 8 * s,
                w - m - int(round(28 * s)), h - m - int(round(28 * s)))
        draw_glass_panel(chrome, card, int(round(20 * s)), frost=150,
                         blur=int(round(20 * s)), shadow=False, sheen=40)
        pad = int(round(14 * s))
        _place(self.text, chrome, (card[0] + pad, card[1] + pad,
                                   card[2] - card[0] - 2 * pad,
                                   card[3] - card[1] - 2 * pad))
        self._chrome = chrome
        self._chrome_photo = ImageTk.PhotoImage(chrome)
        if self._bg_item is None:
            self._bg_item = self.bg.create_image(0, 0, anchor="nw",
                                                 image=self._chrome_photo)
        else:
            self.bg.itemconfigure(self._bg_item, image=self._chrome_photo)
        self._last_size = (w, h)

    def write(self, line):
        self.text.config(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")
        self.text.config(state="disabled")

    def begin(self):
        from . import mlpack

        self.cancel.clear()
        self.start_button.state(["disabled"])
        self.stop_button.config(state="normal")

        def work():
            try:
                manifest = mlpack.fetch_manifest()
                mlpack.install(manifest, progress=self.events.put,
                               cancel=self.cancel)
                self.events.put("Готово. Перезапустите программу, чтобы включить нейросеть.")
            except mlpack.Cancelled:
                self.events.put("Установка отменена.")
            except Exception as error:
                log.exception("Установка нейросети не удалась")
                self.events.put(f"Ошибка: {error}")

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.poll()

    def poll(self):
        try:
            while True:
                line = self.events.get_nowait()
                if line.startswith("Загрузка:"):
                    self.status.config(text=line)
                else:
                    self.write(line)
        except queue.Empty:
            pass
        if self.thread.is_alive():
            self.after(200, self.poll)
        else:
            self.stop_button.config(state="disabled")

    def close(self):
        if self.thread and self.thread.is_alive():
            if not messagebox.askyesno("Установка идёт",
                                       "Отменить установку?"):
                return
            self.cancel.set()
        self.destroy()


# ----------------------------------------------------------- сортировка

class SorterApp:
    """Окно сортировки: показывает фото по одному, кнопки - категории."""

    def __init__(self, root, folders, photos, cfg):
        self.root = root
        self.folders = folders
        self.queue = list(photos)
        self.cfg = cfg
        self.history = []   # (откуда, куда)
        self.image = None
        self.guesses = {}   # фото -> предполагаемая папка
        self.busy = True    # пока идёт подготовка, кнопки не действуют
        self.auto = False
        self.smart = False  # режим "авто по нейросети"
        self.job = None     # запланированное автоматическое действие
        self.poll_job = None
        self.resize_job = None
        self.worker = None
        self.reporter = None
        self.outcome = {}

        root.title(APP_TITLE)
        root.configure(bg=BASE)
        apply_window_style(root)
        self.scale = _fit_scale(root, 980, 790)
        s = self.scale
        root.geometry(f"{int(round(980 * s))}x{int(round(790 * s))}")
        root.minsize(int(round(900 * s)), int(round(520 * s)))
        self.bg_canvas = tk.Canvas(root, bg=BASE, highlightthickness=0, bd=0)
        self.bg_canvas.pack(fill="both", expand=True)

        self.status = GlassLabel(self.bg_canvas, "", font_size=16,
                                 heading=True, scale=s)
        self.view = PhotoView(self.bg_canvas, scale=s)
        self.cat_buttons = []
        for i, folder in enumerate(folders):
            label = f"{i + 1}. {folder.name}" if i < 9 else folder.name
            self.cat_buttons.append(GlassButton(
                self.bg_canvas, label, style="category", font_size=14,
                command=lambda f=folder: self.choose(f), focusable=False,
                scale=s))
        self.auto_button = GlassButton(
            self.bg_canvas, "Авто: выкл (A)", style="category", font_size=14,
            command=self.toggle_auto, focusable=False, scale=s)
        self.skip_button = GlassButton(
            self.bg_canvas, "Пропустить (пробел)", style="category",
            font_size=14, command=lambda: self.choose(None), focusable=False,
            scale=s)
        self.undo_button = GlassButton(
            self.bg_canvas, "Отменить (Backspace)", style="category",
            font_size=14, command=self.undo, focusable=False, scale=s)
        self.smart_button = GlassButton(
            self.bg_canvas, "Авто по нейросети (N)", style="category",
            font_size=14, command=self.toggle_smart, focusable=False, scale=s)

        self._chrome = None
        self._chrome_photo = None
        self._bg_item = None
        self._chrome_job = None
        self._last_size = (0, 0)

        self.bg_canvas.bind("<Configure>", self._on_configure)
        root.bind("<Key>", self.on_key)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # --- разметка и отрисовка

    def _on_configure(self, event):
        size = (event.width, event.height)
        if size == self._last_size:
            return
        if self._chrome_job is not None:
            try:
                self.bg_canvas.after_cancel(self._chrome_job)
            except tk.TclError:
                pass
        self._chrome_job = self.bg_canvas.after(25, self._rebuild_chrome)

    def _rebuild_chrome(self):
        self._chrome_job = None
        c = self.bg_canvas
        try:
            w, h = c.winfo_width(), c.winfo_height()
        except tk.TclError:
            return
        if w < 140 or h < 140:
            return
        s = self.scale
        chrome = aurora_background(w, h)
        m = int(round(16 * s))
        head_h = int(round(84 * s))
        # верхняя стеклянная панель со статусом
        draw_glass_panel(chrome, (m, m, w - m, m + head_h),
                         int(round(26 * s)), frost=170,
                         blur=int(round(24 * s)), sheen=58)
        draw_orb(chrome, m + 34 * s, m + head_h / 2, 16 * s)
        # нижняя панель с кнопками
        n = len(self.folders)
        cols = 4
        rows = (n + cols - 1) // cols + 1
        gap = int(round(10 * s))
        pad_x = int(round(14 * s))
        pad_y = int(round(14 * s))
        btn_h = int(round(42 * s))
        max_bar = int(round((h - m - head_h) * 0.46))
        bar_h = 2 * pad_y + rows * btn_h + (rows - 1) * gap
        if bar_h > max_bar and rows:
            btn_h = max(int(round(28 * s)),
                        int((max_bar - 2 * pad_y - (rows - 1) * gap) / rows))
            bar_h = 2 * pad_y + rows * btn_h + (rows - 1) * gap
        bar_y = h - m - bar_h
        draw_glass_panel(chrome, (m, bar_y, w - m, h - m),
                         int(round(26 * s)), frost=172,
                         blur=int(round(24 * s)), sheen=58)
        # центральная карточка с фото
        card = (m, m + head_h + int(round(12 * s)),
                w - m, bar_y - int(round(12 * s)))
        if card[3] - card[1] > int(round(90 * s)):
            draw_glass_panel(chrome, card, int(round(26 * s)), frost=138,
                             blur=int(round(28 * s)), sheen=42)
            pad = int(round(12 * s))
            _place(self.view, chrome, (card[0] + pad, card[1] + pad,
                                       card[2] - card[0] - 2 * pad,
                                       card[3] - card[1] - 2 * pad))
        # статус
        _place(self.status, chrome,
               (m + int(round(64 * s)), m + int(round(12 * s)),
                w - 2 * m - int(round(64 * s)) - int(round(20 * s)),
                head_h - int(round(24 * s))))
        # кнопки
        bw = max(40, (w - 2 * m - 2 * pad_x - (cols - 1) * gap) // cols)
        for i, button in enumerate(self.cat_buttons):
            r, col = divmod(i, cols)
            x = m + pad_x + col * (bw + gap)
            y = bar_y + pad_y + r * (btn_h + gap)
            _place(button, chrome, (x, y, bw, btn_h))
        control_row = (n + cols - 1) // cols
        controls = [self.auto_button, self.skip_button, self.undo_button,
                    self.smart_button]
        for col, button in enumerate(controls):
            x = m + pad_x + col * (bw + gap)
            y = bar_y + pad_y + control_row * (btn_h + gap)
            _place(button, chrome, (x, y, bw, btn_h))

        self._chrome = chrome
        self._chrome_photo = ImageTk.PhotoImage(chrome)
        if self._bg_item is None:
            self._bg_item = c.create_image(0, 0, anchor="nw",
                                           image=self._chrome_photo)
        else:
            c.itemconfigure(self._bg_item, image=self._chrome_photo)
        self._last_size = (w, h)
        self.redraw()

    # --- запуск

    def begin(self):
        """Сортировка по имени, затем распознавание нейросетью."""
        hints = core.load_hints(self.cfg.root_dir)
        if self.cfg.by_name:
            aliases = core.aliases_for(self.folders, hints)
            matches = [(p, core.detect(p, self.folders, aliases))
                       for p in self.queue]
            self.move_all("Сортировка по имени",
                          "По названию файла распознано фото",
                          [(p, f) for p, f in matches if f])
        if self.cfg.use_neural and neural_available() and self.queue:
            self.start_recognition(core.prompts_for(self.folders, hints))
        else:
            self.finish_loading()

    def move_all(self, title, question, matches):
        if matches and messagebox.askyesno(
                title, f"{question}: {len(matches)}. Переместить?"):
            for photo, folder in matches:
                if self.move(photo, folder):
                    self.queue.remove(photo)

    def start_recognition(self, prompts):
        self.reporter = QueueReporter()
        photos = list(self.queue)

        def work():
            try:
                self.outcome["result"] = recognition.recognize(
                    self.folders, photos, prompts, self.reporter)
            except Exception as error:
                log.exception("Ошибка распознавания")
                self.outcome["error"] = error

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self.poll()

    def poll(self):
        """Забирает сообщения рабочего потока (раз в 100 мс)."""
        try:
            while True:
                event = self.reporter.events.get_nowait()
                if event[0] == "progress":
                    self.status.config(text=event[1])
                else:
                    kind, title, text, done = event
                    (messagebox.showinfo if kind == "info"
                     else messagebox.showwarning)(title, text)
                    done.set()
        except queue.Empty:
            pass
        if self.worker.is_alive() or not self.reporter.events.empty():
            self.poll_job = self.root.after(100, self.poll)
            return
        self.poll_job = None
        if "error" in self.outcome:
            messagebox.showwarning(
                "Распознавание недоступно",
                f"Будет только ручная сортировка.\n\n{self.outcome['error']}")
        else:
            result = self.outcome.get("result")
            if result:
                self.guesses.update(result.guesses)
                self.move_all("Распознавание",
                              "Нейросеть уверенно распознала фото",
                              result.sure)
        self.finish_loading()

    def finish_loading(self):
        self.busy = False
        self.show()

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Идёт распознавание",
                                       "Выйти, не дожидаясь окончания?"):
                return
        self.root.destroy()

    # --- клавиши и кнопки

    def on_key(self, event):
        if self.busy:
            return
        if event.keysym in ("Return", "KP_Enter"):
            if self.queue and self.queue[0] in self.guesses:
                self.choose(self.guesses[self.queue[0]])
        elif is_key(event, 65, "a", ("Cyrillic_ef", "Cyrillic_EF")):
            self.toggle_auto()
        elif is_key(event, 78, "n", ("Cyrillic_te", "Cyrillic_TE")):
            self.toggle_smart()
        elif event.keysym == "space":
            self.choose(None)
        elif event.keysym == "BackSpace":
            self.undo()
        elif event.keysym == "Escape":
            self.on_close()
        elif event.char and event.char in "123456789":
            index = int(event.char) - 1
            if index < len(self.folders):
                self.choose(self.folders[index])

    # --- перенос файлов

    def move(self, photo, folder):
        target = core.free_path(folder, photo.name)
        try:
            shutil.move(str(photo), str(target))
        except OSError as error:
            log.warning("Не перенесён %s: %s", photo, error)
            messagebox.showerror("Не удалось переместить", str(error))
            return False
        self.history.append((photo, target))
        return True

    def apply(self, folder):
        """Переносит текущее фото в папку; None - пропустить."""
        if folder is not None and not self.move(self.queue[0], folder):
            return False
        self.queue.pop(0)
        self.show()
        return True

    def choose(self, folder):
        """Выбор пользователя. В режиме авто повторяется дальше."""
        if self.busy or not self.queue:
            return
        if self.smart:
            self.set_auto(False)  # пользователь взял управление на себя
        self.cancel_job()
        if not self.apply(folder):
            self.set_auto(False)
        elif self.auto:
            self.schedule(folder)

    # --- режимы авто

    def schedule(self, folder):
        if not self.queue:
            self.set_auto(False)
            return
        name = "Пропустить" if folder is None else folder.name
        self.auto_button.config(text=f"Стоп авто: {name}", prominent=True)
        self.job = self.root.after(self.cfg.auto_delay_ms, self.repeat, folder)

    def repeat(self, folder):
        self.job = None
        if self.apply(folder):
            self.schedule(folder)
        else:
            self.set_auto(False)

    def cancel_job(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None

    def set_auto(self, enabled):
        self.cancel_job()
        self.auto = enabled
        self.smart = False
        self.smart_button.config(text="Авто по нейросети (N)", prominent=False)
        self.auto_button.config(
            text="Авто: выберите кнопку" if enabled else "Авто: выкл (A)",
            prominent=False)

    def toggle_auto(self):
        if not self.busy and self.queue:
            self.set_auto(not self.auto)

    def toggle_smart(self):
        if self.busy or not self.queue:
            return
        if self.smart:
            self.set_auto(False)
            return
        if not any(photo in self.guesses for photo in self.queue):
            messagebox.showinfo(
                "Нет подсказок", "Нейросеть не предложила вариантов для "
                "оставшихся фото. Проверьте, что в папках есть примеры.")
            return
        self.set_auto(False)
        self.smart = True
        self.smart_button.config(text="Стоп (N)", prominent=True)
        self.job = self.root.after(self.cfg.auto_delay_ms, self.smart_step)

    def smart_step(self):
        self.job = None
        if not self.apply(self.guesses.get(self.queue[0])) or not self.queue:
            self.set_auto(False)
            return
        self.job = self.root.after(self.cfg.auto_delay_ms, self.smart_step)

    def undo(self):
        if self.busy:
            return
        self.set_auto(False)
        if not self.history:
            return
        source, target = self.history[-1]
        if source.exists():
            messagebox.showerror("Отмена", f"Файл уже существует:\n{source}")
            return
        try:
            shutil.move(str(target), str(source))
        except OSError as error:
            messagebox.showerror("Отмена", str(error))
            return
        self.history.pop()
        self.queue.insert(0, source)
        self.show()

    # --- показ фото

    def view_size(self):
        return self.view.inner_size()

    def redraw(self):
        self.resize_job = None
        if self.queue and not self.busy:
            self.show_image(self.queue[0])

    def show_image(self, photo):
        try:
            with Image.open(photo) as img:
                img = ImageOps.exif_transpose(img).convert("RGBA")
                pad = int(round(14 * self.scale))
                max_w, max_h = self.view.inner_size()
                img.thumbnail((max(40, max_w - 2 * pad),
                               max(40, max_h - 2 * pad)), Image.LANCZOS)
                img = rounded_photo(img, radius=16 * self.scale,
                                    shadow_pad=pad)
            self.image = img
            self.view.show(img, "")
        except Exception as error:
            self.image = None
            self.view.show(None, f"Не удалось открыть:\n{error}")

    def show(self):
        if not self.queue:
            self.status.config(text="Готово! Все фото просмотрены.")
            self.view.show(None, "")
            return
        photo = self.queue[0]
        text = f"{photo.name}  |  осталось: {len(self.queue)}"
        if photo in self.guesses:
            text += f"\nПохоже на: {self.guesses[photo].name}  (Enter - принять)"
        self.status.config(text=text)
        self.show_image(photo)


# ------------------------------------------------------------- запуск

def launch(root, cfg):
    """Открывает окно сортировки. Возвращает SorterApp или None."""
    folders = core.list_categories(cfg.root_dir)
    inbox = Path(cfg.inbox_dir) if cfg.inbox_dir else Path(cfg.root_dir)
    photos = core.get_photos(inbox)
    if not photos:
        messagebox.showinfo("Нет фото", f"В папке нет фото для сортировки:\n"
                            f"{inbox}")
        root.destroy()
        return None
    app = SorterApp(root, folders, photos, cfg)
    app.begin()
    return app


def run(root_dir=None, inbox_dir=None, no_neural=False):
    """Точка входа графического режима."""
    if sys.platform == "win32":
        try:  # чёткий текст на экранах с масштабированием
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    cfg = settings.Settings.load()
    if root_dir:
        cfg.root_dir = str(root_dir)
    if inbox_dir:
        cfg.inbox_dir = str(inbox_dir)
    if no_neural:
        cfg.use_neural = False

    root = tk.Tk()
    if root_dir and Path(root_dir).is_dir() and core.list_categories(root_dir):
        cfg.save()
        launch(root, cfg)
    else:
        StartFrame(root, cfg, lambda chosen: launch(root, chosen))
    root.mainloop()
