"""Графический интерфейс на tkinter: стартовое окно и окно сортировки."""
import importlib.util
import logging
import queue
import shutil
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from . import __version__, core, recognition, settings

log = logging.getLogger(__name__)

APP_TITLE = "Сортировщик фото"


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

class StartFrame(ttk.Frame):
    """Выбор папок и режимов перед началом сортировки."""

    def __init__(self, root, cfg, on_start):
        super().__init__(root, padding=16)
        self.root, self.cfg, self.on_start = root, cfg, on_start
        root.title(APP_TITLE)
        root.geometry("640x360")
        self.pack(fill="both", expand=True)
        self.columnconfigure(1, weight=1)

        self.root_var = tk.StringVar(value=cfg.root_dir)
        self.inbox_var = tk.StringVar(value=cfg.inbox_dir)
        self.name_var = tk.BooleanVar(value=cfg.by_name)
        self.neural = neural_available()
        self.neural_var = tk.BooleanVar(value=cfg.use_neural and self.neural)
        self.delay_var = tk.StringVar(value=str(cfg.auto_delay_ms))

        ttk.Label(self, text="Папка с категориями:").grid(
            row=0, column=0, sticky="w", pady=4)
        ttk.Entry(self, textvariable=self.root_var).grid(
            row=0, column=1, sticky="ew", padx=6)
        ttk.Button(self, text="Обзор...", command=self.browse_root).grid(
            row=0, column=2)
        ttk.Label(self, text="Каждая подпапка - одна категория.",
                  foreground="gray").grid(row=1, column=1, sticky="w")

        ttk.Label(self, text="Папка с фото для сортировки:").grid(
            row=2, column=0, sticky="w", pady=(10, 4))
        ttk.Entry(self, textvariable=self.inbox_var).grid(
            row=2, column=1, sticky="ew", padx=6)
        ttk.Button(self, text="Обзор...", command=self.browse_inbox).grid(
            row=2, column=2)
        ttk.Label(self, text="Если пусто - фото лежат прямо в папке с "
                  "категориями.", foreground="gray").grid(
            row=3, column=1, sticky="w")

        ttk.Checkbutton(self, text="Сначала сортировать по названию файла",
                        variable=self.name_var).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(12, 0))
        box = ttk.Checkbutton(self, text="Использовать нейросеть",
                              variable=self.neural_var)
        box.grid(row=5, column=0, columnspan=2, sticky="w")
        if not self.neural:
            box.state(["disabled"])
            ttk.Label(self, text="Нейросеть не установлена: "
                      "нажмите «Установить нейросеть»",
                      foreground="gray").grid(row=5, column=1, columnspan=2,
                                              sticky="e")
        row = ttk.Frame(self)
        row.grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(row, text="Пауза в режиме авто, мс:").pack(side="left")
        ttk.Entry(row, textvariable=self.delay_var, width=7).pack(
            side="left", padx=6)

        buttons = ttk.Frame(self)
        buttons.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(22, 0))
        ttk.Button(buttons, text="Начать", command=self.start).pack(
            side="left")
        self.train_button = ttk.Button(
            buttons, text="Дообучить модель...", command=self.train)
        self.train_button.pack(side="left", padx=8)
        if not self.neural:
            self.train_button.state(["disabled"])
        self.ml_button = ttk.Button(buttons, text="Установить нейросеть",
                                    command=self.install_ml)
        self.ml_button.pack(side="left", padx=8)
        if self.neural:
            self.ml_button.state(["disabled"])
        ttk.Button(buttons, text="О программе", command=self.about).pack(
            side="right")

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
        self.geometry("720x420")
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.thread = None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.begin_button = ttk.Button(top, text="Начать обучение",
                                       command=self.begin)
        self.begin_button.pack(side="left")
        self.stop_button = ttk.Button(top, text="Остановить",
                                      command=self.stop.set, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Label(top, text="Нужна видеокарта NVIDIA; на процессоре "
                  "очень долго.", foreground="gray").pack(side="left")

        self.text = tk.Text(self, height=18, wrap="word", state="disabled")
        self.text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.close)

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
        self.geometry("640x400")
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.thread = None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.start_button = ttk.Button(top, text="Установить", command=self.begin)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(top, text="Отменить",
                                      command=self.cancel.set, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.status = ttk.Label(top, text="")
        self.status.pack(side="left", padx=8)
        ttk.Label(self, foreground="gray", wraplength=600, text=(
            "Загрузится около 3,5 ГБ, на диске с профилем нужно около 14 ГБ свободно "
            "и интернет. Драйвер видеокарты NVIDIA должен быть установлен отдельно.")
        ).pack(fill="x", padx=8)
        self.text = tk.Text(self, height=12, wrap="word", state="disabled")
        self.text.pack(fill="both", expand=True, padx=8, pady=8)
        self.protocol("WM_DELETE_WINDOW", self.close)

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
                mlpack.install(manifest, progress=self.events.put, cancel=self.cancel)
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
            if not messagebox.askyesno("Установка идёт", "Отменить установку?"):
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
        root.geometry("960x760")
        root.minsize(900, 520)

        self.status = tk.Label(root, font=("Segoe UI", 11))
        self.status.pack(pady=5)

        buttons = tk.Frame(root)
        buttons.pack(side="bottom", pady=10)
        for i, folder in enumerate(folders):
            label = f"{i + 1}. {folder.name}" if i < 9 else folder.name
            tk.Button(buttons, text=label, width=22,
                      command=lambda f=folder: self.choose(f)
                      ).grid(row=i // 4, column=i % 4, padx=3, pady=3)
        row = (len(folders) + 3) // 4
        self.auto_button = tk.Button(buttons, text="Авто: выкл (A)", width=22,
                                     command=self.toggle_auto)
        self.auto_button.grid(row=row, column=0, pady=8)
        tk.Button(buttons, text="Пропустить (пробел)", width=22,
                  command=lambda: self.choose(None)
                  ).grid(row=row, column=1, pady=8)
        tk.Button(buttons, text="Отменить (Backspace)", width=22,
                  command=self.undo).grid(row=row, column=2, pady=8)
        self.smart_button = tk.Button(
            buttons, text="Авто по нейросети (N)", width=22,
            command=self.toggle_smart)
        self.smart_button.grid(row=row, column=3, pady=8)

        self.view_area = tk.Frame(root)
        self.view_area.pack(fill="both", expand=True)
        self.view_area.pack_propagate(False)
        self.view = tk.Label(self.view_area)
        self.view.place(relx=0.5, rely=0.5, anchor="center")
        self.view_area.bind("<Configure>", self.on_resize)

        root.bind("<Key>", self.on_key)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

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
        self.auto_button.config(text=f"Стоп авто: {name}")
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
        self.smart_button.config(text="Авто по нейросети (N)")
        self.auto_button.config(
            text="Авто: выберите кнопку" if enabled else "Авто: выкл (A)")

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
        self.smart_button.config(text="Стоп (N)")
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
        width, height = self.view_area.winfo_width(), self.view_area.winfo_height()
        if width < 60 or height < 60:
            return 850, 520
        return width - 10, height - 10

    def on_resize(self, _event):
        if self.busy or not self.queue:
            return
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(150, self.redraw)

    def redraw(self):
        self.resize_job = None
        if self.queue and not self.busy:
            self.show_image(self.queue[0])

    def show_image(self, photo):
        try:
            with Image.open(photo) as img:
                img = ImageOps.exif_transpose(img).convert("RGBA")
                img.thumbnail(self.view_size())
                self.image = ImageTk.PhotoImage(img)
            self.view.config(image=self.image, text="")
        except Exception as error:
            self.view.config(image="", text=f"Не удалось открыть:\n{error}")

    def show(self):
        if not self.queue:
            self.status.config(text="Готово! Все фото просмотрены.")
            self.view.config(image="", text="")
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
