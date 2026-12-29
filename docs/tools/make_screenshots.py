"""Делает снимки окон для документации на учебных рисунках.

Запуск (Linux):  xvfb-run -a -s "-screen 0 1280x900x24" python docs/tools/make_screenshots.py
Снимки сохраняются в docs/img/.
"""
import os
import random
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageGrab

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
os.environ.setdefault("PHOTOSORTER_HOME", tempfile.mkdtemp())

from photosorter import core, gui, settings  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "img"
OUT.mkdir(exist_ok=True)


def scene(kind, seed):
    """Простые учебные рисунки: природа, здания, люди, прочее."""
    r = random.Random(seed)
    img = Image.new("RGB", (640, 420))
    d = ImageDraw.Draw(img)
    for y in range(420):
        shade = int(150 + 80 * y / 420)
        d.line([(0, y), (640, y)], fill=(shade - 60, shade - 20, 255 - y // 4))
    if kind == "Nature":
        d.ellipse((480, 40, 560, 120), fill=(255, 214, 64))
        d.polygon([(0, 420), (0, 280), (180, 170), (330, 300), (460, 200),
                   (640, 310), (640, 420)], fill=(52, 120, 70))
        for _ in range(7):
            x = r.randint(20, 600)
            d.rectangle((x, 330, x + 8, 370), fill=(90, 60, 30))
            d.polygon([(x - 26, 335), (x + 4, 270), (x + 34, 335)],
                      fill=(30, 100, 50))
    elif kind == "Buildings":
        d.rectangle((0, 340, 640, 420), fill=(90, 90, 96))
        x = 10
        while x < 620:
            w, h = r.randint(70, 120), r.randint(120, 290)
            c = r.choice([(176, 120, 96), (130, 140, 160), (200, 190, 170)])
            d.rectangle((x, 340 - h, x + w, 340), fill=c)
            for wy in range(340 - h + 14, 320, 34):
                for wx in range(x + 10, x + w - 16, 26):
                    d.rectangle((wx, wy, wx + 12, wy + 18), fill=(250, 235, 160))
            x += w + 8
    elif kind == "People":
        d.rectangle((0, 330, 640, 420), fill=(120, 150, 100))
        for i in range(3):
            cx = 160 + i * 160 + r.randint(-20, 20)
            col = r.choice([(200, 70, 70), (60, 90, 200), (230, 170, 40)])
            d.ellipse((cx - 28, 150, cx + 28, 206), fill=(240, 205, 170))
            d.rounded_rectangle((cx - 40, 210, cx + 40, 340), 18, fill=col)
            d.rectangle((cx - 30, 340, cx - 8, 400), fill=(50, 50, 70))
            d.rectangle((cx + 8, 340, cx + 30, 400), fill=(50, 50, 70))
    else:
        for _ in range(14):
            x, y = r.randint(0, 600), r.randint(0, 380)
            d.rectangle((x, y, x + r.randint(20, 120), y + r.randint(20, 90)),
                        fill=tuple(r.randint(40, 230) for _ in range(3)))
    return img


def build(tmp):
    root = Path(tmp) / "Фото"
    for kind in ("Buildings", "Nature", "People", "Other"):
        (root / kind).mkdir(parents=True)
        for i in range(8):
            scene(kind, hash((kind, i)) % 10_000).save(root / kind / f"{i}.jpg")
    inbox = Path(tmp) / "Новые"
    inbox.mkdir()
    for i, kind in enumerate(("Nature", "Buildings", "People", "Nature", "Other")):
        scene(kind, 900 + i).save(inbox / f"IMG_{4100 + i}.jpg")
    return root, inbox


def grab(window, name):
    window.update_idletasks()
    window.update()
    time.sleep(0.4)
    window.update()
    x, y = window.winfo_rootx(), window.winfo_rooty()
    w, h = window.winfo_width(), window.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h),
                   xdisplay=os.environ["DISPLAY"]).save(OUT / name)
    print("снимок", name, (w, h))


def main():
    tmp = tempfile.mkdtemp()
    root_dir, inbox = build(tmp)

    # 1. стартовое окно
    root = tk.Tk()
    root.geometry("+0+0")
    cfg = settings.Settings(root_dir=str(root_dir), inbox_dir=str(inbox),
                            use_neural=False)
    gui.StartFrame(root, cfg, lambda c: None)
    grab(root, "start.png")
    root.destroy()

    # 2. окно сортировки с подсказкой нейросети и режимом авто
    root = tk.Tk()
    root.geometry("+0+0")
    cfg.by_name = False
    folders = core.list_categories(root_dir)
    app = gui.SorterApp(root, folders, core.get_photos(inbox), cfg)
    app.guesses = {p: folders[1] for p in app.queue}
    app.busy = False
    app.show()
    grab(root, "sorter.png")
    app.auto = True
    app.auto_button.config(text="Стоп авто: Nature")
    grab(root, "sorter_auto.png")
    root.destroy()

    # 3. окно дообучения
    root = tk.Tk()
    root.withdraw()
    win = gui.TrainWindow(root, str(root_dir))
    win.geometry("+0+0")
    for line in ("Видеокарта: NVIDIA GeForce RTX 5070", "Загрузка фото...",
                 "  Buildings: 120", "  Nature: 134", "  People: 98",
                 "Для обучения: 280, отложено для проверки: 72",
                 "Эпоха 1/15: потеря 1.213, точность на проверке 71.0%, 21 с",
                 "Эпоха 2/15: потеря 0.842, точность на проверке 86.1%, 20 с",
                 "Эпоха 3/15: потеря 0.611, точность на проверке 91.7%, 20 с"):
        win.write(line)
    grab(win, "train.png")
    win.destroy()
    root.destroy()


main()
