"""Рисует схемы для документации: python docs/tools/make_diagrams.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "img"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_small, f_bold = ImageFont.truetype(FONT, 17), ImageFont.truetype(BOLD, 18)
INK, LINE = (30, 30, 30), (60, 60, 60)


def box(d, xy, title, text="", fill=(255, 255, 255), dashed=False):
    x1, y1, x2, y2 = xy
    d.rectangle(xy, fill=fill, outline=LINE, width=2)
    if dashed:  # необязательный компонент - белые просветы по краю
        for x in range(x1, x2, 14):
            d.line([(x + 7, y1), (x + 13, y1)], fill=fill, width=2)
            d.line([(x + 7, y2), (x + 13, y2)], fill=fill, width=2)
    d.text(((x1 + x2) / 2, y1 + 24), title, font=f_bold, fill=INK, anchor="mm")
    for i, line in enumerate(text.split("\n")):
        d.text(((x1 + x2) / 2, y1 + 54 + i * 22), line, font=f_small,
               fill=INK, anchor="mm")


def arrow(d, a, b):
    d.line([a, b], fill=LINE, width=2)
    (x1, y1), (x2, y2) = a, b
    if abs(x2 - x1) >= abs(y2 - y1):
        s = 1 if x2 > x1 else -1
        d.polygon([(x2, y2), (x2 - 11 * s, y2 - 6), (x2 - 11 * s, y2 + 6)], fill=LINE)
    else:
        s = 1 if y2 > y1 else -1
        d.polygon([(x2, y2), (x2 - 6, y2 - 11 * s), (x2 + 6, y2 - 11 * s)], fill=LINE)


# ---- структура модулей
img = Image.new("RGB", (1100, 640), "white")
d = ImageDraw.Draw(img)
box(d, (40, 30, 520, 130), "__main__.py", "командная строка:\n--root, --inbox, --train", (232, 240, 254))
box(d, (580, 30, 1060, 130), "gui.py", "окна tkinter: старт, сортировка,\nдообучение, потоки", (232, 240, 254))
box(d, (40, 250, 340, 350), "settings.py", "настройки, пути, журнал", (255, 244, 214))
box(d, (400, 250, 700, 350), "core.py", "категории, поиск фото,\nперенос, подсказки", (255, 244, 214))
box(d, (760, 250, 1060, 350), "recognition.py", "признаки, классификатор,\nпороги, Reporter", (226, 244, 230))
box(d, (760, 450, 1060, 550), "finetune.py", "дообучение DINOv2\n(необязательно)", (226, 244, 230), dashed=True)
box(d, (400, 450, 700, 550), "Pillow, numpy", "работа с картинками\nи вычисления", (240, 240, 240))
box(d, (40, 450, 340, 550), "Файловая система", "категории, фото, кэш,\nнастройки, модель", (240, 240, 240))
arrow(d, (300, 130), (300, 250)); arrow(d, (820, 130), (600, 250))
arrow(d, (820, 130), (900, 250)); arrow(d, (820, 130), (190, 250))
arrow(d, (910, 350), (910, 450)); arrow(d, (800, 350), (600, 450))
arrow(d, (550, 350), (550, 450)); arrow(d, (190, 350), (190, 450))
arrow(d, (520, 80), (580, 80))
arrow(d, (760, 300), (700, 300))
d.text((550, 600), "Стрелка - «использует» (показаны основные связи); пунктир - необязательный модуль.",
       font=f_small, fill=INK, anchor="mm")
img.save(OUT / "structure.png")

# ---- алгоритм распознавания
steps = [
    ("1. Примеры", "фото из папок\n(от 5 штук)"),
    ("2. Признаки", "CLIP + DINOv2,\n4 вида фото, кэш"),
    ("3. Проверка", "перекрёстная проверка\nбез копий"),
    ("4. Настройка", "регуляризация, доли,\nпорог ошибок 3%"),
    ("5. Обучение", "на всех примерах"),
    ("6. Подсказки", "категория для\nкаждого нового фото"),
    ("7. Уверенные", "перенос после\nвопроса"),
    ("8. Остальные", "вручную или\nавто по подсказке"),
]
img = Image.new("RGB", (1100, 420), "white")
d = ImageDraw.Draw(img)
for i, (title, text) in enumerate(steps):
    col, row = i % 4, i // 4
    x = 30 + col * 265
    y = 40 + row * 190
    box(d, (x, y, x + 235, y + 120), title, text,
        (232, 240, 254) if row == 0 else (226, 244, 230))
    if col < 3:
        arrow(d, (x + 235, y + 60), (x + 265, y + 60))
d.line([(30 + 3 * 265 + 117, 160), (30 + 3 * 265 + 117, 175), (147, 175), (147, 215)], fill=LINE, width=2)
arrow(d, (147, 215), (147, 230))
img.save(OUT / "pipeline.png")
print("схемы готовы")
