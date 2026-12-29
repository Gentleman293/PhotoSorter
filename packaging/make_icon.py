"""Рисует значок приложения: python packaging/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 512
here = Path(__file__).parent

img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((16, 16, SIZE - 16, SIZE - 16), radius=96, fill=(38, 99, 235))
# рамка фото
d.rounded_rectangle((96, 120, 416, 360), radius=24, fill=(255, 255, 255))
d.rectangle((120, 144, 392, 336), fill=(186, 219, 255))
d.polygon([(120, 336), (220, 220), (290, 300), (340, 250), (392, 336)],
          fill=(34, 139, 80))
d.ellipse((318, 160, 366, 208), fill=(255, 196, 40))
# стрелки сортировки
d.polygon([(150, 400), (256, 460), (362, 400), (330, 400), (256, 440),
           (182, 400)], fill=(255, 255, 255))
img.save(here / "icon.png")
img.save(here / "icon.ico", sizes=[(256, 256), (128, 128), (64, 64),
                                   (48, 48), (32, 32), (16, 16)])
print("Готово:", here / "icon.ico")
