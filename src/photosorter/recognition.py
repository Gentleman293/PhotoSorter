"""Распознавание категории фото: признаки двух нейросетей и классификатор.

Модуль не зависит от интерфейса: о ходе работы сообщает через Reporter.
Библиотеки torch и transformers подключаются только при необходимости.
"""
import hashlib
import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import settings
from .core import get_photos, normalize, pad_square

log = logging.getLogger(__name__)

# Описания для нейросети: доли текста, из которых выбирается лучшая
TEXT_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)

# Настройки распознавания
CLIP_MODEL = "openai/clip-vit-large-patch14"
DINO_MODEL = "facebook/dinov2-base"  # вторая нейросеть; None - отключить
TTA_FLIP = True      # смотреть ещё и на зеркальное отражение (точнее, дольше)
TTA_PAD = True       # смотреть ещё и на всю картинку целиком, без обрезки
MIN_EXAMPLES = 5     # меньше примеров в папке - категория не распознаётся
MAX_EXAMPLES = 200   # больше не берём, чтобы не ждать долго
TARGET_ERROR = 0.03  # допустимая доля ошибок при авто-переносе (3%)
MIN_CONFIDENCE = 0.6  # ниже этой уверенности никогда не переносим сами
FOLDS = 4            # на сколько частей делим примеры для проверки
DUP_SIMILARITY = 0.93  # такие фото считаются почти одинаковыми
REGS = (0.001, 0.01, 0.1)       # силы регуляризации, из них выбирается лучшая
KNN_WEIGHTS = (0.0, 0.2, 0.4)   # доли сравнения с похожими примерами
KNN_SHARPNESS = 40
BATCH_SIZE = 8       # фото за один проход; если не хватает памяти - уменьшите
SAVE_EVERY = 10      # как часто сохранять кэш (в пакетах)
MODEL_COUNT = 2 if DINO_MODEL else 1
SIGNATURE = f"{CLIP_MODEL}|{DINO_MODEL}|{TTA_FLIP}|{TTA_PAD}|v2"


class Reporter:
    """Куда распознавание сообщает о ходе работы. Методы можно переопределить."""

    def progress(self, text):
        log.info(text)

    def info(self, title, text):
        log.info("%s: %s", title, text)

    def warn(self, title, text):
        log.warning("%s: %s", title, text)


@dataclass
class Result:
    guesses: dict = field(default_factory=dict)  # фото -> папка (подсказка)
    sure: list = field(default_factory=list)     # [(фото, папка)] - уверенно


def load_embedder():
    """Возвращает функцию: список картинок -> массив векторов признаков.

    Вектор состоит из признаков CLIP и DINOv2, каждый усреднён по нескольким
    видам картинки (обрезка/целиком, оригинал/зеркало).
    """
    import torch
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        CLIPImageProcessor,
        CLIPVisionModelWithProjection,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoders = []

    clip_processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
    clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL)
    clip = clip.to(device).eval()

    def clip_encode(images):
        inputs = clip_processor(images=images, return_tensors="pt").to(device)
        return clip(**inputs).image_embeds

    encoders.append(clip_encode)

    if DINO_MODEL:
        dino_processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
        dino = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()

        def dino_encode(images):
            inputs = dino_processor(images=images,
                                    return_tensors="pt").to(device)
            hidden = dino(**inputs).last_hidden_state
            parts = [hidden[:, 0], hidden[:, 1:].mean(dim=1)]
            return torch.cat([x / x.norm(dim=-1, keepdim=True)
                              for x in parts], dim=1)

        encoders.append(dino_encode)

    def embed(images):
        views = [images]
        if TTA_PAD:
            views.append([pad_square(i) for i in images])
        if TTA_FLIP:
            views += [[ImageOps.mirror(i) for i in v] for v in views]
        parts = []
        with torch.inference_mode():
            for encode in encoders:
                total = sum(encode(v) / encode(v).norm(dim=-1, keepdim=True)
                            for v in views)
                parts.append(total / total.norm(dim=-1, keepdim=True))
        vector = torch.cat(parts, dim=1) / math.sqrt(len(parts))
        return vector.cpu().numpy()

    return embed


def softmax_rows(z):
    import numpy as np

    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def load_text_vectors(prompts):
    """{папка: вектор описания}. prompts: {папка: [фразы]}."""
    if not prompts:
        return {}
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)
    model = CLIPTextModelWithProjection.from_pretrained(CLIP_MODEL).eval()
    result = {}
    for folder, phrases in prompts.items():
        inputs = tokenizer(phrases, padding=True, truncation=True,
                           return_tensors="pt")
        with torch.inference_mode():
            vectors = model(**inputs).text_embeds
        vectors = vectors / vectors.norm(dim=-1, keepdim=True)
        mean = vectors.mean(dim=0)
        result[folder] = (mean / mean.norm()).tolist()
    return result


class Embeddings:
    """Векторы фото с кэшем. Модель загружается, только если есть новые фото."""

    def __init__(self, progress, path):
        self.progress = progress
        self.path = Path(path)
        self.model = None
        self.cache = {}
        self.unsaved = 0
        try:
            data = np.load(self.path, allow_pickle=False)
            if str(data["signature"]) == SIGNATURE:
                self.cache = dict(zip(data["keys"].tolist(), data["vectors"]))
        except (OSError, ValueError, KeyError):
            pass  # нет кэша или он от другой версии - начинаем заново

    def save(self):
        temp = self.path.with_name(self.path.stem + "_tmp.npz")
        try:
            np.savez(temp, signature=np.array(SIGNATURE),
                     keys=np.array(list(self.cache)),
                     vectors=np.array(list(self.cache.values())))
            temp.replace(self.path)
        except OSError:
            pass  # без кэша программа тоже работает
        self.unsaved = 0

    def get(self, photos, title):
        """{фото: вектор}. Повреждённые файлы пропускаются."""
        result, new = {}, []
        for number, photo in enumerate(photos, 1):
            self.progress(f"{title}: проверка {number} из {len(photos)}")
            try:
                key = hashlib.sha1(photo.read_bytes()).hexdigest()
            except OSError:
                continue
            if key in self.cache:
                result[photo] = self.cache[key].astype(np.float32)
            else:
                new.append((photo, key))

        if new and self.model is None:
            self.progress("Загрузка нейросетей... (в первый раз это долго)")
            self.model = load_embedder()

        for start in range(0, len(new), BATCH_SIZE):
            self.progress(f"{title}: обработано {start} из {len(new)} новых")
            images, batch = [], []
            for photo, key in new[start:start + BATCH_SIZE]:
                try:
                    with Image.open(photo) as img:
                        images.append(
                            ImageOps.exif_transpose(img).convert("RGB"))
                    batch.append((photo, key))
                except Exception:
                    pass  # не удалось открыть
            if not images:
                continue
            for (photo, key), vector in zip(batch, self.model(images)):
                self.cache[key] = np.asarray(vector, dtype=np.float16)
                result[photo] = self.cache[key].astype(np.float32)
            self.unsaved += 1
            if self.unsaved >= SAVE_EVERY:
                self.save()
        if self.unsaved:
            self.save()
        return result


def train(X, y, classes, reg=0.001):
    """Логистическая регрессия. Возвращает функцию: векторы -> вероятности."""
    mean = X.mean(axis=0)
    scale = np.sqrt(((X - mean) ** 2).sum(axis=1).mean()) or 1.0

    def prepare(data):
        data = (data - mean) / scale
        return np.hstack([data, np.ones((len(data), 1))])

    A = prepare(X)
    target = np.eye(classes)[y]
    # Маленькие папки получают больший вес, чтобы их не заглушали большие.
    counts = np.maximum(np.bincount(y, minlength=classes), 1)
    weight = (len(y) / (classes * counts))[y]
    W = np.zeros((A.shape[1], classes))
    for _ in range(1000):
        error = (softmax_rows(A @ W) - target) * weight[:, None]
        W -= 0.5 * (A.T @ error / len(y) + reg * W)
    return lambda data: softmax_rows(prepare(data) @ W)


def similarity(vector, vectors):
    """Среднее сходство с тремя самыми похожими примерами."""
    return float(np.sort(vectors @ vector)[-3:].mean())


def knn_probs(Xl, yl, Xt, classes):
    """Вероятности по сходству с тремя ближайшими примерами каждой папки."""
    sims = np.full((len(Xt), classes), -1.0)
    for label in range(classes):
        member = Xl[yl == label]
        if len(member):
            top = np.sort(Xt @ member.T, axis=1)[:, -3:]
            sims[:, label] = top.mean(axis=1)
    return softmax_rows(KNN_SHARPNESS * sims)


def text_probs(X, text):
    """Вероятности по совпадению с текстовыми описаниями (часть CLIP)."""
    scale = 100 * math.sqrt(MODEL_COUNT)
    return softmax_rows(scale * X[:, :text.shape[1]] @ text.T)


def components(Xl, yl, Xt, classes, text, reg):
    parts = {"learned": train(Xl, yl, classes, reg)(Xt),
             "knn": knn_probs(Xl, yl, Xt, classes)}
    if text is not None:
        parts["text"] = text_probs(Xt, text)
    return parts


def mix(parts, w_knn, w_text):
    result = (1 - w_knn - w_text) * parts["learned"] + w_knn * parts["knn"]
    if w_text:
        result = result + w_text * parts["text"]
    return result


def log_loss(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-9).mean())


def make_folds(X, y, classes):
    """Части для проверки. Почти одинаковые фото всегда попадают в одну часть,
    иначе проверка подсматривала бы ответ у копий."""
    rng = np.random.default_rng(0)
    fold = np.zeros(len(y), dtype=int)
    duplicates = 0
    for label in range(classes):
        index = np.flatnonzero(y == label)
        sub = X[index]
        close = sub @ sub.T >= DUP_SIMILARITY
        group = -np.ones(len(index), dtype=int)
        count = 0
        for start in range(len(index)):
            if group[start] >= 0:
                continue
            group[start] = count
            stack = [start]
            while stack:
                node = stack.pop()
                for other in np.flatnonzero(close[node] & (group < 0)):
                    group[other] = count
                    stack.append(other)
            count += 1
        duplicates += len(index) - count
        if count >= FOLDS:
            fold[index] = rng.permutation(count)[group] % FOLDS
        else:  # слишком мало разных картинок - делим как есть
            fold[index[rng.permutation(len(index))]] = (
                np.arange(len(index)) % FOLDS)
    return fold, duplicates


def calibrate(X, y, classes, text=None):
    """Перекрёстная проверка: выбирает настройки и пороги, считает ошибки."""
    fold, duplicates = make_folds(X, y, classes)

    own = np.zeros(len(y))
    for part in range(FOLDS):
        test, learn = fold == part, fold != part
        for i in np.flatnonzero(test):
            own[i] = similarity(X[i], X[learn & (y == y[i])])

    # 1. Сила регуляризации с наименьшей ошибкой на проверке.
    best = None
    for reg in REGS:
        parts = {}
        for part in range(FOLDS):
            test, learn = fold == part, fold != part
            got = components(X[learn], y[learn], X[test], classes, text, reg)
            for name, value in got.items():
                parts.setdefault(name, np.zeros((len(y), classes)))[
                    test] = value
        loss = log_loss(parts["learned"], y)
        if best is None or loss < best[0]:
            best = (loss, reg, parts)
    _, reg, parts = best

    # 2. Доли сравнения с примерами и текста; при равенстве - проще.
    w_knn, w_text, lowest = 0.0, 0.0, None
    for k in KNN_WEIGHTS:
        for t in (TEXT_WEIGHTS if text is not None else (0.0,)):
            if k + t > 0.8:
                continue
            loss = log_loss(mix(parts, k, t), y)
            if lowest is None or loss < lowest - 1e-4:
                w_knn, w_text, lowest = k, t, loss
    probs = mix(parts, w_knn, w_text)
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == y

    # 3. Порог сходства: не проходят только самые непохожие 2% примеров.
    floor = float(np.percentile(own, 2))

    # 4. Самый низкий порог уверенности, при котором ошибок не больше нормы.
    threshold, share, errors = float("inf"), 0.0, 0.0
    for value in np.unique(confidence)[::-1]:
        if value < MIN_CONFIDENCE:
            break
        chosen = (confidence >= value) & (own >= floor)
        if not chosen.any():
            continue
        rate = 1 - correct[chosen].mean()
        if rate > TARGET_ERROR and chosen.sum() >= 20:
            break  # дальше ошибок только больше
        if rate <= TARGET_ERROR:
            threshold, share, errors = value, chosen.mean(), rate
    return {"reg": reg, "w_knn": w_knn, "w_text": w_text,
            "threshold": float(threshold), "floor": floor,
            "accuracy": float(correct.mean()), "duplicates": duplicates,
            "share": float(share), "errors": float(errors)}


def recognize_finetuned(folders, queue, reporter, model_path):
    """Подсказки от дообученной модели. None - модель не подходит."""
    try:
        import torch

        from . import finetune

        device = "cuda" if torch.cuda.is_available() else "cpu"
        reporter.progress("Загрузка дообученной модели...")
        model, data = finetune.load_saved(model_path, device)
    except Exception as error:
        log.exception("Дообученная модель не загружена")
        reporter.warn("Дообученная модель",
                      "Не удалось загрузить, работает обычное распознавание.\n\n"
                      f"{error}")
        return None

    by_name = {normalize(f.name): f for f in folders}
    if {normalize(n) for n in data["classes"]} != set(by_name):
        reporter.info("Дообученная модель",
                      "Список папок изменился после обучения. Дообучите модель "
                      "заново. Пока работает обычное распознавание.")
        return None
    classes = [by_name[normalize(n)] for n in data["classes"]]

    result = Result()
    queue = list(queue)
    try:
        for start in range(0, len(queue), 32):
            reporter.progress(f"Распознаю фото: {start} из {len(queue)}")
            images, batch = [], []
            for photo in queue[start:start + 32]:
                try:
                    with Image.open(photo) as img:
                        images.append(
                            ImageOps.exif_transpose(img).convert("RGB"))
                    batch.append(photo)
                except Exception:
                    pass  # не удалось открыть
            if not images:
                continue
            for photo, row in zip(batch, finetune.predict(
                    model, data, images, device)):
                label = int(row.argmax())
                result.guesses[photo] = classes[label]
                if row[label] >= data["threshold"]:
                    result.sure.append((photo, classes[label]))
    except Exception as error:
        log.exception("Ошибка дообученной модели")
        reporter.warn("Дообученная модель",
                      "Ошибка при распознавании, работает обычное "
                      f"распознавание.\n\n{error}")
        return None

    report = (f"Дообученная модель: точность на проверке "
              f"{data['accuracy']:.0%} ({data['val_size']} фото)\n")
    if data["share"]:
        report += (f"Переносить без вас можно около {data['share']:.0%} фото, "
                   f"ошибок среди них около {data['errors']:.1%}")
    else:
        report += "Надёжный порог не найден: будут только подсказки."
    reporter.info("Проверка распознавания", report)
    return result


def recognize_features(folders, queue, prompts, reporter, cache_path):
    """Находит подсказки для фото из очереди, выделяет уверенные."""
    result = Result()
    samples = {f: get_photos(f) for f in folders}
    samples = {f: p for f, p in samples.items() if len(p) >= MIN_EXAMPLES}
    if not samples:
        reporter.info(
            "Мало примеров",
            f"Нужно хотя бы {MIN_EXAMPLES} фото в папке категории. "
            "Отсортируйте часть вручную и запустите программу снова.")
        return result

    embeddings = Embeddings(reporter.progress, cache_path)
    try:
        examples = {}
        for folder, photos in samples.items():
            chosen = random.sample(photos, min(len(photos), MAX_EXAMPLES))
            vectors = list(embeddings.get(chosen, folder.name).values())
            if len(vectors) >= MIN_EXAMPLES:
                examples[folder] = vectors
        queue_vectors = embeddings.get(queue, "Новые фото")
    except Exception as error:
        log.exception("Не удалось получить признаки")
        reporter.warn("Распознавание недоступно",
                      f"Будет только ручная сортировка.\n\n{error}")
        return result

    if len(examples) < 2:
        reporter.info(
            "Мало примеров",
            f"Для обучения нужны хотя бы две папки по {MIN_EXAMPLES} фото.")
        return result
    if not queue_vectors:
        return result

    reporter.progress("Обучение и проверка на примерах (это долго)...")
    names = list(examples)
    X = np.array([v for f in names for v in examples[f]])
    y = np.array([i for i, f in enumerate(names) for _ in examples[f]])
    try:
        described = load_text_vectors(
            {f: prompts[f] for f in folders if f in (prompts or {})})
    except Exception:
        log.exception("Текстовые описания недоступны")
        described = {}  # без описаний распознавание тоже работает
    text = None
    if all(f in described for f in names):
        text = np.array([described[f] for f in names])
    stats = calibrate(X, y, len(names), text)

    report = (f"Примеров: {len(y)} (почти одинаковых: {stats['duplicates']}, "
              "при проверке они учтены)\n"
              f"Точность на проверке: {stats['accuracy']:.0%}\n"
              f"Доля текстовых описаний: {stats['w_text']:.0%}, "
              f"сравнения с примерами: {stats['w_knn']:.0%}\n")
    if stats["share"]:
        report += (f"Переносить без вас можно около {stats['share']:.0%} фото, "
                   f"ошибок среди них около {stats['errors']:.1%}")
    else:
        report += ("Надёжный порог не найден: будут только подсказки. "
                   "Добавьте примеров.")
    reporter.info("Проверка распознавания", report)

    Q = np.array(list(queue_vectors.values()))
    parts = components(X, y, Q, len(names), text, stats["reg"])
    probs = mix(parts, stats["w_knn"], stats["w_text"])
    # Папки без примеров: по описанию даём только подсказку.
    others = list(described)
    by_text = None
    if others:
        by_text = text_probs(Q, np.array([described[f] for f in others]))

    for number, (photo, row) in enumerate(zip(queue_vectors, probs)):
        if by_text is not None:
            best = int(by_text[number].argmax())
            if others[best] not in names and by_text[number][best] > 0.5:
                result.guesses[photo] = others[best]
                continue
        label = int(row.argmax())
        folder = names[label]
        result.guesses[photo] = folder
        if (row[label] >= stats["threshold"]
                and similarity(Q[number], X[y == label]) >= stats["floor"]):
            result.sure.append((photo, folder))
    return result


def recognize(folders, queue, prompts, reporter, cache_path=None,
              model_path=None, use_finetuned=True):
    """Главная функция. folders - категории, queue - фото для сортировки,
    prompts - {папка: [описания]}. Возвращает Result."""
    cache_path = Path(cache_path) if cache_path else settings.cache_file()
    model_path = Path(model_path) if model_path else settings.model_file()
    if use_finetuned and model_path.exists():
        result = recognize_finetuned(folders, queue, reporter, model_path)
        if result is not None:
            return result
    return recognize_features(folders, queue, prompts, reporter, cache_path)
