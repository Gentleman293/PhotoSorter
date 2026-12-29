"""Дообучение нейросети DINOv2 на ваших папках-категориях.

Что делает:
1. Подстраивает последние слои готовой сети под ваши категории. Картинки
   при этом немного меняются (обрезка, зеркало, яркость), чтобы сеть не
   заучивала конкретные файлы.
2. Откладывает 20% фото и не обучает на них. Почти одинаковые картинки
   (копии, серии кадров) всегда попадают в одну часть.
3. На отложенных фото подбирает порог уверенности для авто-переноса.
4. Сохраняет результат в файл; распознавание использует его автоматически.

Требуются torch и transformers (установка: pip install photosorter[ml]).
"""
import logging
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn

from . import settings
from .core import get_photos, list_categories, pad_square

logger = logging.getLogger(__name__)

BACKBONE = "facebook/dinov2-base"  # должна быть модель семейства DINOv2
IMAGE_SIZE = 224
LOAD_SIZE = 256        # фото хранятся в памяти в таком размере
UNFREEZE_BLOCKS = 4    # сколько последних блоков сети обучается
EPOCHS = 15
BATCH_SIZE = 32        # если не хватает видеопамяти - уменьшите до 16
HEAD_LR = 1e-3         # скорость обучения новой части
BACKBONE_LR = 2e-5     # скорость подстройки готовых слоёв (мелкая)
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
PATIENCE = 4           # столько эпох без улучшения - остановка
MIN_PER_CLASS = 10     # меньше фото в папке - категория не обучается
MAX_PER_CLASS = 600    # больше не берём
DUP_SIMILARITY = 0.93  # такие фото считаются почти одинаковыми
FOLDS = 5              # отложенная часть = 1 из 5 (20%)
TARGET_ERROR = 0.03    # допустимая доля ошибок при авто-переносе
MIN_CONFIDENCE = 0.6
THREADS = 4            # потоки для подготовки картинок
SEED = 0

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------- картинки ----------

def prepare(img):
    """Любая картинка -> квадрат LOAD_SIZE x LOAD_SIZE."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    return pad_square(img).resize((LOAD_SIZE, LOAD_SIZE), Image.BICUBIC)


def to_tensor(img):
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    data = (np.asarray(img, dtype=np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(data.transpose(2, 0, 1).copy())


def augment(img, rng):
    """Случайная обрезка, зеркало и небольшие изменения цвета."""
    side = img.width
    scale = rng.uniform(0.5, 1.0)
    ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
    w = min(side, max(8, round(side * math.sqrt(scale * ratio))))
    h = min(side, max(8, round(side * math.sqrt(scale / ratio))))
    left, top = rng.randint(0, side - w), rng.randint(0, side - h)
    img = img.crop((left, top, left + w, top + h))
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast,
                     ImageEnhance.Color):
        img = enhancer(img).enhance(rng.uniform(0.8, 1.2))
    return to_tensor(img)


# ---------- модель ----------

def make_backbone(name, pretrained):
    from transformers import AutoConfig, AutoModel

    if pretrained:
        return AutoModel.from_pretrained(name)
    return AutoModel.from_config(AutoConfig.from_pretrained(name))


class Classifier(nn.Module):
    def __init__(self, classes, backbone_name=BACKBONE, pretrained=True):
        super().__init__()
        self.classes = list(classes)
        self.backbone = make_backbone(backbone_name, pretrained)
        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.2),
                                  nn.Linear(2 * hidden, len(self.classes)))

    def features(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.features(x))


def autocast(device):
    return torch.autocast(device_type=device, dtype=torch.bfloat16,
                          enabled=device == "cuda")


@torch.no_grad()
def extract(model, squares, device):
    """Признаки без обучения (нужны, чтобы найти почти одинаковые фото)."""
    model.eval()
    out = []
    for start in range(0, len(squares), 64):
        x = torch.stack([to_tensor(i) for i in squares[start:start + 64]])
        with autocast(device):
            out.append(model.features(x.to(device)).float().cpu().numpy())
    feats = np.concatenate(out)
    return feats / np.linalg.norm(feats, axis=1, keepdims=True)


@torch.no_grad()
def predict_logits(model, squares, device):
    """Ответы сети; усредняются обычная и зеркальная картинка."""
    model.eval()
    out = []
    for start in range(0, len(squares), 64):
        x = torch.stack([to_tensor(i) for i in squares[start:start + 64]])
        x = x.to(device)
        with autocast(device):
            logits = (model(x).float() + model(torch.flip(x, dims=[3])).float()) / 2
        out.append(logits.cpu().numpy())
    if not out:
        return np.zeros((0, len(model.classes)), dtype=np.float32)
    return np.concatenate(out)


def softmax(z):
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def load_saved(path=None, device="cpu"):
    """Загружает сохранённую модель. Возвращает (модель, данные файла)."""
    path = path or settings.model_file()
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Classifier(data["classes"], data["backbone"], pretrained=False)
    model.load_state_dict(data["state"])
    return model.to(device).eval(), data


def predict(model, data, images, device):
    """Вероятности для списка картинок PIL: массив (картинки, классы)."""
    squares = [prepare(i) for i in images]
    return softmax(predict_logits(model, squares, device)
                   / data["temperature"])


# ---------- подготовка данных ----------

def split_validation(feats, y, classes):
    """Маска отложенных фото. Копии всегда вместе."""
    rng = np.random.default_rng(SEED)
    val = np.zeros(len(y), dtype=bool)
    for label in range(classes):
        index = np.flatnonzero(y == label)
        close = feats[index] @ feats[index].T >= DUP_SIMILARITY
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
        if count >= FOLDS:
            val[index] = rng.permutation(count)[group] % FOLDS == 0
        else:  # слишком мало разных картинок - откладываем просто 20%
            take = rng.permutation(len(index))[:max(1, len(index) // FOLDS)]
            val[index[take]] = True
    return val


def pick_threshold(confidence, correct):
    """Самый низкий порог уверенности с долей ошибок не выше нормы."""
    threshold, share, errors = float("inf"), 0.0, 0.0
    for value in np.unique(confidence)[::-1]:
        if value < MIN_CONFIDENCE:
            break
        chosen = confidence >= value
        rate = 1 - correct[chosen].mean()
        if rate > TARGET_ERROR and chosen.sum() >= 20:
            break
        if rate <= TARGET_ERROR:
            threshold, share, errors = float(value), float(chosen.mean()), float(rate)
    return threshold, share, errors


def fit_temperature(logits, y):
    """Масштаб, при котором уверенность сети ближе к реальной точности."""
    best, best_loss = 1.0, None
    for value in np.linspace(0.5, 5.0, 46):
        p = softmax(logits / value)
        loss = -np.log(p[np.arange(len(y)), y] + 1e-9).mean()
        if best_loss is None or loss < best_loss:
            best, best_loss = float(value), loss
    return best


# ---------- обучение ----------

class _Never:
    @staticmethod
    def is_set():
        return False


def train_model(root, model_path=None, log=print, stop=None):
    """Дообучает модель на подпапках root. Возвращает путь к файлу модели
    или None, если обучение не состоялось.

    log - функция для сообщений; stop - threading.Event для остановки
    (сохраняется лучший результат на тот момент).
    """
    model_path = Path(model_path) if model_path else settings.model_file()
    stop = stop or _Never()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log("ВНИМАНИЕ: видеокарта не найдена, обучение на процессоре будет "
            "очень долгим. Проверьте установку PyTorch с поддержкой CUDA.")
    else:
        log(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    sources = [(f, get_photos(f)) for f in list_categories(root)]
    sources = [(f, p) for f, p in sources if len(p) >= MIN_PER_CLASS]
    if len(sources) < 2:
        log(f"Нужно хотя бы две папки по {MIN_PER_CLASS} фото в {root}")
        return None
    names = [f.name for f, _ in sources]

    log("Загрузка фото...")
    squares, labels = [], []
    for label, (folder, photos) in enumerate(sources):
        photos = random.sample(photos, min(len(photos), MAX_PER_CLASS))
        loaded = 0
        for photo in photos:
            if stop.is_set():
                log("Остановлено.")
                return None
            try:
                with Image.open(photo) as img:
                    squares.append(prepare(img))
                labels.append(label)
                loaded += 1
            except Exception:
                pass  # повреждённый файл
        log(f"  {folder.name}: {loaded}")
    y = np.array(labels)
    classes = len(names)

    log("Загрузка нейросети (в первый раз скачивается)...")
    model = Classifier(names, BACKBONE, pretrained=True).to(device)
    feats = extract(model, squares, device)
    val = split_validation(feats, y, classes)
    train_idx, val_idx = np.flatnonzero(~val), np.flatnonzero(val)
    log(f"Для обучения: {len(train_idx)}, отложено для проверки: {len(val_idx)}")

    for p in model.backbone.parameters():
        p.requires_grad = False
    for block in model.backbone.encoder.layer[-UNFREEZE_BLOCKS:]:
        for p in block.parameters():
            p.requires_grad = True
    for p in model.backbone.layernorm.parameters():
        p.requires_grad = True
    back = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": model.head.parameters(), "lr": HEAD_LR},
         {"params": back, "lr": BACKBONE_LR}], weight_decay=WEIGHT_DECAY)
    base_lrs = [HEAD_LR, BACKBONE_LR]

    counts = np.bincount(y[train_idx], minlength=classes).clip(min=1)
    weights = torch.tensor(len(train_idx) / (classes * counts),
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights,
                                    label_smoothing=LABEL_SMOOTHING)

    per_epoch = math.ceil(len(train_idx) / BATCH_SIZE)
    total, warmup = EPOCHS * per_epoch, per_epoch
    step = 0
    rng = random.Random(SEED)
    pool = ThreadPoolExecutor(max_workers=THREADS)
    best_state, best_score, waiting = None, None, 0
    val_squares = [squares[i] for i in val_idx]

    try:
        for epoch in range(1, EPOCHS + 1):
            if stop.is_set():
                log("Остановлено пользователем.")
                break
            started = time.time()
            model.train()
            order = rng.sample(list(train_idx), len(train_idx))
            running = 0.0
            for start in range(0, len(order), BATCH_SIZE):
                if stop.is_set():
                    break
                batch = order[start:start + BATCH_SIZE]
                if len(batch) < 2:
                    continue
                factor = (step / warmup if step < warmup else 0.5 * (
                    1 + math.cos(math.pi * (step - warmup)
                                 / max(1, total - warmup))))
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * factor
                seeds = [rng.getrandbits(32) for _ in batch]
                x = torch.stack(list(pool.map(
                    lambda pair: augment(squares[pair[0]],
                                         random.Random(pair[1])),
                    zip(batch, seeds)))).to(device)
                target = torch.tensor(y[batch], device=device)
                with autocast(device):
                    logits = model(x)
                loss = criterion(logits.float(), target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(model.head.parameters()) + back, 1.0)
                optimizer.step()
                running += loss.item() * len(batch)
                step += 1
            else:
                logits = predict_logits(model, val_squares, device)
                correct = logits.argmax(axis=1) == y[val_idx]
                p = softmax(logits)
                val_loss = float(-np.log(
                    p[np.arange(len(val_idx)), y[val_idx]] + 1e-9).mean())
                score = (float(correct.mean()), -val_loss)
                log(f"Эпоха {epoch}/{EPOCHS}: потеря {running / len(order):.3f}"
                    f", точность на проверке {correct.mean():.1%}, "
                    f"{time.time() - started:.0f} с")
                if best_score is None or score > best_score:
                    best_score, waiting = score, 0
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                else:
                    waiting += 1
                    if waiting >= PATIENCE:
                        log("Улучшений нет, останавливаюсь.")
                        break
                continue
            log("Остановлено пользователем.")
            break
    finally:
        pool.shutdown()

    if best_state is None:
        log("Ни одной эпохи не завершено, модель не сохранена.")
        return None
    model.load_state_dict(best_state)
    logits = predict_logits(model, val_squares, device)
    truth = y[val_idx]
    temperature = fit_temperature(logits, truth)
    probs = softmax(logits / temperature)
    correct = probs.argmax(axis=1) == truth
    threshold, share, errors = pick_threshold(probs.max(axis=1), correct)

    log("Итог на отложенных фото (модель их не видела):")
    log(f"  Точность: {correct.mean():.1%} "
        f"({int(correct.sum())} из {len(truth)})")
    for label, name in enumerate(names):
        mask = truth == label
        if mask.any():
            log(f"  {name}: {correct[mask].mean():.0%} "
                f"({int(mask.sum())} фото)")
    if share:
        log(f"  Порог авто-переноса {threshold:.2f}: подходит около "
            f"{share:.0%} фото, ошибок среди них около {errors:.1%}")
    else:
        log("  Надёжный порог не найден: авто-перенос работать не будет, "
            "только подсказки.")
    log("  (отложенных фото немного, поэтому цифры приблизительные)")

    torch.save({"classes": names, "backbone": BACKBONE,
                "state": best_state, "temperature": temperature,
                "threshold": threshold, "accuracy": float(correct.mean()),
                "share": share, "errors": errors,
                "val_size": int(len(truth))}, model_path)
    log(f"Модель сохранена: {model_path}")
    return model_path
