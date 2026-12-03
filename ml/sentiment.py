"""Модель тональности. predict(text, stars=None) -> (класс, уверенность).
Без звёзд работает только по тексту (как раньше). Со звёздами - использует слияние из ml/fusion.py,
если обучен ml/fusion_model.json."""
from pathlib import Path

import numpy as np

from ml.fusion import CLASSES, clean_stars, fuse, load_fusion
from ml.preprocess import clean_text

BASE_MODEL = "seara/rubert-tiny2-russian-sentiment"
FT_DIR = Path(__file__).with_name("model_ft")          # сюда сохраняет ml/train.py
MODEL_NAME = str(FT_DIR) if FT_DIR.exists() else BASE_MODEL   # дообученная модель, если есть
MAX_LEN = 256
LABEL_RU = {"positive": "позитивный", "neutral": "нейтральный", "negative": "негативный"}
_FALLBACK = {0: "neutral", 1: "positive", 2: "negative"}

_tokenizer = _model = _order = None


def _label(model, idx: int) -> str:
    name = model.config.id2label.get(idx, "")
    return name if name in LABEL_RU else _FALLBACK[idx]


def _load():
    global _tokenizer, _model, _order
    if _model is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
        names = [_label(_model, i) for i in range(_model.config.num_labels)]
        _order = [names.index(c) for c in CLASSES]       # столбцы -> порядок CLASSES
    return _tokenizer, _model, _order


def predict_proba_batch(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Вероятности (n,3) в порядке CLASSES = negative, neutral, positive. Только по тексту."""
    import torch
    tok, model, order = _load()
    cleaned = [clean_text(t) for t in texts]
    out = np.full((len(cleaned), 3), 1 / 3)               # пустой текст -> равномерно
    for i in range(0, len(cleaned), batch_size):
        chunk = cleaned[i:i + batch_size]
        idx = [k for k, c in enumerate(chunk) if c]
        if not idx:
            continue
        enc = tok([chunk[k] for k in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN)
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits, dim=-1).numpy()[:, order]
        for row, k in zip(probs, idx):
            out[i + k] = row
    return out


def probs_to_preds(probs) -> list[tuple[str, float]]:
    probs = np.asarray(probs)
    res = []
    for row in probs:
        if np.allclose(row, 1 / 3):                       # пустой текст и нет звёзд
            res.append(("neutral", 0.0))
        else:
            k = int(row.argmax())
            res.append((CLASSES[k], round(float(row[k]), 4)))
    return res


def predict_batch(texts: list[str], stars=None, batch_size: int = 32) -> list[tuple[str, float]]:
    """stars - список оценок той же длины (или None). Для отзывов без оценки подставьте None."""
    probs = predict_proba_batch(texts, batch_size)
    if stars is not None:
        probs = fuse(probs, stars, load_fusion())
    return probs_to_preds(probs)


def predict(text: str, stars=None) -> tuple[str, float]:
    """Возвращает (класс, уверенность), например ("negative", 0.94). stars - необязательно (1..5)."""
    return predict_batch([text], None if stars is None else [stars])[0]
