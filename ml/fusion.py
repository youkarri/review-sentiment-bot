"""Слияние вероятностей модели по тексту со звёздами.
Идея: логистическая регрессия смотрит на log-вероятности модели (3 числа) и на звёзды (one-hot, 5 чисел)
и сама решает, кому верить: тексту или звёздам. Обучается на отзывах, размеченных ПО ТЕКСТУ вручную.
Файл обученной модели: ml/fusion_model.json (маленький, хранится в git). Нет файла - бот работает только по тексту."""
import json
from pathlib import Path

import numpy as np

CLASSES = ["negative", "neutral", "positive"]       # порядок столбцов во ВСЕХ массивах проекта
MODEL_PATH = Path(__file__).with_name("fusion_model.json")
_cache = {}


def clean_stars(x):
    """Приводит оценку к целому 1..5 или None (None, пустая строка, '4,5' -> 4 или 5, '5/5' и т.п.)."""
    if x is None:
        return None
    try:
        v = float(str(x).replace(",", ".").split("/")[0].strip())
    except ValueError:
        return None
    if v != v:                                      # NaN
        return None
    v = int(round(v))
    return v if 1 <= v <= 5 else None


def star_class(stars):
    """Класс «по звёздам»: 1-2 негатив, 3 нейтрал, 4-5 позитив (None, если звёзд нет)."""
    s = clean_stars(stars)
    if s is None:
        return None
    return "negative" if s <= 2 else "neutral" if s == 3 else "positive"


def make_features(probs, stars):
    """probs: (n,3) вероятности по тексту; stars: список оценок -> матрица (n, 3+5)."""
    P = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    onehot = np.zeros((len(P), 5))
    for i, s in enumerate(stars):
        s = clean_stars(s)
        if s is not None:
            onehot[i, s - 1] = 1.0
    return np.hstack([np.log(P), onehot])


def save_model(clf, path=MODEL_PATH) -> None:
    assert list(clf.classes_) == CLASSES, f"неожиданный порядок классов: {clf.classes_}"
    data = {"classes": CLASSES, "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    _cache.clear()


def load_fusion(path=MODEL_PATH):
    """Возвращает словарь с весами или None, если слияние не обучено."""
    key = str(path)
    if key not in _cache:
        p = Path(path)
        _cache[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return _cache[key]


def fuse(probs, stars, model):
    """Итоговые вероятности (n,3). Строки без звёзд остаются как есть (только текст)."""
    probs = np.asarray(probs, dtype=float)
    if model is None or stars is None:
        return probs
    X = make_features(probs, stars)
    z = X @ np.asarray(model["coef"]).T + np.asarray(model["intercept"])
    z -= z.max(axis=1, keepdims=True)
    out = np.exp(z)
    out /= out.sum(axis=1, keepdims=True)
    has_stars = np.array([clean_stars(s) is not None for s in stars])
    return np.where(has_stars[:, None], out, probs)
