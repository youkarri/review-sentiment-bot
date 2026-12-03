"""Насколько звёзды соответствуют тональности ТЕКСТА.
  python -m ml.stars_vs_text          - по слепому тесту (ручная разметка по тексту), модель не нужна
  python -m ml.stars_vs_text --full   - дополнительно по всему датасету, где «эталон по тексту» - модель
Результат: таблицы в консоли, data/stars_vs_text.csv, data/stars_vs_text.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from ml.fusion import CLASSES, star_class

PATH_LABELS = "data/test_to_label.csv"     # text, label_manual (заполнено вручную, БЕЗ звёзд)
PATH_STARS = "data/test_stars.csv"         # text, rating, label_auto
VALID = set(CLASSES)


def load_blind() -> pd.DataFrame:
    lab = pd.read_csv(PATH_LABELS).dropna(subset=["text", "label_manual"])
    lab["label_manual"] = lab["label_manual"].astype(str).str.strip().str.lower()
    lab = lab[lab["label_manual"].isin(VALID)]
    stars = pd.read_csv(PATH_STARS).drop_duplicates("text")[["text", "rating"]]
    df = lab.merge(stars, on="text", how="inner")
    df["star_class"] = df["rating"].map(star_class)
    return df.dropna(subset=["star_class"])


def agreement(df: pd.DataFrame, truth: str, title: str):
    """Печатает совпадение звёзд с «эталоном по тексту». Возвращает таблицу «звёзды x класс текста, %»."""
    n = len(df)
    acc = (df["star_class"] == df[truth]).mean()
    kappa = cohen_kappa_score(df[truth], df["star_class"])
    print(f"\n=== {title} (отзывов: {n}) ===")
    print(f"Звёзды совпали с классом текста: {100 * acc:.1f}%")
    print(f"Коэффициент Каппа Коэна: {kappa:.2f}  (0 - случайно, 0.6-0.8 - хорошее, >0.8 - почти полное согласие)")

    counts = pd.crosstab(df["rating"].astype(int), df[truth]).reindex(columns=CLASSES, fill_value=0)
    pct = (counts.div(counts.sum(axis=1), axis=0) * 100).round(1)
    table = pct.copy()
    table.insert(0, "отзывов", counts.sum(axis=1))
    table.index.name, table.columns.name = "звёзды", None
    print("\nКакой процент отзывов с N звёздами на самом деле негативный / нейтральный / позитивный:")
    print(table.to_string())
    print("\nСовпадение с классом «по звёздам» в разрезе оценки:")
    for r, g in df.groupby(df["rating"].astype(int)):
        print(f"  {r}★: {100 * (g['star_class'] == g[truth]).mean():.1f}%  ({len(g)} отзывов)")
    return table, pct


def heatmap(pct: pd.DataFrame, path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(3), ["негатив", "нейтрал", "позитив"])
    ax.set_yticks(range(len(pct)), [f"{i}★" for i in pct.index])
    for (i, j), v in np.ndenumerate(pct.values):
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 55 else "black")
    ax.set_xlabel("Класс текста")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def full_dataset() -> None:
    from scipy.stats import spearmanr
    from ml.sentiment import predict_proba_batch
    df = pd.read_csv("data/labeled.csv").dropna(subset=["text", "rating"])
    P = predict_proba_batch(df["text"].tolist())
    df["pred"] = [CLASSES[k] for k in P.argmax(axis=1)]
    df["score"] = P[:, 2] - P[:, 0]                       # от -1 (негатив) до +1 (позитив)
    df["star_class"] = df["rating"].map(star_class)
    agreement(df, "pred", "ВЕСЬ ДАТАСЕТ (эталон - предсказание модели, это приближение)")
    rho = spearmanr(df["rating"], df["score"]).correlation
    print(f"\nКорреляция Спирмена между звёздами и «оценкой тональности текста» p(позитив)-p(негатив): {rho:.2f}")
    print("Средняя оценка тональности по звёздам:")
    print(df.groupby(df["rating"].astype(int))["score"].mean().round(2).to_string())


def main() -> None:
    if not (Path(PATH_LABELS).exists() and Path(PATH_STARS).exists()):
        raise SystemExit("Нет data/test_to_label.csv или data/test_stars.csv - сначала python -m ml.split_dataset")
    df = load_blind()
    if len(df) < 30:
        raise SystemExit(f"Размечено вручную только {len(df)} отзывов - заполните колонку label_manual в data/test_to_label.csv")
    table, pct = agreement(df, "label_manual", "СЛЕПОЙ ТЕСТ (эталон - ручная разметка по тексту)")
    table.to_csv("data/stars_vs_text.csv")
    heatmap(pct, "data/stars_vs_text.png", "Звёзды и реальный класс текста")
    print("\nТаблица: data/stars_vs_text.csv, картинка: data/stars_vs_text.png")
    if "--full" in sys.argv:
        full_dataset()


if __name__ == "__main__":
    main()
