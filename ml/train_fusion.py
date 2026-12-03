"""Обучает слияние «текст + звёзды» на слепом тесте и честно сравнивает три варианта:
  1) только текст, 2) только звёзды, 3) текст + звёзды.
Запуск: python -m ml.train_fusion
Честность: оценка идёт кросс-валидацией (каждый отзыв оценивается моделью, которая его НЕ видела).
Результат: таблица в консоли и ml/fusion_model.json (если слияние даёт выигрыш - оставьте файл, иначе удалите)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml.fusion import CLASSES, make_features, save_model
from ml.stars_vs_text import load_blind

REPEATS = 5          # сколько раз повторить кросс-валидацию с разным перемешиванием
FOLDS = 5


def cv_predict(X, y, seed):
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000)
    return cross_val_predict(clf, X, y, cv=skf)


def main(P=None) -> None:
    df = load_blind().reset_index(drop=True)
    y = df["label_manual"].to_numpy()
    if min(pd.Series(y).value_counts().get(c, 0) for c in CLASSES) < FOLDS:
        raise SystemExit("В каком-то классе меньше 5 размеченных отзывов - разметьте больше")
    print(f"Отзывов в слепом тесте: {len(df)}; классы: {pd.Series(y).value_counts().to_dict()}")

    if P is None:
        from ml.sentiment import predict_proba_batch
        P = predict_proba_batch(df["text"].tolist())
    stars = df["rating"].tolist()

    X_text_only = np.log(np.clip(P, 1e-6, 1))                 # 3 числа от текста
    X_stars_only = make_features(np.full_like(P, 1 / 3), stars)[:, 3:]   # только one-hot звёзд
    X_both = make_features(P, stars)                          # текст + звёзды

    text_pred = np.array([CLASSES[k] for k in P.argmax(axis=1)])   # модель как есть, без обучения
    results = {"только текст (модель как есть)": [(accuracy_score(y, text_pred),
                                                    f1_score(y, text_pred, average="macro"))] * REPEATS}
    both_preds = []
    for name, X in (("только звёзды", X_stars_only), ("текст + звёзды", X_both)):
        res = []
        for seed in range(REPEATS):
            pred = cv_predict(X, y, seed)
            res.append((accuracy_score(y, pred), f1_score(y, pred, average="macro")))
            if name == "текст + звёзды":
                both_preds.append(pred)
        results[name] = res

    print(f"\n{'Вариант':34} {'Accuracy':>16} {'F1-macro':>16}")
    for name, res in results.items():
        a, f = np.array(res).T
        if name.startswith("только текст"):          # модель не обучается, разброса нет
            print(f"{name:34} {a.mean():8.3f}   {'':8} {f.mean():8.3f}")
        else:
            print(f"{name:34} {a.mean():8.3f} ± {a.std():.3f} {f.mean():8.3f} ± {f.std():.3f}")

    fused = both_preds[0]
    fixed = int(((text_pred != y) & (fused == y)).sum())
    broken = int(((text_pred == y) & (fused != y)).sum())
    print(f"\nПо сравнению с «только текст»: исправлено ошибок {fixed}, испорчено верных {broken} "
          f"(чистый выигрыш {fixed - broken} отзывов из {len(y)})")
    print("\nМатрица ошибок «текст + звёзды» (строки - ручная разметка, столбцы - прогноз):")
    print(pd.DataFrame(confusion_matrix(y, fused, labels=CLASSES), index=CLASSES, columns=CLASSES))

    final = LogisticRegression(C=1.0, max_iter=2000).fit(X_both, y)     # финальная модель на всех данных
    save_model(final)
    gain = np.mean([a for a, _ in results["текст + звёзды"]]) - results["только текст (модель как есть)"][0][0]
    print(f"\nСохранено: ml/fusion_model.json. Выигрыш по Accuracy: {100 * gain:+.1f} п.п.")
    print("Если выигрыш около нуля или отрицательный - удалите ml/fusion_model.json, бот вернётся к работе по тексту.")


if __name__ == "__main__":
    main()
