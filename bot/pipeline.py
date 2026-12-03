"""Связка бота с ML-модулем Марии: один прогон модели -> результаты по каждому отзыву
и общий отчёт (темы, частые фразы, расхождения звёзд и текста)."""
import logging

from ml import analytics as ml_analytics   # модуль Марии (не путать с bot.analytics)
from ml.fusion import fuse, load_fusion
from ml.sentiment import predict_proba_batch, probs_to_preds

log = logging.getLogger(__name__)


def run_analysis(texts, ratings):
    """texts - отзывы, ratings - звёзды (1..5 или None) или None, если их в файле нет.

    Возвращает (items, ml_result):
      items: [(текст, итоговый класс, уверенность, оценка, класс по тексту)]
      ml_result: словарь из ml.analytics.analyze (или None, если расчёт не удался)
    Итоговый класс учитывает звёзды, если обучена модель слияния (ml/fusion_model.json);
    иначе совпадает с классом по тексту.
    """
    probs = predict_proba_batch(texts)
    text_preds = probs_to_preds(probs)
    final = text_preds
    fusion = load_fusion() if ratings is not None else None
    if fusion:
        final = probs_to_preds(fuse(probs, ratings, fusion))

    items = [
        (t, f[0], float(f[1]), ratings[i] if ratings is not None else None, tp[0])
        for i, (t, f, tp) in enumerate(zip(texts, final, text_preds))
    ]

    try:
        ml_result = ml_analytics.analyze(texts, ratings=ratings)
    except Exception:
        log.exception("Не удалось посчитать отчёт ml.analytics")
        ml_result = None
    return items, ml_result
