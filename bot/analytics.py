"""Аналитика по отзывам: отчёт, диаграммы, CSV-выгрузки.

Отзыв - кортеж (текст, итоговый класс, уверенность, оценка или None, класс по тексту).
Режимы просмотра: all - все, confident - уверенные, low - неуверенные.
"""
import csv
import io
import statistics
from collections import Counter

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from bot.config import CONFIDENCE_THRESHOLD

ORDER = ("positive", "neutral", "negative")
SCORE = {"negative": -1, "neutral": 0, "positive": 1}
COLORS = {"positive": "#4caf50", "neutral": "#9e9e9e", "negative": "#e53935"}
MODES = {"all": "Все", "confident": "Уверенные", "low": "Неуверенные"}
MODE_FULL = {"all": "все отзывы", "confident": "только уверенные", "low": "только неуверенные"}


def filter_items(items, mode, threshold=CONFIDENCE_THRESHOLD):
    if mode == "confident":
        return [i for i in items if i[2] >= threshold]
    if mode == "low":
        return [i for i in items if i[2] < threshold]
    return list(items)


def build_report(items, mode, label_ru, title="", threshold=CONFIDENCE_THRESHOLD):
    """Текстовый отчёт: количество, соотношение, статистика, корреляция."""
    lines = []
    if title:
        lines.append(title)
    lines.append(f"Режим: {MODE_FULL[mode]}")

    total = len(items)
    if total:
        conf_n = sum(1 for i in items if i[2] >= threshold)
        low_n = total - conf_n
        lines.append(
            f"Всего отзывов: {total} (уверенных: {conf_n}, {conf_n / total:.0%}; "
            f"неуверенных: {low_n}, {low_n / total:.0%})"
        )
        lines.append(f"Порог уверенности: {threshold:.0%}")

    sel = filter_items(items, mode, threshold)
    if not sel:
        return "\n".join(lines + ["", "В этом режиме отзывов нет."])
    n = len(sel)

    lines += ["", f"В выборке: {n}", "", "Соотношение:"]
    counts = Counter(i[1] for i in sel)
    for label in ORDER:
        c = counts.get(label, 0)
        lines.append(f"  {label_ru.get(label, label)}: {c} ({c / n:.0%})")

    confs = [i[2] for i in sel]
    lengths = [len(i[0]) for i in sel]
    lines += [
        "",
        "Статистика:",
        f"  уверенность модели: средняя {statistics.mean(confs):.0%}, "
        f"медиана {statistics.median(confs):.0%}",
        f"  длина отзыва: в среднем {statistics.mean(lengths):.0f} симв.",
    ]
    rated = {l: [i[3] for i in sel if i[1] == l and i[3] is not None] for l in ORDER}
    if any(rated.values()):
        parts = [f"{label_ru.get(l, l)} {statistics.mean(v):.1f}" for l, v in rated.items() if v]
        lines.append("  средняя оценка: " + ", ".join(parts))

    # корреляцию считаем по классу, определённому только по тексту:
    # итоговый класс может учитывать звёзды, и тогда корреляция была бы завышена
    pairs = [(i[3], SCORE.get(i[4], 0)) for i in sel if i[3] is not None]
    if len(pairs) >= 3:
        xs, ys = zip(*pairs)
        name = "оценка и тональность по тексту"
    else:
        xs, ys = lengths, [SCORE.get(i[4], 0) for i in sel]
        name = "длина отзыва и тональность по тексту"
    try:
        corr = f"{statistics.correlation(xs, ys):+.2f}"
    except statistics.StatisticsError:
        corr = "не определена (нет разброса данных)"
    lines += ["", f"Корреляция ({name}): {corr}"]
    return "\n".join(lines)


def make_chart(items, mode, label_ru, threshold=CONFIDENCE_THRESHOLD) -> bytes:
    """PNG: слева распределение тональности, справа гистограмма уверенности."""
    sel = filter_items(items, mode, threshold)
    fig = Figure(figsize=(10, 4.2), dpi=110)
    ax1, ax2 = fig.subplots(1, 2)

    if not sel:
        ax1.axis("off")
        ax2.axis("off")
        fig.text(0.5, 0.5, "В этом режиме отзывов нет", ha="center", va="center", fontsize=16)
    else:
        n = len(sel)
        counts = Counter(i[1] for i in sel)
        vals = [counts.get(l, 0) for l in ORDER]
        bars = ax1.bar(
            [label_ru.get(l, l) for l in ORDER], vals, color=[COLORS[l] for l in ORDER]
        )
        for bar, v in zip(bars, vals):
            ax1.annotate(
                f"{v} ({v / n:.0%})",
                (bar.get_x() + bar.get_width() / 2, v),
                ha="center", va="bottom", fontsize=9,
                xytext=(0, 3), textcoords="offset points",
            )
        ax1.set_title("Тональность отзывов")
        ax1.set_ylabel("Количество отзывов")
        ax1.set_ylim(0, max(vals) * 1.2 + 1)

        ax2.hist([i[2] for i in sel], bins=[0.3 + 0.05 * k for k in range(15)], color="#5c6bc0")
        ax2.axvline(threshold, color="red", linestyle="--", label=f"порог {threshold:.0%}")
        ax2.set_title("Уверенность модели")
        ax2.set_xlabel("Уверенность")
        ax2.set_ylabel("Количество отзывов")
        ax2.legend()
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(f"Режим: {MODE_FULL[mode]}")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def make_csv(items, label_ru, threshold=CONFIDENCE_THRESHOLD, for_review=False) -> bytes:
    """CSV для Excel (разделитель ';', кодировка UTF-8 с BOM).

    for_review=True: добавляется пустой столбец «ваша_метка» для ручной разметки.
    """
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    header = ["отзыв", "оценка", "тональность", "по тексту", "уверенность", "уверенный"]
    if for_review:
        header.append("ваша_метка")
    w.writerow(header)
    for text, label, conf, rating, text_label in items:
        row = [
            text,
            "" if rating is None else f"{rating:g}",
            label_ru.get(label, label),
            label_ru.get(text_label, text_label),
            f"{conf:.3f}".replace(".", ","),
            "да" if conf >= threshold else "нет",
        ]
        if for_review:
            row.append("")
        w.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def make_review_csv(items, label_ru, threshold=CONFIDENCE_THRESHOLD) -> bytes:
    """Только неуверенные отзывы, самые сомнительные сверху - для ручной проверки."""
    low = sorted(filter_items(items, "low", threshold), key=lambda i: i[2])
    return make_csv(low, label_ru, threshold, for_review=True)
