import tempfile
import unittest
from pathlib import Path

from bot import db
from bot.analytics import (
    build_report,
    filter_items,
    make_chart,
    make_csv,
    make_review_csv,
)

try:  # модуль Марии нужен только для проверки чтения CSV
    from ml import analytics as ml_analytics
except ImportError:
    ml_analytics = None

LABEL_RU = {"positive": "положительный", "neutral": "нейтральный", "negative": "отрицательный"}

# (текст, итоговый класс, уверенность, оценка, класс по тексту)
ITEMS = [
    ("Отлично, всё понравилось", "positive", 0.95, 5, "positive"),
    ("Очень вкусно", "positive", 0.90, 5, "positive"),
    ("Нормально", "neutral", 0.50, 3, "neutral"),
    ("Ужасный сервис", "negative", 0.97, 1, "negative"),
    ("Долго ждали", "negative", 0.55, 2, "negative"),
]


class AnalyticsTests(unittest.TestCase):
    def test_filter_modes(self):
        self.assertEqual(len(filter_items(ITEMS, "all")), 5)
        self.assertEqual(len(filter_items(ITEMS, "confident")), 3)
        self.assertEqual(len(filter_items(ITEMS, "low")), 2)

    def test_report_has_totals_and_correlation(self):
        report = build_report(ITEMS, "all", LABEL_RU)
        self.assertIn("Всего отзывов: 5", report)
        self.assertIn("Соотношение", report)
        self.assertIn("Корреляция (оценка и тональность по тексту): +", report)

    def test_correlation_uses_text_label_not_final(self):
        # итоговый класс подогнан под звёзды, а по тексту модель ошиблась
        items = [(t, l, c, r, "neutral") for t, l, c, r, _ in ITEMS]
        report = build_report(items, "all", LABEL_RU)
        self.assertIn("не определена", report)  # по тексту все «нейтральные» - нет разброса

    def test_report_empty_mode(self):
        report = build_report(ITEMS[:2], "low", LABEL_RU)
        self.assertIn("В этом режиме отзывов нет", report)

    def test_chart_is_png(self):
        for mode in ("all", "confident", "low"):
            self.assertTrue(make_chart(ITEMS, mode, LABEL_RU).startswith(b"\x89PNG"))
        self.assertTrue(make_chart(ITEMS[:2], "low", LABEL_RU).startswith(b"\x89PNG"))

    @unittest.skipIf(ml_analytics is None, "нет модуля ml.analytics")
    def test_csv_readable_by_loader(self):
        raw = make_csv(ITEMS, LABEL_RU)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.csv"
            path.write_bytes(raw)
            texts, ratings = ml_analytics.load_reviews_with_ratings(path)
        self.assertEqual(len(texts), 5)
        self.assertEqual(texts[0], "Отлично, всё понравилось")
        self.assertEqual(ratings[0], 5)

    def test_review_csv_only_low_sorted(self):
        text = make_review_csv(ITEMS, LABEL_RU).decode("utf-8-sig")
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 3)  # заголовок + 2 неуверенных
        self.assertIn("ваша_метка", lines[0])
        self.assertIn("Нормально", lines[1])  # самая низкая уверенность сверху


class DbTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            db.DB_PATH = Path(d) / "t.db"
            db.init_db()
            up = db.create_upload(1, "a.csv")
            db.save_reviews(up, 1, ITEMS)
            title, items = db.load_items(1, up)
            self.assertEqual(len(items), 5)
            self.assertEqual(len(items[0]), 5)
            self.assertEqual(title, "Файл: a.csv")
            self.assertIsNone(db.load_items(2, up))  # чужая загрузка недоступна
            self.assertEqual(len(db.load_items(1, 0)[1]), 5)
            self.assertEqual(db.list_uploads(1)[0][3], 5)


if __name__ == "__main__":
    unittest.main()
