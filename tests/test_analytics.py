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
from bot.files import parse_reviews

LABEL_RU = {"positive": "положительный", "neutral": "нейтральный", "negative": "отрицательный"}

# (текст, класс, уверенность, оценка)
ITEMS = [
    ("Отлично, всё понравилось", "positive", 0.95, 5),
    ("Очень вкусно", "positive", 0.90, 5),
    ("Нормально", "neutral", 0.50, 3),
    ("Ужасный сервис", "negative", 0.97, 1),
    ("Долго ждали", "negative", 0.55, 2),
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
        self.assertIn("Корреляция (оценка и тональность): +", report)

    def test_report_empty_mode(self):
        report = build_report(ITEMS[:2], "low", LABEL_RU)
        self.assertIn("В этом режиме отзывов нет", report)

    def test_chart_is_png(self):
        for mode in ("all", "confident", "low"):
            self.assertTrue(make_chart(ITEMS, mode, LABEL_RU).startswith(b"\x89PNG"))
        self.assertTrue(make_chart(ITEMS[:2], "low", LABEL_RU).startswith(b"\x89PNG"))

    def test_csv_roundtrip(self):
        raw = make_csv(ITEMS, LABEL_RU)
        parsed = parse_reviews(raw.decode("utf-8-sig"), "x.csv")
        self.assertEqual(len(parsed), 5)
        self.assertEqual(parsed[0], ("Отлично, всё понравилось", 5.0))

    def test_review_csv_only_low_sorted(self):
        text = make_review_csv(ITEMS, LABEL_RU).decode("utf-8-sig")
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 3)  # заголовок + 2 неуверенных
        self.assertIn("ваша_метка", lines[0])
        self.assertIn("Нормально", lines[1])  # самая низкая уверенность сверху


class ParseTests(unittest.TestCase):
    def test_txt(self):
        self.assertEqual(parse_reviews("а\n\nб\n", "x.txt"), [("а", None), ("б", None)])

    def test_csv_semicolon_and_comma_rating(self):
        parsed = parse_reviews("отзыв;оценка\nхорошо;4,5\n", "x.csv")
        self.assertEqual(parsed, [("хорошо", 4.5)])

    def test_csv_without_header(self):
        self.assertEqual(parse_reviews("первый\nвторой\n", "x.csv"), [("первый", None), ("второй", None)])


class DbTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            db.DB_PATH = Path(d) / "t.db"
            db.init_db()
            up = db.create_upload(1, "a.csv")
            db.save_reviews(up, 1, ITEMS)
            title, items = db.load_items(1, up)
            self.assertEqual(len(items), 5)
            self.assertEqual(title, "Файл: a.csv")
            self.assertIsNone(db.load_items(2, up))  # чужая загрузка недоступна
            self.assertEqual(len(db.load_items(1, 0)[1]), 5)
            self.assertEqual(db.list_uploads(1)[0][3], 5)


if __name__ == "__main__":
    unittest.main()
