"""SQLite: история загрузок и результатов анализа."""
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "reviews.db"


def _connect():
    return closing(sqlite3.connect(DB_PATH))


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with _connect() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'file',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS analyzed_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id INTEGER NOT NULL REFERENCES uploads(id),
                user_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                rating REAL,
                text_label TEXT NOT NULL
            )"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reviews_user ON analyzed_reviews(user_id, upload_id)"
        )
        conn.commit()


def create_upload(user_id, filename, source="file") -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO uploads (user_id, filename, source) VALUES (?, ?, ?)",
            (user_id, filename, source),
        )
        conn.commit()
        return cur.lastrowid


def save_reviews(upload_id, user_id, items):
    """items: список (текст, класс, уверенность, оценка или None, класс по тексту)."""
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO analyzed_reviews "
            "(upload_id, user_id, text, label, confidence, rating, text_label) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(upload_id, user_id, t, label, conf, rating, tl) for t, label, conf, rating, tl in items],
        )
        conn.commit()


def load_items(user_id, upload_id=0):
    """upload_id=0 - вся история пользователя. Возвращает (название, items) или None."""
    with _connect() as conn:
        if upload_id == 0:
            title = "История: все загрузки"
            rows = conn.execute(
                "SELECT text, label, confidence, rating, text_label FROM analyzed_reviews "
                "WHERE user_id = ? ORDER BY id",
                (user_id,),
            ).fetchall()
        else:
            up = conn.execute(
                "SELECT filename FROM uploads WHERE id = ? AND user_id = ?",
                (upload_id, user_id),
            ).fetchone()
            if up is None:
                return None
            title = f"Файл: {up[0]}"
            rows = conn.execute(
                "SELECT text, label, confidence, rating, text_label FROM analyzed_reviews "
                "WHERE upload_id = ? ORDER BY id",
                (upload_id,),
            ).fetchall()
    return title, [tuple(r) for r in rows]


def list_uploads(user_id, limit=5):
    """Последние загрузки файлов: (id, имя файла, дата, число отзывов)."""
    with _connect() as conn:
        return conn.execute(
            "SELECT u.id, u.filename, u.created_at, COUNT(r.id) "
            "FROM uploads u LEFT JOIN analyzed_reviews r ON r.upload_id = u.id "
            "WHERE u.user_id = ? AND u.source = 'file' "
            "GROUP BY u.id ORDER BY u.id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
