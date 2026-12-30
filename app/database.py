import os
import sqlite3
from contextlib import closing
from pathlib import Path


DB_PATH = (
    Path("/tmp/council.db")
    if os.getenv("VERCEL") == "1"
    else Path(__file__).resolve().parent / "council.db"
)


def get_connection():
    return sqlite3.connect(DB_PATH)


def create_tables():
    conn = get_connection()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS debates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conflict TEXT NOT NULL,
                score_for INTEGER NOT NULL,
                score_against INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    finally:
        conn.close()


def save_debate(conflict: str, result: dict):
    # The visible summary is all we store. Raw messages stay out of SQLite.
    with closing(get_connection()) as conn, conn:
        cursor = conn.execute("""
            INSERT INTO debates (conflict, score_for, score_against, verdict)
            VALUES (?, ?, ?, ?)
        """, (conflict, result["score_for"], result["score_against"], result["verdict"]))
        return cursor.lastrowid


def get_history():
    with closing(get_connection()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT id, conflict, score_for, score_against, verdict, created_at
            FROM debates
            ORDER BY created_at DESC, id DESC
        """)
        return [dict(row) for row in rows]


def delete_debate(debate_id: int):
    with closing(get_connection()) as conn, conn:
        cursor = conn.execute("DELETE FROM debates WHERE id = ?", (debate_id,))
        return cursor.rowcount == 1


def import_summaries(items):
    # Keep the original dates. Repeating an import skips matching entries.
    with closing(get_connection()) as conn, conn:
        for item in items:
            conn.execute("""
                INSERT INTO debates (conflict, score_for, score_against, verdict, created_at)
                SELECT ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM debates WHERE conflict = ? AND created_at = ?
                )
            """, (item.conflict, item.score_for, item.score_against, item.verdict,
                  item.created_at, item.conflict, item.created_at))
        return conn.total_changes


if __name__ == "__main__":
    create_tables()
