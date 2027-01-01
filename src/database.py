"""SQLite audit history that deliberately stores no student inputs."""
import sqlite3
from pathlib import Path


def get_connection(database_path):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    return connection


def init_db(database_path):
    with get_connection(database_path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                predicted_category TEXT NOT NULL CHECK (
                    predicted_category IN ('At Risk', 'Poor', 'Average', 'Good', 'Excellent')
                ),
                model_version TEXT NOT NULL
            )
        """)
        connection.commit()


def save_prediction(database_path, category, model_version):
    allowed = {"At Risk", "Poor", "Average", "Good", "Excellent"}
    if category not in allowed:
        raise ValueError("Unknown prediction category.")
    with get_connection(database_path) as connection:
        cursor = connection.execute(
            "INSERT INTO prediction_history (predicted_category, model_version) VALUES (?, ?)",
            (category, str(model_version)[:100])
        )
        connection.commit()
        return cursor.lastrowid


def get_recent_predictions(database_path, limit=10):
    limit = max(1, min(int(limit), 100))
    with get_connection(database_path) as connection:
        rows = connection.execute(
            "SELECT id, created_at, predicted_category, model_version FROM prediction_history ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def clear_history(database_path):
    with get_connection(database_path) as connection:
        connection.execute("DELETE FROM prediction_history")
        connection.commit()
