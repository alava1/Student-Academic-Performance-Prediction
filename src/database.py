"""SQLite database helpers. Schema and CRUD operations will be added next."""


def get_connection(database_path):
    """Return a SQLite connection for the configured database path."""
    import sqlite3
    from pathlib import Path

    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(database_path)
