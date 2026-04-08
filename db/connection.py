import sqlite3
from db.schema import run_migrations
import config


def get_connection(db_path: str = config.DB_PATH) -> sqlite3.Connection:
    """
    Return a sqlite3 connection with row_factory set to Row so callers
    can access columns by name.  Runs migrations on first call.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    run_migrations(conn)
    return conn
