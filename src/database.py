
import sqlite3
from pathlib import Path
from datetime import datetime


# Project database location
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "queuewise.db"


def get_connection():
    """Create and return a database connection."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """Create the predictions table if it does not exist."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                queue_length INTEGER NOT NULL,
                available_counters INTEGER NOT NULL,
                avg_service_time REAL NOT NULL,
                hour INTEGER NOT NULL,
                day_of_week TEXT NOT NULL,
                predicted_waiting_time REAL NOT NULL
            )
        """)

        connection.commit()


def add_prediction(
    queue_length,
    available_counters,
    avg_service_time,
    hour,
    day_of_week,
    predicted_waiting_time
):
    """Save a new prediction in the database."""

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO predictions (
                timestamp,
                queue_length,
                available_counters,
                avg_service_time,
                hour,
                day_of_week,
                predicted_waiting_time
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            queue_length,
            available_counters,
            avg_service_time,
            hour,
            day_of_week,
            predicted_waiting_time
        ))

        connection.commit()


def get_all_predictions():
    """Retrieve all saved prediction records."""

    with get_connection() as connection:
        records = connection.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

        return [dict(record) for record in records]


def clear_all_predictions():
    """Delete all saved prediction records."""

    with get_connection() as connection:
        connection.execute("DELETE FROM predictions")
        connection.commit()
