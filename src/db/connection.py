"""SQLite connection management and schema initialization (3NF)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    role TEXT NOT NULL DEFAULT 'Technician',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    receipt_path TEXT,
    receipt_hash TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    submission_id INTEGER,
    amount REAL NOT NULL CHECK (amount > 0),
    currency TEXT NOT NULL DEFAULT 'EGP',
    amount_egp REAL NOT NULL CHECK (amount_egp > 0),
    exchange_rate REAL NOT NULL DEFAULT 1.0 CHECK (exchange_rate > 0),
    rate_source TEXT NOT NULL DEFAULT 'identity',
    category TEXT NOT NULL CHECK (category IN ('fuel', 'parking', 'spare_parts', 'meals', 'other')),
    description TEXT NOT NULL,
    expense_date TEXT NOT NULL,
    receipt_path TEXT,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(id) ON DELETE RESTRICT,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS review_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    submission_id INTEGER NOT NULL,
    resolved_expense_id INTEGER,
    proposed_amount REAL,
    proposed_currency TEXT NOT NULL DEFAULT 'EGP',
    proposed_category TEXT NOT NULL DEFAULT 'other' CHECK (proposed_category IN ('fuel', 'parking', 'spare_parts', 'meals', 'other')),
    proposed_description TEXT NOT NULL DEFAULT '',
    proposed_expense_date TEXT,
    reason TEXT NOT NULL,
    clarifying_question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'resolved', 'rejected')),
    resolution_note TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    FOREIGN KEY (employee_id) REFERENCES employees(id) ON DELETE RESTRICT,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE,
    FOREIGN KEY (resolved_expense_id) REFERENCES expenses(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER,
    employee_id INTEGER,
    stage TEXT NOT NULL,
    error_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    resolved INTEGER NOT NULL DEFAULT 0 CHECK (resolved IN (0, 1)),
    created_at TEXT NOT NULL,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE SET NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_submissions_employee ON submissions(employee_id);
CREATE INDEX IF NOT EXISTS idx_expenses_employee ON expenses(employee_id);
CREATE INDEX IF NOT EXISTS idx_expenses_category ON expenses(category);
CREATE INDEX IF NOT EXISTS idx_expenses_date ON expenses(expense_date);
CREATE INDEX IF NOT EXISTS idx_review_items_status ON review_items(status);
CREATE INDEX IF NOT EXISTS idx_failures_resolved ON failures(resolved);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Transactional context manager that commits on success and rolls back on error."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_existing_tables(conn: sqlite3.Connection) -> None:
    """Safely add new columns to existing SQLite databases without losing data."""
    expense_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(expenses);").fetchall()
    }
    if "amount_egp" not in expense_cols:
        conn.execute("ALTER TABLE expenses ADD COLUMN amount_egp REAL;")
        conn.execute("UPDATE expenses SET amount_egp = amount WHERE amount_egp IS NULL;")
    if "exchange_rate" not in expense_cols:
        conn.execute("ALTER TABLE expenses ADD COLUMN exchange_rate REAL NOT NULL DEFAULT 1.0;")
    if "rate_source" not in expense_cols:
        conn.execute("ALTER TABLE expenses ADD COLUMN rate_source TEXT NOT NULL DEFAULT 'identity';")

    review_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(review_items);").fetchall()
    }
    if "proposed_expense_date" not in review_cols:
        conn.execute("ALTER TABLE review_items ADD COLUMN proposed_expense_date TEXT;")


def init_database(db_path: Path) -> None:
    """Initialize all 5 normalized tables and ensure a default technician exists."""
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _migrate_existing_tables(conn)
        existing = conn.execute("SELECT COUNT(*) AS cnt FROM employees;").fetchone()["cnt"]
        if existing == 0:
            conn.execute(
                "INSERT INTO employees (name, role, created_at) VALUES (?, ?, datetime('now', 'localtime'));",
                ("Unassigned Technician", "Technician"),
            )
