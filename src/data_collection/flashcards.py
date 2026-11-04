"""Display utterance flash cards and remember each patient's current card.

On Ubuntu / WSL, run from the repository root:
    conda activate Python_3.13
    python src/data_collection/flashcards.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UTTERANCES = PROJECT_ROOT / "data/bnc2014spoken-xml/.utterances.txt"
DEFAULT_DATABASE = PROJECT_ROOT / "data/data_collection/patients.sqlite3"


def window_geometry(screen_width: int, screen_height: int) -> tuple[int, int]:
    """Fit a 16:10 window within the display, leaving room for desktop chrome."""
    units = max(1, int(min(1280, screen_width * 0.88, screen_height * 0.84 * 1.6) / 8))
    return units * 8, units * 5


def load_utterances(path: Path) -> tuple[list[str], str]:
    """Keep file order and fingerprint the displayed list for safe resuming."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError("The utterance file must contain one nonempty utterance per line.")
    utterances = [line.strip() for line in lines]
    fingerprint = hashlib.sha256("\n".join(utterances).encode("utf-8")).hexdigest()
    return utterances, fingerprint


class PatientStore:
    """Commit every position change; positions are stored as 1-based card numbers."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        with self.connection:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS progress (
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    corpus_sha256 TEXT NOT NULL,
                    card_number INTEGER NOT NULL CHECK (card_number >= 1),
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (patient_id, corpus_sha256)
                );
                CREATE TABLE IF NOT EXISTS card_views (
                    id INTEGER PRIMARY KEY,
                    recording_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    corpus_sha256 TEXT NOT NULL,
                    card_number INTEGER NOT NULL CHECK (card_number >= 1),
                    source_card_number INTEGER NOT NULL CHECK (source_card_number >= 1),
                    utterance TEXT NOT NULL,
                    started_unix_ms INTEGER NOT NULL,
                    ended_unix_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS patient_orders (
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    corpus_sha256 TEXT NOT NULL,
                    card_order_json TEXT NOT NULL,
                    PRIMARY KEY (patient_id, corpus_sha256)
                );
            """)
            columns = {row[1] for row in self.connection.execute("PRAGMA table_info(card_views)")}
            if "source_card_number" not in columns:
                self.connection.execute("ALTER TABLE card_views ADD COLUMN source_card_number INTEGER")
                self.connection.execute("UPDATE card_views SET source_card_number = card_number")
            for old, new in (("started_unix", "started_unix_ms"), ("ended_unix", "ended_unix_ms")):
                if old in columns:
                    self.connection.execute(f"ALTER TABLE card_views RENAME COLUMN {old} TO {new}")
                    self.connection.execute(f"UPDATE card_views SET {new} = CAST(ROUND({new} * 1000) AS INTEGER)")
        self.connection.execute("PRAGMA foreign_keys = ON")

    def patients(self) -> list[str]:
        return [row[0] for row in self.connection.execute(
            "SELECT patient_id FROM patients ORDER BY patient_id COLLATE NOCASE"
        )]

    def add_patient(self, patient_id: str) -> None:
        with self.connection:
            self.connection.execute("INSERT INTO patients (patient_id) VALUES (?)", (patient_id,))

    def position(self, patient_id: str, corpus: str) -> int:
        row = self.connection.execute(
            "SELECT card_number FROM progress WHERE patient_id = ? AND corpus_sha256 = ?",
            (patient_id, corpus),
        ).fetchone()
        return row[0] if row else 1

    def save(self, patient_id: str, corpus: str, card_number: int) -> None:
        with self.connection:
            self._save_position(patient_id, corpus, card_number)

    def _save_position(self, patient_id: str, corpus: str, card_number: int) -> None:
        self.connection.execute("""
                INSERT INTO progress (patient_id, corpus_sha256, card_number)
                VALUES (?, ?, ?)
                ON CONFLICT (patient_id, corpus_sha256) DO UPDATE SET
                    card_number = excluded.card_number,
                    updated_at = CURRENT_TIMESTAMP
        """, (patient_id, corpus, card_number))

    def save_recorded_transition(self, patient_id: str, corpus: str, next_card: int,
                                 recording_id: str, card_number: int, utterance: str,
                                 started_unix_ms: int, ended_unix_ms: int,
                                 source_card_number: int | None = None) -> None:
        """Commit a completed viewing interval and its new position atomically.

        The current interval stays in memory until navigation; pausing, closing,
        or cancelling a countdown therefore cannot leave partial recorded rows.
        """
        with self.connection:
            self.connection.execute("""
                INSERT INTO card_views
                    (recording_id, patient_id, corpus_sha256, card_number, source_card_number,
                     utterance, started_unix_ms, ended_unix_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (recording_id, patient_id, corpus, card_number,
                  card_number if source_card_number is None else source_card_number, utterance,
                  started_unix_ms, ended_unix_ms))
            self._save_position(patient_id, corpus, next_card)

    def card_order(self, patient_id: str, corpus: str, card_count: int) -> list[int]:
        """Load stable source-card IDs for each position in this patient's list."""
        row = self.connection.execute(
            "SELECT card_order_json FROM patient_orders WHERE patient_id = ? AND corpus_sha256 = ?",
            (patient_id, corpus),
        ).fetchone()
        expected = list(range(1, card_count + 1))
        if row is not None:
            order = json.loads(row[0])
            if (not isinstance(order, list) or any(type(item) is not int for item in order)
                    or sorted(order) != expected):
                raise ValueError("Saved patient card order does not match the utterance list.")
            return order
        with self.connection:
            self._save_order(patient_id, corpus, expected)
        return expected

    def _save_order(self, patient_id: str, corpus: str, order: list[int]) -> None:
        self.connection.execute("""
            INSERT INTO patient_orders (patient_id, corpus_sha256, card_order_json)
            VALUES (?, ?, ?)
            ON CONFLICT (patient_id, corpus_sha256) DO UPDATE SET
                card_order_json = excluded.card_order_json
        """, (patient_id, corpus, json.dumps(order)))

    def randomize_order(self, patient_id: str, corpus: str, card_count: int) -> list[int]:
        previous = self.card_order(patient_id, corpus, card_count)
        order = previous.copy()
        random.SystemRandom().shuffle(order)
        if len(order) > 1 and order == previous:
            order = order[1:] + order[:1]
        with self.connection:
            self._save_order(patient_id, corpus, order)
            self._save_position(patient_id, corpus, 1)
        return order

    def close(self) -> None:
        self.connection.close()

    def remove_patient_data(self, patient_id: str, *, keep_patient: bool) -> tuple[int, int]:
        """Remove one patient's progress and recordings across all corpora."""
        with self.connection:
            exists = self.connection.execute(
                "SELECT 1 FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Patient {patient_id!r} does not exist.")
            views = self.connection.execute(
                "DELETE FROM card_views WHERE patient_id = ?", (patient_id,)
            ).rowcount
            progress = self.connection.execute(
                "DELETE FROM progress WHERE patient_id = ?", (patient_id,)
            ).rowcount
            self.connection.execute("DELETE FROM patient_orders WHERE patient_id = ?", (patient_id,))
            if not keep_patient:
                self.connection.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))
        return progress, views


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utterances", type=Path, default=DEFAULT_UTTERANCES,
                        help="UTF-8 text file with one utterance per line")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE,
                        help="SQLite file for patient profiles and progress")
    parser.add_argument("--native-frame", action="store_true",
                        help="Use the system title bar instead of the custom frame")
    args = parser.parse_args()
    try:
        from PySide6.QtWidgets import QApplication
        if __package__:
            from .qt_ui import FlashcardApp, configure_application
        else:
            from qt_ui import FlashcardApp, configure_application
    except ImportError as exc:
        print(f"Cannot load the UI: {exc}\n"
              "Install dependencies with: python -m pip install -r "
              "src/data_collection/requirements.txt", file=sys.stderr)
        return 1
    try:
        utterances, corpus = load_utterances(args.utterances)
        store = PatientStore(args.database)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Cannot start flash cards: {exc}", file=sys.stderr)
        return 1
    try:
        app = QApplication(sys.argv[:1])
        configure_application(app)
        window = FlashcardApp(utterances, corpus, store, native_frame=args.native_frame)
        screen = app.primaryScreen().availableGeometry()
        width, height = window_geometry(screen.width(), screen.height())
        window.resize(width, height)
        window.move(screen.x() + (screen.width() - width) // 2,
                    screen.y() + (screen.height() - height) // 2)
        window.show()
        return app.exec()
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
