"""SQLite store of the clinician's patients.

Each record is one patient visit: id, display name, visit day, JSON model inputs (with provenance) and a star flag.
A record saved without a name gets the default name "<serial>-<dd/mm/yyyy>" (see naming.py); the serial never
repeats, even after deletions. Every call opens and closes its own connection, so the store is safe to share
between Streamlit sessions.
"""
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from .naming import default_name, serial_of

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles(id TEXT PRIMARY KEY, name TEXT, day TEXT, features TEXT, star INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS migrations(name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
"""
# Earlier versions copied the whole training cohort into this table but never showed it; remove those rows once.
MIGRATIONS = [('drop_training_cohort_copy', "DELETE FROM profiles WHERE id LIKE 'Train:%'")]


class ProfileRow(NamedTuple):
    id: str
    name: str       # '' -> default name on insert, existing name kept on update
    day: str
    features: str   # JSON


def serials(db):
    """Default-name serials (inside an open transaction), each above every serial issued or still in use.

    Reads the store once; every serial handed out is recorded, so it is never issued again.
    """
    issued = db.execute("SELECT value FROM counters WHERE name='serial'").fetchone()
    in_use = (serial_of(n) for (n,) in db.execute('SELECT name FROM profiles'))
    serial = max([issued[0] if issued else 0, *(s for s in in_use if s is not None)])
    while True:
        serial += 1
        db.execute("INSERT INTO counters VALUES('serial', ?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                   (serial,))
        yield serial


class PatientStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as db:
            db.executescript(SCHEMA)
            for name, sql in MIGRATIONS:
                if db.execute('INSERT OR IGNORE INTO migrations VALUES(?)', (name,)).rowcount:
                    db.execute(sql)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def all(self):
        with closing(sqlite3.connect(self.path)) as db:
            # starred first; default names in serial order (CAST reads the leading number), then other names
            return pd.read_sql('SELECT * FROM profiles ORDER BY star DESC, CAST(name AS INTEGER) = 0, '
                               'CAST(name AS INTEGER), name, day', db)

    def upsert(self, rows):
        """Insert or update by id (source:RID:visit date for imports); returns (added, updated)."""
        added = updated = 0
        with self._transaction() as db:
            numbers = serials(db)
            for row in rows:
                pid, name, day, features = row
                old = db.execute('SELECT name FROM profiles WHERE id=?', (pid,)).fetchone()
                name = (name or '').strip() or (old[0] if old else default_name(next(numbers)))
                db.execute('INSERT INTO profiles(id, name, day, features) VALUES(?, ?, ?, ?) '
                           'ON CONFLICT(id) DO UPDATE SET name=excluded.name, day=excluded.day, '
                           'features=excluded.features', (pid, name, day, features))
                updated += old is not None
                added += old is None
        return added, updated

    def get(self, profile_id):
        """One record as a dict, or None."""
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute('SELECT * FROM profiles WHERE id=?', (profile_id,)).fetchone()
        return dict(row) if row else None

    def name_of(self, profile_id):
        return (self.get(profile_id) or {}).get('name')

    def toggle_star(self, profile_id):
        with self._transaction() as db:
            db.execute('UPDATE profiles SET star = 1 - star WHERE id=?', (profile_id,))

    def set_star(self, profile_id, starred):
        """True when the record exists."""
        with self._transaction() as db:
            return db.execute('UPDATE profiles SET star=? WHERE id=?', (int(bool(starred)), profile_id)).rowcount > 0

    def delete(self, profile_id):
        """True when a record was deleted."""
        with self._transaction() as db:
            return db.execute('DELETE FROM profiles WHERE id=?', (profile_id,)).rowcount > 0
