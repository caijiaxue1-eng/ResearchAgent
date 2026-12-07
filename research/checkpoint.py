"""Store one research session per SQLite file."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path


class ResearchPaused(RuntimeError):
    """The session reached the requested pause boundary after a commit."""


class CheckpointStore:
    def __init__(self, path):
        self.path = Path(path)
        self.revision = None

    def create(self, snapshot):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError('Session path already exists. Use --resume or choose a new path.') from exc
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('''CREATE TABLE checkpoint (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                revision INTEGER NOT NULL,
                snapshot TEXT NOT NULL
            )''')
            db.execute('INSERT INTO checkpoint VALUES (1, 0, ?)', (json.dumps(snapshot, ensure_ascii=False),))
        self.revision = 0

    def load(self):
        if not self.path.is_file():
            raise ValueError(f'Checkpoint file not found: {self.path}')
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT revision, snapshot FROM checkpoint WHERE id = 1').fetchone()
        if row is None:
            raise ValueError(f'Checkpoint file has no saved session: {self.path}')
        revision, payload = row
        snapshot = json.loads(payload)
        self.revision = revision
        return snapshot

    def save(self, snapshot):
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute('''UPDATE checkpoint SET revision = revision + 1, snapshot = ?
                WHERE id = 1 AND revision = ?''', (json.dumps(snapshot, ensure_ascii=False), self.revision))
            if row.rowcount != 1:
                raise RuntimeError('Checkpoint changed in another process. Resume from the latest checkpoint.')
        self.revision += 1
