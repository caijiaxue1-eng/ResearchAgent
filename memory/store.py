"""Store memories, provenance, audit events and idempotent run commits."""
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from retrieval import RetrievalDocument, Retriever
from .models import (
    Dataset, EpisodicPayload, MemoryDraft, MemoryRecord, MemoryType,
    Namespace, RunID, SemanticPayload, evidence_digest,
)


SCHEMA = (
    '''CREATE TABLE memory_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)''',
    '''CREATE TABLE memories (
        memory_id TEXT PRIMARY KEY, namespace TEXT NOT NULL, memory_type TEXT NOT NULL,
        dedup_key TEXT NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL, tags TEXT NOT NULL,
        payload TEXT NOT NULL, search_text TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, observation_count INTEGER NOT NULL,
        UNIQUE (namespace, memory_type, dedup_key))''',
    '''CREATE INDEX memory_filter ON memories (namespace, status, updated_at DESC)''',
    '''CREATE TABLE memory_sources (
        memory_id TEXT NOT NULL REFERENCES memories(memory_id), source_run_id TEXT NOT NULL,
        source_type TEXT NOT NULL, stable_source_id TEXT NOT NULL, evidence_hash TEXT NOT NULL,
        dataset TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', PRIMARY KEY (memory_id, source_run_id, source_type, stable_source_id, evidence_hash))''',
    '''CREATE TABLE memory_events (
        event_id INTEGER PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES memories(memory_id),
        run_id TEXT, event_type TEXT NOT NULL, timestamp TEXT NOT NULL)''',
    '''CREATE TABLE memory_commits (
        namespace TEXT NOT NULL, run_id TEXT NOT NULL, extractor_version TEXT NOT NULL,
        committed_at TEXT NOT NULL, PRIMARY KEY (namespace, run_id))''',
)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _identity(payload):
    if isinstance(payload, SemanticPayload):
        key = [payload.paper_id, payload.evidence_type, evidence_digest(payload.quote)]
        if payload.evidence_type == 'fulltext':
            key.extend((payload.document_hash, payload.parser_version, payload.page_number, payload.start_offset))
    elif isinstance(payload, EpisodicPayload):
        key = [payload.source_run_id]
    else:
        key = [payload.tool_name, payload.backend, payload.applicable_when.casefold(), payload.strategy]
    return evidence_digest(_json(key))


INDEX_FIELDS = {
    'semantic': ('paper_id', 'quote', 'section'),
    'episodic': ('task', 'tools_used', 'skills_used'),
    'procedural': ('tool_name', 'backend', 'applicable_when', 'strategy'),
}


def _index_text(row, payload):
    parts = [row['title'], row['content'], *json.loads(row['tags'])]
    for key in INDEX_FIELDS[row['memory_type']]:
        value = payload.get(key)
        if isinstance(value, list):
            parts.extend(value)
        elif value:
            parts.append(value)
    return '\n'.join(dict.fromkeys(parts))


class MemoryStore:
    def __init__(self, path, *, namespace='research', dataset='research', retriever=None):
        self.path = Path(path).resolve()
        self.namespace = TypeAdapter(Namespace).validate_python(namespace)
        self.dataset = TypeAdapter(Dataset).validate_python(dataset)
        self.retriever = retriever or Retriever()

    @contextmanager
    def _connect(self, *, write=False):
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise ValueError(f'Memory database does not exist: {self.path}')
        target = str(self.path) if write else self.path.as_uri() + '?mode=ro'
        with closing(sqlite3.connect(target, uri=not write, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys = ON')
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            tables = {row['name'] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables and write:
                for statement in SCHEMA:
                    db.execute(statement)
                db.executemany('INSERT INTO memory_meta VALUES (?, ?)', [('schema_version', '3'), ('dataset', self.dataset)])
            elif 'memory_meta' not in tables:
                raise ValueError('Selected SQLite database is not a research memory store')
            meta = dict(db.execute('SELECT key, value FROM memory_meta').fetchall())
            if meta.get('schema_version') not in ('1', '2', '3'):
                raise ValueError('Unsupported memory database schema version')
            if meta.get('dataset') != self.dataset:
                raise ValueError('Memory dataset mismatch: fixture and research use separate databases')
            if write and meta['schema_version'] != '3':
                if meta['schema_version'] == '1':
                    db.execute("ALTER TABLE memory_sources ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
                db.execute("UPDATE memory_meta SET value='3' WHERE key='schema_version'")
            yield db

    def check(self):
        with self._connect():
            pass

    def _validated(self, draft):
        data = draft.model_dump() if isinstance(draft, MemoryDraft) else draft
        result = MemoryDraft.model_validate(data)
        if any(source.dataset != self.dataset for source in result.sources):
            raise ValueError('Memory source dataset does not match the database')
        return result

    def upsert(self, draft):
        draft = self._validated(draft)
        with self._connect(write=True) as db:
            return self._upsert(db, draft)

    def commit_run(self, run_id, drafts, *, extractor_version):
        run_id = TypeAdapter(RunID).validate_python(run_id)
        if not isinstance(extractor_version, str) or not 0 < len(extractor_version.strip()) <= 64:
            raise ValueError('extractor_version must be a nonblank string up to 64 characters')
        with self._connect(write=True) as db:
            previous = db.execute('SELECT 1 FROM memory_commits WHERE namespace=? AND run_id=?',
                                  (self.namespace, run_id)).fetchone()
            if previous:
                return False
            for draft in drafts:
                draft = self._validated(draft)
                if any(source.source_run_id != run_id for source in draft.sources):
                    raise ValueError('Source run ID must match the memory commit')
                self._upsert(db, draft)
            db.execute('INSERT INTO memory_commits VALUES (?, ?, ?, ?)',
                       (self.namespace, run_id, extractor_version, _now()))
            return True

    def _upsert(self, db, draft):
        kind = draft.payload.memory_type
        key = _identity(draft.payload)
        row = db.execute('SELECT memory_id FROM memories WHERE namespace=? AND memory_type=? AND dedup_key=?',
                         (self.namespace, kind, key)).fetchone()
        memory_id = row['memory_id'] if row else 'mem-' + uuid4().hex
        now = _now()
        if row is None:
            payload = _json(draft.payload.model_dump())
            text = '\n'.join((draft.title, draft.content, *draft.tags, payload)).casefold()
            db.execute('INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', (
                memory_id, self.namespace, kind, key, draft.title, draft.content, _json(draft.tags),
                payload, text, 'active', now, now, 1))
        added_runs = set()
        for source in draft.sources:
            metadata = {key: getattr(source, key) for key in ('provider', 'original_paper_id', 'verification')}
            cursor = db.execute('''INSERT INTO memory_sources
                              (memory_id, source_run_id, source_type, stable_source_id, evidence_hash, dataset, metadata)
                              VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING''',
                                (memory_id, source.source_run_id, source.source_type, source.stable_source_id,
                                 source.evidence_hash, source.dataset, _json(metadata)))
            if cursor.rowcount:
                added_runs.add(source.source_run_id)
        if added_runs:
            db.execute('''UPDATE memories SET updated_at=?, observation_count=(
                       SELECT COUNT(DISTINCT source_run_id) FROM memory_sources WHERE memory_id=?) WHERE memory_id=?''',
                       (now, memory_id, memory_id))
            event_type = 'created' if row is None else 'observed'
            for run_id in sorted(added_runs):
                db.execute('INSERT INTO memory_events (memory_id, run_id, event_type, timestamp) VALUES (?, ?, ?, ?)',
                           (memory_id, run_id, event_type, now))
                event_type = 'observed'
        return memory_id

    def _record(self, db, row):
        fields = {key: row[key] for key in ('memory_id', 'namespace', 'title', 'content', 'status', 'created_at',
                                           'updated_at', 'observation_count')}
        sources = db.execute('''SELECT *
                             FROM memory_sources WHERE memory_id=? ORDER BY source_run_id, stable_source_id, evidence_hash''',
                             (row['memory_id'],)).fetchall()
        provenance = []
        for source in sources:
            values = dict(source)
            values.pop('memory_id')
            metadata = json.loads(values.pop('metadata', '{}'))
            provenance.append(values | metadata)
        return MemoryRecord(**fields, tags=json.loads(row['tags']), payload=json.loads(row['payload']),
                            sources=provenance)

    def get(self, memory_id):
        with self._connect() as db:
            row = db.execute('SELECT * FROM memories WHERE namespace=? AND memory_id=?',
                             (self.namespace, memory_id)).fetchone()
            return self._record(db, row) if row else None

    def search(self, query='', *, memory_type=None, include_inactive=False, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Memory query limit must be between 1 and 100')
        filters, values = ['namespace=?'], [self.namespace]
        if memory_type is not None:
            filters.append('memory_type=?')
            values.append(TypeAdapter(MemoryType).validate_python(memory_type))
        if not include_inactive:
            filters.append("status='active'")
        for term in query.casefold().split():
            filters.append('instr(search_text, ?) > 0')
            values.append(term)
        sql = 'SELECT * FROM memories WHERE ' + ' AND '.join(filters) + ' ORDER BY updated_at DESC, memory_id LIMIT ?'
        with self._connect() as db:
            return [self._record(db, row) for row in db.execute(sql, (*values, limit))]

    def ranked(self, query, *, memory_type=None, limit=5, verified_only=False):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Memory query limit must be between 1 and 100')
        if not query.strip() or not self.path.is_file():
            return []
        if memory_type is not None:
            TypeAdapter(MemoryType).validate_python(memory_type)
        with self._connect() as db:
            clauses, values = self._ranking_scope(db, memory_type, verified_only)
            rows = db.execute('SELECT * FROM memories WHERE ' + clauses, values).fetchall()
        scope = {'namespace': self.namespace, 'dataset': self.dataset, 'status': 'active'}
        documents = self._ranking_documents(rows)
        filters = {'memory_type': memory_type} if memory_type is not None else None
        hits = self.retriever.search(query, 'memories', documents=documents, top_k=limit,
                                     required_filters=scope, filters=filters)
        if not hits:
            return []
        # Neural ranking can take time. Check current permissions again before returning records.
        with self._connect() as db:
            clauses, values = self._ranking_scope(db, memory_type, verified_only)
            records = []
            for hit in hits:
                row = db.execute('SELECT * FROM memories WHERE ' + clauses + ' AND memory_id=?',
                                 [*values, hit.document.id]).fetchone()
                if row is not None:
                    records.append(self._record(db, row))
            return records

    def _ranking_scope(self, db, memory_type, verified_only):
        clauses, values = ["namespace=?", "status='active'"], [self.namespace]
        if memory_type is not None:
            clauses.append('memory_type=?')
            values.append(memory_type)
        if verified_only:
            columns = {row['name'] for row in db.execute('PRAGMA table_info(memory_sources)')}
            if 'metadata' not in columns:
                clauses.append('0')  # Schema v1 stored no verification metadata.
            else:
                clauses.append("""EXISTS (
                    SELECT 1 FROM memory_sources s WHERE s.memory_id=memories.memory_id AND s.dataset=?
                    AND json_extract(s.metadata, '$.verification')
                        IN ('abstract_match','fulltext_match','run_record','observed_search'))""")
                values.append(self.dataset)
        return ' AND '.join(clauses), values

    def _ranking_documents(self, rows):
        candidates, newest = [], {}
        for row in rows:
            payload = json.loads(row['payload'])
            match = re.fullmatch(r'(arxiv:.+)v([0-9]+)', payload.get('paper_id', ''))
            base, version = (match[1], int(match[2])) if match else (None, 0)
            if base:
                newest[base] = max(version, newest.get(base, 0))
            candidates.append((row, payload, base, version))

        def priority(candidate):
            row, _, base, version = candidate
            return base is None or newest[base] == version, row['updated_at'], row['observation_count'], row['memory_id']

        return [
            RetrievalDocument(row['memory_id'], _index_text(row, payload), 'memories',
                              {'namespace': row['namespace'], 'dataset': self.dataset, 'status': row['status'],
                               'memory_type': row['memory_type']})
            for row, payload, _, _ in sorted(candidates, key=priority, reverse=True)
        ]

    def delete(self, memory_id):
        with self._connect(write=True) as db:
            row = db.execute('SELECT 1 FROM memories WHERE namespace=? AND memory_id=?',
                             (self.namespace, memory_id)).fetchone()
            if row is None:
                raise ValueError('Memory not found in this namespace')
            db.execute('DELETE FROM memory_sources WHERE memory_id=?', (memory_id,))
            db.execute('DELETE FROM memory_events WHERE memory_id=?', (memory_id,))
            db.execute('DELETE FROM memories WHERE memory_id=?', (memory_id,))

    def set_status(self, memory_id, status):
        if status not in ('invalidated', 'superseded'):
            raise ValueError('Choose invalidated or superseded')
        with self._connect(write=True) as db:
            row = db.execute('SELECT status FROM memories WHERE namespace=? AND memory_id=?',
                             (self.namespace, memory_id)).fetchone()
            if row is None:
                raise ValueError('Memory not found in this namespace')
            if row['status'] == status:
                return False
            now = _now()
            db.execute('UPDATE memories SET status=?, updated_at=? WHERE namespace=? AND memory_id=?',
                       (status, now, self.namespace, memory_id))
            db.execute('INSERT INTO memory_events (memory_id, event_type, timestamp) VALUES (?, ?, ?)',
                       (memory_id, status, now))
            return True

    def events(self, memory_id):
        with self._connect() as db:
            rows = db.execute('''SELECT e.run_id, e.event_type, e.timestamp FROM memory_events e
                              JOIN memories m USING (memory_id) WHERE m.namespace=? AND m.memory_id=?
                              ORDER BY e.event_id''', (self.namespace, memory_id))
            return [dict(row) for row in rows]
