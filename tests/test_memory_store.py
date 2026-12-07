import json
import os
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.models import MemoryDraft, MemorySource, SemanticPayload, evidence_digest
from memory.store import MemoryStore
from research.memory_demo import DEMO_RUN, demo_drafts, run_demo


PROJECT = Path(__file__).resolve().parents[1]


def arxiv_record(run, *, paper_id='arxiv:2310.08560v2', quote='Demonstration excerpt.'):
    return MemoryDraft(title='Research example', content='Memory retrieval', tags=['知识记忆'],
                       payload=SemanticPayload(memory_type='semantic', paper_id=paper_id, quote=quote),
                       sources=[MemorySource(dataset='research', source_run_id=run, source_type='abstract',
                                             stable_source_id=paper_id, evidence_hash=evidence_digest(quote))])


class MemoryStoreTests(unittest.TestCase):
    def test_deduplicates_observations_and_keeps_paper_versions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'memory.sqlite'
            store = MemoryStore(path)
            first = store.upsert(arxiv_record('run-a'))
            self.assertEqual(store.upsert(arxiv_record('run-a')), first)
            self.assertEqual(store.upsert(arxiv_record('run-b')), first)
            self.assertNotEqual(store.upsert(arxiv_record('run-c', paper_id='arxiv:2310.08560v1')), first)
            self.assertNotEqual(store.upsert(arxiv_record('run-d', quote='A separate excerpt.')), first)
            reopened = MemoryStore(path)
            record = reopened.get(first)
            self.assertEqual(record.observation_count, 2)
            self.assertEqual([source.source_run_id for source in record.sources], ['run-a', 'run-b'])
            self.assertEqual([event['event_type'] for event in reopened.events(first)], ['created', 'observed'])
            self.assertEqual(len(reopened.search('知识记忆 RETRIEVAL')), 3)

    def test_namespace_and_fixture_db_markers_isolate_data(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'memory.sqlite'
            store = MemoryStore(path, namespace='alpha')
            first = store.upsert(arxiv_record('run-a'))
            other = MemoryStore(path, namespace='beta')
            self.assertIsNone(other.get(first))
            self.assertEqual(other.events(first), [])
            self.assertEqual(other.search(), [])
            with self.assertRaisesRegex(ValueError, 'Memory not found'):
                other.set_status(first, 'invalidated')
            self.assertNotEqual(other.upsert(arxiv_record('run-a')), first)
            with self.assertRaisesRegex(ValueError, 'Memory dataset mismatch'):
                run_demo(MemoryStore(path, namespace='alpha', dataset='fixture'))
            with self.assertRaisesRegex(ValueError, 'source dataset'):
                store.upsert(demo_drafts()[0])
            self.assertEqual(store.get(first).status, 'active')

    def test_run_commit_is_atomic_and_retryable(self):
        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / 'memory.sqlite')
            store.upsert(arxiv_record('earlier'))
            changed = arxiv_record('run-a', quote='New excerpt.')
            with self.assertRaisesRegex(ValueError, 'Source run ID'):
                store.commit_run('run-a', [changed, arxiv_record('unrelated')], extractor_version='v1')
            self.assertEqual(len(store.search()), 1)
            self.assertTrue(store.commit_run('run-a', [changed], extractor_version='v1'))
            self.assertFalse(store.commit_run('run-a', [changed], extractor_version='v2'))
            new, = [record for record in store.search() if record.payload.quote == 'New excerpt.']
            self.assertEqual(new.observation_count, 1)
            self.assertEqual(len(store.events(new.memory_id)), 1)

    def test_concurrent_replays_commit_one_observation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'memory.sqlite'
            def write(_):
                return MemoryStore(path, dataset='fixture').commit_run(DEMO_RUN, demo_drafts(), extractor_version='test-v1')
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(write, range(4)))
            self.assertEqual(sum(results), 1)
            records = MemoryStore(path, dataset='fixture').search()
            self.assertEqual(len(records), 3)
            self.assertTrue(all(record.observation_count == 1 for record in records))

    def test_invalidation_does_not_hide_history_or_auto_reactivate(self):
        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / 'memory.sqlite')
            memory_id = store.upsert(arxiv_record('run-a'))
            self.assertTrue(store.set_status(memory_id, 'invalidated'))
            self.assertFalse(store.set_status(memory_id, 'invalidated'))
            self.assertEqual(store.upsert(arxiv_record('run-b')), memory_id)
            self.assertEqual(store.search(), [])
            self.assertEqual(store.search(include_inactive=True)[0].status, 'invalidated')
            self.assertEqual(store.get(memory_id).observation_count, 2)

    def test_research_db_requires_stable_paper_versions_and_matching_digest(self):
        with self.assertRaises(ValueError):
            arxiv_record('run-a', paper_id='P1')
        with self.assertRaises(ValueError):
            arxiv_record('run-a', paper_id='arxiv:2310.08560')
        values = arxiv_record('run-a').model_dump()
        values['payload']['quote'] = 'Mismatched text.'
        with self.assertRaisesRegex(ValueError, 'quote digest'):
            MemoryDraft.model_validate(values)

    def test_memory_store_does_not_modify_checkpoint_sqlite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.sqlite'
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute('CREATE TABLE checkpoint (id INTEGER PRIMARY KEY)')
            store = MemoryStore(path)
            with self.assertRaisesRegex(ValueError, 'not a research memory store'):
                store.upsert(arxiv_record('run-a'))
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(),
                                 [('checkpoint',)])

    def test_cli_persistence_and_source_inspection_in_separate_processes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.sqlite'
            def cli(*args):
                return subprocess.run([sys.executable, 'main.py', '--memory-db', str(path), *args], cwd=PROJECT,
                                      check=True, capture_output=True, text=True, encoding='utf-8',
                                      env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, timeout=20).stdout
            first = json.loads(cli('--demo-memory'))
            self.assertTrue(first['committed'])
            self.assertFalse(json.loads(cli('--demo-memory'))['committed'])
            records = json.loads(cli('--search-memory', '检索', '--memory-dataset', 'fixture', '--memory-type', 'semantic'))
            record, = records['memories']
            inspected = json.loads(cli('--show-memory', record['memory_id'], '--memory-dataset', 'fixture'))
            self.assertEqual(inspected['record']['sources'][0]['source_run_id'], DEMO_RUN)
            self.assertEqual(inspected['record']['observation_count'], 1)
            self.assertEqual(inspected['events'][0]['event_type'], 'created')
