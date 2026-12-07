import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.checkpoint import CheckpointStore
from research.fixture import FixtureClient, ResearchMock
from research.service import run_research


class CheckpointTests(unittest.TestCase):
    def test_resume_in_new_process(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'session.sqlite'
            output = Path(directory) / 'reports'

            def cli(*args):
                return subprocess.run([sys.executable, 'main.py', *map(str, args)], cwd=project,
                                      check=True, capture_output=True, text=True).stdout

            paused = cli('--session', checkpoint, '--pause-after-batches', 2, '--output', output,
                         '--min-cited-papers', 3)
            self.assertIn('2 tool batches saved, 2 papers read', paused)
            self.assertFalse(output.exists())
            state = CheckpointStore(checkpoint).load()
            self.assertEqual(state['evidence']['read_ids'], ['P1', 'P2'])
            messages = state['runtime']['messages']
            self.assertEqual([call['id'] for call in messages[-3]['tool_calls']],
                             [message['tool_call_id'] for message in messages[-2:]])

            resumed = cli('--resume', checkpoint, '--trace')
            self.assertIn('read3 read_paper', resumed)
            self.assertNotIn('[Tool Call] search1', resumed)
            self.assertNotIn('[Tool Call] read1', resumed)
            self.assertNotIn('[Tool Call] read2', resumed)
            run, = output.iterdir()
            evidence = json.loads((run / 'evidence.json').read_text(encoding='utf-8'))
            self.assertEqual(evidence['read_ids'], ['P1', 'P2', 'P3'])
            self.assertEqual(evidence['cited_ids'], ['P1', 'P2', 'P3'])
            self.assertEqual(len(evidence['queries']), 1)
            self.assertNotIn('[Tool Call]', cli('--resume', checkpoint, '--trace'))
            self.assertEqual(list(output.iterdir()), [run])

    def test_saved_answer_recovers_after_output_failure(self):
        class NoModel:
            def invoke(self, *args):
                raise AssertionError('A saved final answer should skip another model call')

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'session.sqlite'
            output = Path(directory) / 'reports'
            with patch('research.service.save_run', side_effect=OSError('interrupted report write')):
                with self.assertRaises(OSError):
                    run_research(ResearchMock(), FixtureClient(), 'task', output, store=CheckpointStore(path))
            store = CheckpointStore(path)
            saved = store.load()
            self.assertTrue(saved['runtime']['answer'])
            run = run_research(NoModel(), FixtureClient(), **saved['settings'], store=store, saved=saved)
            self.assertTrue((run / 'report.md').is_file())

    def test_concurrent_writer_cannot_overwrite_newer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'session.sqlite'
            first = CheckpointStore(path)
            other = CheckpointStore(path)
            first.create({'step': 0})
            self.assertEqual(other.load(), {'step': 0})
            first.save({'step': 1})
            with self.assertRaisesRegex(RuntimeError, 'another process'):
                other.save({'step': 2})
            self.assertEqual(other.load(), {'step': 1})
