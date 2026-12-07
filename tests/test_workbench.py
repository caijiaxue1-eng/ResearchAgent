import json
import unittest
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from pydantic import ValidationError

from research.deep.agents import DeepSubAgents, SearchAnswer, deep_roles
from research.deep.workbench import Workbench, _failure_hint, make_server
from subagents.trace import preview
from tools.registry import ToolExecutionError


class FixtureWorkbench(Workbench):
    def _command(self, *args, **kwargs):
        kwargs.pop('workspace_input', None)
        command = super()._command(*args, **kwargs)
        start = command.index('--provider')
        command[start:start + 5] = ['--demo-deep-research']
        return command[:-2]


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workbench = FixtureWorkbench(folder.name)
        self.addCleanup(self.workbench.close)
        self.server = make_server(self.workbench, 0)
        self.addCleanup(self.server.server_close)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)
        self.origin = f'http://127.0.0.1:{self.server.server_port}'
        self.http = build_opener(ProxyHandler({}))

    def get(self, path):
        with self.http.open(self.origin + path, timeout=3) as response:
            return response.read().decode()

    def post(self, options, origin=None):
        headers = {'Origin': self.origin if origin is None else origin, 'Content-Type': 'application/json'}
        request = Request(self.origin + '/api/jobs', data=json.dumps(options).encode(), headers=headers)
        with self.http.open(request, timeout=3) as response:
            self.assertEqual(response.status, 202)
            return json.load(response)

    def test_offline_task_progress_history_and_report(self):
        page = self.get('/')
        self.assertIn('研究工作台', page)
        self.assertIn('模型设置', page)
        self.assertIn('arXiv 检索上限', page)
        self.assertNotIn('离线演示', page)
        self.assertEqual(json.loads(self.get('/api/reports')), [])
        budgets = {'max_metadata_requests': 24, 'max_pdfs': 3}
        self.assertEqual(self.post({'task': '核对检索结果', 'memory': True, **budgets})['status'], 'running')
        deadline = monotonic() + 20
        while monotonic() < deadline:
            snapshot = json.loads(self.get('/api/state'))
            if snapshot['job']['status'] != 'running':
                break
            sleep(0.05)
        self.assertEqual(snapshot['job']['status'], 'completed')
        self.assertEqual(snapshot['job']['reached'], ['plan', 'search', 'read', 'review', 'report'])
        self.assertIn('register_evidence', {event.get('tool') for event in snapshot['events']})
        saved, = json.loads(self.get('/api/reports'))
        self.assertEqual(saved['id'], snapshot['job']['report_id'])
        self.assertEqual(saved['citations'], 1)
        report = self.get('/reports?run=' + saved['id'])
        self.assertIn('href="#E001"', report)
        self.assertIn('href="/">返回工作台', report)
        usage_path = self.workbench.reports_root / saved['id'] / 'usage.json'
        limits = json.loads(usage_path.read_text(encoding='utf-8'))['research']['limits']
        self.assertEqual(limits['metadata_requests'], 24)
        self.assertEqual(limits['pdf_downloads'], 3)
        live = json.loads(self.get('/api/trace'))
        history = json.loads(self.get('/api/trace?run=' + saved['id']))
        self.assertEqual(live['events'], history['events'])
        tool = next(row for row in history['events'] if row.get('tool') == 'search_papers' and row['event'] == 'tool_result')
        self.assertIn('query', tool['input'])
        self.assertTrue(tool['output'])
        handoff = next(row for row in history['events'] if row['event'] == 'delegated' and row['agent_type'] == 'reader')
        self.assertIn('objective', handoff['input'])
        self.assertEqual(history['events'][-1]['event'], 'report_prepared')
        self.assertTrue(history['events'][-1]['output']['evidence_ids'])
        cursor = history['events'][2]['sequence']
        later = json.loads(self.get('/api/trace?run=' + saved['id'] + '&after=' + str(cursor)))
        self.assertEqual(later['events'], history['events'][3:])

    def test_task_submission_requires_same_origin_and_valid_settings(self):
        with self.assertRaises(HTTPError) as forbidden:
            self.post({'mode': 'demo'}, origin='https://example.org')
        self.assertEqual(forbidden.exception.code, 403)
        with self.assertRaises(HTTPError) as invalid:
            self.post({'mode': 'live', 'task': '   '})
        self.assertEqual(invalid.exception.code, 400)
        with self.assertRaises(HTTPError) as removed:
            self.post({'mode': 'demo', 'task': '测试'})
        self.assertEqual(removed.exception.code, 400)
        with self.assertRaises(HTTPError) as invalid_budget:
            self.post({'mode': 'live', 'task': '题目', 'max_metadata_requests': True})
        self.assertEqual(invalid_budget.exception.code, 400)
        self.assertIsNone(json.loads(self.get('/api/state'))['job'])

    def test_real_task_selects_arxiv_mcp(self):
        command = Workbench._command(self.workbench, 'test', '驾驶员疲劳', 'bm25', False,
                                     {'max_search_requests': 6})
        self.assertEqual(command[command.index('--paper-sources') + 1], 'arxiv-mcp')
        self.assertEqual(command[command.index('--max-search-requests') + 1], '6')
        self.assertEqual(command[-2:], ['--', '驾驶员疲劳'])


class TraceAndSearchTests(unittest.TestCase):
    def test_searcher_accepts_observed_gap_alias_without_relaxing_evidence(self):
        answer = {'summary': '候选论文', 'paper_ids': [], 'candidates': [], 'coverage_gaps': ['少一项'], 'evidence_ids': []}
        parsed = SearchAnswer.model_validate(answer)
        self.assertEqual(parsed.unresolved_questions, ['少一项'])
        with self.assertRaises(ValidationError):
            SearchAnswer.model_validate(answer | {'evidence_ids': ['E001']})

    def test_trace_projection_and_model_failure_have_readable_details(self):
        view = preview({'query': 'Bearer PRIVATE-TOKEN', 'api_key': 'example', 'text': 'a' * 2000})
        self.assertEqual(view['query'], '[已隐藏]')
        self.assertNotIn('api_key', view)
        self.assertIn('截取', view['text'])
        self.assertIn('HTTP 503', _failure_hint('Deep research failed: Model API returned HTTP 503.'))

    def test_last_subtask_is_available_for_the_first_reviewer(self):
        ledger = SimpleNamespace(papers={'P1': {}})
        manager = DeepSubAgents(deep_roles(scoped=True), None, ledger, 'parent', {'max_subagent_tasks': 3})
        manager.reserve_reviewer_slot = True
        manager.tasks = {'task-001': {'task': {'agent_type': 'searcher'}},
                         'task-002': {'task': {'agent_type': 'reader'}}}
        with self.assertRaisesRegex(ToolExecutionError, 'reserved for the reviewer'):
            manager.run('reader', 'Read another section', ['P1'])
        self.assertEqual(len(manager.tasks), 2)
