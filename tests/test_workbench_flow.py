"""Regression tests for the workbench review: follow-up numbering, API failures, resume and sources."""
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from models.openai_adapter import ModelAPIError, OpenAIAdapter, sanitize_error_text
from research.checkpoint import CheckpointStore
from research.deep.claims import review_claims
from research.deep.ledger import DeepLedger, ResourceBudget
from research.deep.workbench import _failure_hint, make_server
from research.deep.workbench_demo import DEMO_PAPERS, FAIL_ENV, FIXTURES, DemoWorkbench
from research.deep.workspace import paper_labels, paper_positions
from subagents.budget import RunBudget


class ParsingTests(unittest.TestCase):
    def test_paper_ordinals_cover_common_phrasings_without_false_positives(self):
        cases = {
            '第二篇用了目标被试的标签吗？': [2], '第2篇和第 3 篇': [2, 3], '第十二篇文献': [12],
            '第二十一篇': [21], '第二个论文的划分': [2], '最后一篇呢': [5],
            'Does the second paper use LOSO?': [2], 'paper 2 and the 3rd study': [2, 3],
            '第二个实验怎么做': [], '第二步怎么处理': [],
        }
        for question, expected in cases.items():
            self.assertEqual(paper_positions(question, 5), expected, question)

    def test_previous_report_labels_skip_eeg_component_names(self):
        self.assertEqual(paper_labels('[P7] 的数据集是什么'), ['P7'])
        self.assertEqual(paper_labels('论文P3用了什么划分'), ['P3'])
        self.assertEqual(paper_labels('P4 这篇的结论'), ['P4'])
        self.assertEqual(paper_labels('P300 的潜伏期和 P3 振幅'), [])


class ModelErrorTests(unittest.TestCase):
    def test_status_errors_keep_provider_detail_without_secrets(self):
        from openai import APIStatusError
        import httpx

        response = httpx.Response(404, request=httpx.Request('POST', 'https://example.test/v1/chat/completions'))
        error = APIStatusError('missing', response=response,
                               body={'error': {'code': 'model_not_found', 'message': 'No model sk-abcdefghijk exists'}})

        class Client:
            class chat:
                class completions:
                    @staticmethod
                    def create(**_):
                        raise error

        with self.assertRaises(ModelAPIError) as caught:
            OpenAIAdapter(Client(), 'demo').invoke([{'role': 'user', 'content': 'hi'}], [])
        self.assertEqual((caught.exception.kind, caught.exception.status), ('not_found', 404))
        self.assertIn('model_not_found', str(caught.exception))
        self.assertNotIn('sk-abcdefghijk', str(caught.exception))
        self.assertIn('OPENAI_BASE_URL', _failure_hint(str(caught.exception)))
        self.assertIn('OPENAI_API_KEY', _failure_hint('Deep research failed: Model API returned HTTP 401.'))
        self.assertEqual(sanitize_error_text('Bearer abcdefghijkl'), '[已隐藏]')

    def test_review_stage_does_not_publish_api_failures_as_uncertain(self):
        class Broken:
            def invoke(self, *args, **kwargs):
                raise ModelAPIError('Model API returned HTTP 503.', kind='server', status=503)

        evidence = {'E001': {'paper_id': 'P1', 'quote': 'An exact quote.'}}
        ledger = SimpleNamespace(evidence=evidence)
        builder = SimpleNamespace(build=lambda **_: SimpleNamespace(estimate=SimpleNamespace(input_tokens=10)),
                                  budget=SimpleNamespace(check=lambda _: None), counter=SimpleNamespace(count=len))
        claims = [{'claim_id': 'K001', 'statement': 'A claim.', 'claim_type': 'fact', 'evidence_ids': ['E001']}]
        with self.assertRaises(ModelAPIError):
            review_claims(Broken(), claims, ledger, RunBudget(max_total_model_calls=5), builder)

        class Garbled:
            def invoke(self, *args, **kwargs):
                return {'choices': [{'message': {'role': 'assistant', 'content': 'not json'}, 'finish_reason': 'stop'}]}

        decisions = review_claims(Garbled(), claims, ledger, RunBudget(max_total_model_calls=5), builder)
        self.assertEqual(decisions[0]['verdict'], 'uncertain')


class SearchDedupTests(unittest.TestCase):
    def test_whitespace_variants_and_narrower_repeats_reuse_one_arxiv_request(self):
        from research.arxiv_mcp import ARXIV_MCP_SOURCE
        from research.deep.providers import PaperRecord

        calls = []

        class Provider:
            last_search = {}

            def search(self, query, limit):
                calls.append((query, limit))
                return [PaperRecord(work_id=f'arxiv:2401.0000{i}', version_id=f'arxiv:2401.0000{i}v1',
                                    title=f'Paper {i}', authors=[], sources=[ARXIV_MCP_SOURCE]) for i in range(limit)]

        ledger = DeepLedger({ARXIV_MCP_SOURCE: Provider()}, None, None, ResourceBudget({'search_requests': 5}))
        first = ledger.search('EEG  fatigue ', 5, None, 'main')
        again = ledger.search('EEG fatigue', 3, None, 'main')
        self.assertEqual(len(calls), 1)
        self.assertEqual([hit['paper_id'] for hit in again], [hit['paper_id'] for hit in first[:3]])
        ledger.search('EEG fatigue', 8, None, 'main')
        self.assertEqual(len(calls), 2)


class ReplayWorkbenchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = DemoWorkbench(self.root)
        self.addCleanup(self.app.close)
        server = make_server(self.app, 0)
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.origin = f'http://127.0.0.1:{server.server_port}'
        self.http = build_opener(ProxyHandler({}))

    def api(self, url, body=None, mime='application/json'):
        request = Request(self.origin + url, data=body,
                          headers={'Origin': self.origin, 'Content-Type': mime} if body is not None else {})
        with self.http.open(request, timeout=20) as response:
            raw = response.read()
            return (json.loads(raw) if response.headers.get_content_type() == 'application/json' else raw), response.headers

    def upload(self, index):
        fixture, name = DEMO_PAPERS[index]
        return self.api('/api/documents?name=' + quote(name), (FIXTURES / fixture).read_bytes(), 'application/pdf')[0]

    def wait(self):
        deadline = monotonic() + 40
        while monotonic() < deadline:
            job = self.api('/api/state')[0]['job']
            if job['status'] != 'running':
                return job
            sleep(0.05)
        self.fail('Replay job timed out')

    def ask(self, data):
        self.api('/api/jobs', json.dumps(data).encode())
        return self.wait()

    def test_two_pdfs_compare_follow_up_second_paper_and_open_cited_pages(self):
        first, second = self.upload(0), self.upload(1)
        turn = self.ask({'task': '比较这两篇论文的实验设置，重点看数据划分和被试数量', 'local_only': True,
                         'paper_ids': [first['id'], second['id']]})
        self.assertEqual(turn['status'], 'completed', turn)
        report = self.api('/api/report?run=' + turn['report_id'])[0]
        pages = {(row['paper_id'], row['page']) for row in report['evidence'].values() if row['cited']}
        self.assertEqual(pages, {('P1', 3), ('P2', 4)})
        follow = self.ask({'task': '第二篇用了目标被试的标签吗？', 'conversation_id': turn['conversation_id'],
                           'local_only': True, 'paper_ids': [first['id'], second['id']]})
        self.assertEqual(follow['status'], 'completed', follow)
        trace = self.api(f"/api/trace?job={follow['id']}")[0]['events']
        started = next(row for row in trace if row['event'] == 'run_started')
        self.assertEqual(started['input']['focused_paper_ids'], ['P2'])
        self.assertEqual(started['input']['ordered_papers'][1]['previous_report_paper_id'], 'P2')
        report = self.api('/api/report?run=' + follow['report_id'])[0]
        cited = [row for row in report['evidence'].values() if row['cited']]
        self.assertTrue(cited)
        for row in cited:
            self.assertEqual((row['paper_id'], row['page']), ('P2', 4))
            self.assertIn('labels from the target passenger', ' '.join(row['quote'].split()))
            self.assertTrue(row['source_url'].endswith('#page=4'))
            self.assertIn(quote(second['id'], safe=''), row['source_url'])
            pdf, headers = self.api(row['source_url'].split('#')[0])
            self.assertEqual(pdf, (FIXTURES / DEMO_PAPERS[1][0]).read_bytes())
            self.assertNotIn('default-src', headers['Content-Security-Policy'])
        page = self.api('/reports?run=' + follow['report_id'])[0].decode()
        self.assertIn('打开原文第 4 页', page)
        conversation = self.api('/api/conversation?id=' + turn['conversation_id'])[0]
        self.assertEqual([item['status'] for item in conversation['turns']], ['completed', 'completed'])

    def test_api_failure_is_explained_and_resume_keeps_the_checkpoint(self):
        os.environ[FAIL_ENV] = 'reader'
        self.addCleanup(os.environ.pop, FAIL_ENV, None)
        first, second = self.upload(0), self.upload(1)
        failed = self.ask({'task': '比较这两篇论文的实验设置', 'local_only': True,
                           'paper_ids': [first['id'], second['id']]})
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('HTTP 503', failed['error'])
        self.assertIn('upstream_overloaded', failed['error_detail'])
        self.assertTrue(failed['resumable'])
        events = self.api(f"/api/trace?job={failed['id']}")[0]['events']
        reader = next(row for row in events if row['event'] == 'failed')
        self.assertEqual(reader['error_code'], 'MODEL_API_ERROR')
        self.assertTrue(any(row['event'] == 'model_failed' and row['error']['status'] == 503 for row in events))
        self.assertFalse(any(row['event'] == 'report_prepared' for row in events))
        self.app.close()
        restarted = DemoWorkbench(self.root)
        self.assertEqual(restarted.workspace.turn(failed['id'])['status'], 'failed')
        resumed = self.api('/api/jobs/resume', json.dumps({'job_id': failed['id']}).encode())[0]
        self.assertEqual(resumed['attempt'], 2)
        done = self.wait()
        self.assertEqual(done['status'], 'completed', done)
        trace = self.api(f"/api/trace?job={failed['id']}")[0]
        self.assertEqual(trace['attempts'][0]['attempt'], 1)
        self.assertIn('HTTP 503', trace['attempts'][0]['message'])
        with self.assertRaises(HTTPError) as again:
            self.api('/api/jobs/resume', json.dumps({'job_id': failed['id']}).encode())
        self.assertEqual(again.exception.code, 400)

    def test_running_turn_left_by_a_stopped_workbench_becomes_interrupted(self):
        first = self.upload(0)
        inputs, imported = self.app.workspace.prepare('测试', [first['id']], True, None, self.app.reports_root)
        self.app.workspace.start_turn('a' * 32, inputs, '测试', imported)
        DemoWorkbench(self.root)
        turn = self.app.workspace.turn('a' * 32)
        self.assertEqual(turn['status'], 'interrupted')
        self.assertIn('断点', turn['error'])

    def test_native_report_with_pending_memory_commit_remains_resumable(self):
        first = self.upload(0)
        inputs, imported = self.app.workspace.prepare('核对论文', [first['id']], True, None, self.app.reports_root)
        job = 'f' * 32
        report_id = f'session-{job}'
        self.app.workspace.start_turn(job, inputs, '核对论文', imported)
        store = CheckpointStore(self.app.sessions_root / f'{job}.sqlite')
        snapshot = {'mode': 'deep', 'engine': 'deepseek-harness', 'report_id': report_id, 'memory_pending': True}
        store.create(snapshot)
        folder = self.app.reports_root / report_id
        folder.mkdir(parents=True)
        (folder / 'report.md').write_text('# 论文报告', encoding='utf-8')
        self.app.workspace.recover_interrupted(self.app.sessions_root, self.app.reports_root)
        self.assertEqual(self.app.workspace.turn(job)['status'], 'interrupted')
        self.app.workspace.restart_turn(job)
        snapshot.pop('memory_pending')
        store.save(snapshot)
        self.app.workspace.recover_interrupted(self.app.sessions_root, self.app.reports_root)
        self.assertEqual(self.app.workspace.turn(job)['report_id'], report_id)

    def test_duplicate_upload_is_flagged_and_model_info_hides_the_key(self):
        first = self.upload(0)
        again = self.upload(0)
        self.assertEqual(first['id'], again['id'])
        self.assertTrue(again['duplicate'])
        info = self.api('/api/model')[0]
        self.assertTrue(info['replay'])
        self.assertNotIn('OPENAI_API_KEY', json.dumps(info))


if __name__ == '__main__':
    unittest.main()
