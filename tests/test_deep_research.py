import json
import socket
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
try:
    from pypdf import PdfWriter
except ImportError as exc:
    raise unittest.SkipTest('Install requirements-research.txt for the V0.9 tests') from exc

from context.budget import ContextBudget
from context.builder import ContextBuilder
from memory.models import MemoryDraft, SemanticPayload
from memory.store import MemoryStore
from models.openai_adapter import OpenAIAdapter
from research.checkpoint import CheckpointStore, ResearchPaused
from research.deep.claims import validate_answer
from research.deep.cli import _sources
from research.deep.demo import ABSTRACT, FIXTURE, RESULT, TASK, DeepDemoModel, DemoDownloader, DemoProvider, _answer, _request
from research.deep.documents import DocumentStore, PDFDownloader, digest, make_chunks, open_pdf_downloader, parse_pdf, retrieve
from research.deep.evaluate import demo_settings, evaluate
from research.deep.ledger import DeepLedger, ResourceBudget, build_registry
from research.deep.providers import ArxivProvider, OpenAlexProvider, PaperCatalog, openalex_record
from research.deep.session import run_deep
from test_memory_store import arxiv_record
from tools.registry import ToolExecutionError


PROJECT = Path(__file__).resolve().parents[1]
PUBLIC = [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('1.1.1.1', 443))]
PRIVATE = [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 443))]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fixture_providers():
    return {name: DemoProvider(name) for name in ('arxiv', 'openalex')}


def seen(ledger, actor, value):
    ledger.observe_context(actor, [{'role': 'tool', 'content': json.dumps({'ok': True, 'result': value})}])


class MarkdownDraftModel(DeepDemoModel):
    draft = '## 合成实验简报\n检索得分为 75%，按近因选择得分为 60%。（E001）\n'

    def __init__(self, *, bad_repair=False):
        super().__init__()
        self.bad_repair = bad_repair
        self.repair_inputs = []
        self.review_ids = []

    def invoke(self, messages, tools):
        system = messages[0]['content']
        if system.startswith('Repair a research report draft'):
            self.repair_inputs.append(json.loads(messages[1]['content']))
            repaired = _answer({
                'title': '合成实验简报',
                'claims': [
                    {'statement': '在合成基准中检索得分为 75%。', 'claim_type': 'fact', 'evidence_ids': ['E001']},
                    {'statement': '无授权来源的结果。', 'claim_type': 'fact', 'evidence_ids': ['E099']},
                ],
                'limitations': ['仅涵盖合成数据。'],
            })
            if self.bad_repair:
                repaired['choices'][0]['message']['content'] = self.draft
            return repaired
        response = super().invoke(messages, tools)
        if system.startswith('You review whether'):
            self.review_ids.extend(json.loads(messages[1]['content']))
        elif response['choices'][0]['finish_reason'] == 'stop':
            response['choices'][0]['message']['content'] = self.draft
        return response


class ProviderTests(unittest.TestCase):
    def test_normalization_merges_exact_arxiv_version_and_keeps_other_versions(self):
        def raw(ident, doi='10.48550/arXiv.2310.08560'):
            return {'id': 'https://openalex.org/W2000', 'doi': 'https://doi.org/' + doi,
                    'title': 'A title', 'publication_date': '2024-11-01',
                    'abstract_inverted_index': {'word': [1], 'First': [0]},
                    'primary_location': {'landing_page_url': 'https://arxiv.org/abs/' + ident}}

        class Client:
            def search(self, query, limit):
                assert query == 'id:2310.08560v2'
                return [{'arxiv_id': '2310.08560v2', 'title': 'A title', 'abstract': 'First word',
                         'authors': ['Author'], 'published': '2024-11-01', 'doi': '10.1234/journal'}]

        catalog = PaperCatalog()
        api = ArxivProvider(Client()).get_paper('arxiv:2310.08560v2')
        openalex = openalex_record(raw('2310.08560v2'))
        self.assertEqual(openalex.abstract, 'First word')
        self.assertEqual(catalog.add(api), catalog.add(openalex))
        self.assertEqual(catalog.papers['P1'].sources, ['arxiv', 'openalex'])
        older = catalog.add(openalex_record(raw('2310.08560v1')))
        self.assertEqual(catalog.papers[older].work_id, api.work_id)
        official = catalog.add(openalex_record(raw('2310.08560v2', '10.1234/journal')))
        self.assertNotEqual(official, 'P1')
        self.assertEqual(catalog.papers[official].work_id, api.work_id)
        self.assertNotEqual(catalog.papers[official].version_id, api.version_id)

    def test_openalex_auth_query_and_version_specific_pdf(self):
        def serve(request):
            self.assertEqual(request.url.host, 'api.openalex.org')
            self.assertEqual(request.headers['authorization'], 'Bearer test-key')
            self.assertEqual(request.url.params['search'], 'agent memory')
            return httpx.Response(200, json={'results': [{'id': 'https://openalex.org/W20',
                'title': 'Example', 'doi': 'https://doi.org/10.1234/Demo', 'primary_location': {
                    'version': 'publishedVersion'}, 'best_oa_location': {'is_oa': True, 'version': 'acceptedVersion',
                    'pdf_url': 'https://arxiv.org/pdf/2310.08560v2'}}]})

        with httpx.Client(transport=httpx.MockTransport(serve)) as http:
            result, = OpenAlexProvider(http, api_key='test-key').search('all:"agent memory"', 1)
        self.assertIsNone(result.pdf_url)
        self.assertEqual(result.version_id, 'doi:10.1234/demo')


class DocumentTests(unittest.TestCase):
    def test_pdf_proxy_resolves_approved_hosts_and_checks_redirects(self):
        paper = DemoProvider('arxiv').get_paper('fixture:demo')
        raw = FIXTURE.read_bytes()
        requests = []

        def serve(request):
            requests.append(str(request.url))
            if request.url.path.endswith('blocked'):
                return httpx.Response(302, headers={'Location': 'https://127.0.0.1/private'})
            return httpx.Response(200, stream=httpx.ByteStream(raw))

        http = httpx.Client(transport=httpx.MockTransport(serve))
        with patch('research.deep.documents.httpx.Client', return_value=http) as client:
            with patch('research.deep.documents.socket.getaddrinfo', side_effect=socket.gaierror) as resolver:
                with open_pdf_downloader('http://127.0.0.1:7890') as downloader:
                    self.assertEqual(downloader.download(paper, ResourceBudget()), (raw, paper.pdf_url))
                    blocked = paper.model_copy(update={'pdf_url': 'https://arxiv.org/pdf/blocked'})
                    with self.assertRaises(ToolExecutionError) as exc:
                        downloader.download(blocked, ResourceBudget())
                resolver.assert_not_called()
            self.assertEqual(exc.exception.code, 'PDF_URL_DENIED')
            self.assertEqual(str(client.call_args.kwargs['proxy'].url), 'http://127.0.0.1:7890')
            self.assertFalse(client.call_args.kwargs['trust_env'])
        self.assertEqual(requests, [paper.pdf_url, blocked.pdf_url])

    def test_pdf_downloader_uses_configured_ca_with_explicit_proxy(self):
        with patch.dict('os.environ', {'SSL_CERT_FILE': 'custom-ca.pem', 'SSL_CERT_DIR': ''}), (
                patch('research.deep.documents.ssl.create_default_context')) as context, (
                patch('research.deep.documents.httpx.Client')) as client:
            with open_pdf_downloader('http://127.0.0.1:7890'):
                pass
        context.assert_called_once_with(cafile='custom-ca.pem', capath=None)
        self.assertIs(client.call_args.kwargs['verify'], context.return_value)
        self.assertFalse(client.call_args.kwargs['trust_env'])

    def test_direct_pdf_reports_local_dns_failure(self):
        paper = DemoProvider('arxiv').get_paper('fixture:demo')
        with patch('research.deep.documents.socket.getaddrinfo', side_effect=socket.gaierror):
            with open_pdf_downloader() as downloader, self.assertRaises(ToolExecutionError) as exc:
                downloader.download(paper, ResourceBudget())
        self.assertEqual(exc.exception.code, 'PDF_DNS')
        self.assertIn('RESEARCH_PDF_PROXY', str(exc.exception))

    def test_download_from_supported_publishers(self):
        raw = FIXTURE.read_bytes()
        paper = DemoProvider('arxiv').get_paper('fixture:demo')

        def serve(request):
            self.assertEqual(request.url.scheme, 'https')
            return httpx.Response(200, stream=httpx.ByteStream(raw))

        with httpx.Client(transport=httpx.MockTransport(serve)) as http:
            downloader = PDFDownloader(http, resolver=lambda *a, **kw: PUBLIC)
            for url in ('https://www.mdpi.com/example/pdf',
                        'https://downloads.hindawi.com/journals/example.pdf',
                        'https://www.nature.com/articles/example.pdf'):
                with self.subTest(url=url):
                    record = paper.model_copy(update={'pdf_url': url})
                    self.assertEqual(downloader.download(record, ResourceBudget()), (raw, url))

    def test_download_validation_and_redirect(self):
        requests = []

        def serve(request):
            requests.append(str(request.url))
            if request.url.host == 'arxiv.org':
                return httpx.Response(302, headers={'Location': 'https://127.0.0.1/private'})
            self.fail('Blocked redirect must not be requested')

        paper = DemoProvider('arxiv').get_paper('fixture:demo')
        budget = ResourceBudget()
        with httpx.Client(transport=httpx.MockTransport(serve)) as http:
            downloader = PDFDownloader(http, resolver=lambda *a, **kw: PUBLIC)
            with self.assertRaisesRegex(ToolExecutionError, 'public academic host'):
                downloader.download(paper, budget)
            downloader = PDFDownloader(http, resolver=lambda *a, **kw: PRIVATE)
            with self.assertRaisesRegex(ToolExecutionError, 'public academic host'):
                downloader.download(paper, budget)
        self.assertEqual(len(requests), 1)
        self.assertEqual(budget.used['pdf_downloads'], 1)

    def test_only_a_validated_download_uses_an_attempt(self):
        requests = []
        raw = FIXTURE.read_bytes()

        def serve(request):
            requests.append(str(request.url))
            if len(requests) == 1:
                raise httpx.ConnectError('Transient error', request=request)
            return httpx.Response(200, stream=httpx.ByteStream(raw))

        paper = DemoProvider('arxiv').get_paper('fixture:demo')
        rejected = paper.model_copy(update={'pdf_url': 'https://unsupported.example/paper.pdf'})
        budget = ResourceBudget({'pdf_downloads': 1})
        with httpx.Client(transport=httpx.MockTransport(serve)) as http:
            downloader = PDFDownloader(http, resolver=lambda *a, **kw: PUBLIC)
            with self.assertRaises(ToolExecutionError) as denied:
                downloader.download(rejected, budget)
            self.assertEqual(denied.exception.code, 'PDF_URL_DENIED')
            self.assertEqual(budget.remaining('pdf_downloads'), 1)
            self.assertEqual(requests, [])

            self.assertEqual(downloader.download(paper, budget), (raw, paper.pdf_url))
            self.assertEqual(budget.remaining('pdf_downloads'), 0)
            with self.assertRaises(ToolExecutionError) as exceeded:
                downloader.download(paper, budget)
            self.assertEqual(exceeded.exception.code, 'RESEARCH_BUDGET')
        self.assertEqual(requests, [paper.pdf_url, paper.pdf_url])

    def test_reject_wrong_format_and_file_beyond_remaining_budget(self):
        paper = DemoProvider('arxiv').get_paper('fixture:demo')
        for raw, ceiling, code in [(b'<html></html>', 100, 'PDF_FORMAT'), (b'%PDF-1234567', 5, 'PDF_SIZE')]:
            def serve(request):
                return httpx.Response(200, stream=httpx.ByteStream(raw), headers={'content-length': str(len(raw))})
            with httpx.Client(transport=httpx.MockTransport(serve)) as http:
                with self.assertRaises(ToolExecutionError) as raised:
                    PDFDownloader(http, resolver=lambda *a, **kw: PUBLIC).download(
                        paper, ResourceBudget({'download_bytes': ceiling}))
                self.assertEqual(raised.exception.code, code)

    def test_parser_spans_ranking_and_scanned_fallback(self):
        pages = parse_pdf(FIXTURE.read_bytes(), 3)
        chunks = make_chunks(pages)
        hits = retrieve(chunks, 'retrieval recency 75', 'results', 5)
        best = hits[0]
        self.assertEqual(best['page_number'], 2)
        quote = pages[1][best['start_offset']:best['end_offset']]
        self.assertIn(RESULT, quote)
        self.assertEqual(best['content_hash'], digest(quote))
        localized = make_chunks(['研究结果\n检索式记忆方法在实验中得到更高得分。'])
        self.assertEqual(len(retrieve(localized, '检索式记忆', None, 1)), 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'scan.pdf'
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with path.open('wb') as stream:
                writer.write(stream)
            with self.assertRaisesRegex(ToolExecutionError, 'text layer'):
                parse_pdf(path.read_bytes(), 8)


class DeepAcceptanceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.settings = demo_settings(self.root)
        self.downloader = DemoDownloader()
        self.providers = fixture_providers()
        self.docstore = DocumentStore(self.settings['document_db'], self.settings['document_root'], 'fixture')

    def run_demo(self, *, model=None, **options):
        params = {'settings': self.settings, 'child_model_for': lambda role, task: DeepDemoModel(role)}
        return run_deep(model or DeepDemoModel(exaggerated=True), self.providers, self.downloader, **(params | options))

    def test_fulltext_review_and_independent_budget(self):
        settings = self.settings | {'enable_claim_review': True, 'enable_subagents': True}
        run = self.run_demo(settings=settings)
        evidence = read(run / 'evidence.json')
        self.assertEqual(evidence['status'], 'completed')
        self.assertEqual(evidence['cited_evidence_ids'], ['E001'])
        source = evidence['records']['E001']
        self.assertEqual(source['page_number'], 2)
        self.assertEqual(source['extracted_by'], 'task-002')
        self.assertEqual(source['quote'], RESULT)
        self.assertEqual(evidence['papers']['P1']['sources'], ['arxiv', 'openalex'])
        self.assertEqual(evidence['used']['search_requests'], 2)
        self.assertEqual(evidence['used']['pdf_downloads'], 1)
        self.assertTrue(any(record['action'] == 'evidence_cited' for record in evidence['provenance']))
        self.assertIn('[P1][E001]', (run / 'report.md').read_text('utf-8'))
        self.assertNotIn('所有任务上都提高了 50%', (run / 'report.md').read_text('utf-8'))
        reviews = read(run / 'claim_reviews.json')
        self.assertEqual([(item['verdict'], item['reviewer_task_id']) for item in reviews],
                         [('supported', 'task-003'), ('unsupported', 'task-003')])
        self.assertEqual(reviews[-1]['next_action'], 'rewrite')
        tasks = read(run / 'subagent_tasks.json')
        self.assertEqual([(item['task']['agent_type'], item['status']) for item in tasks],
                         [('searcher', 'completed'), ('reader', 'completed'), ('reviewer', 'completed')])
        self.assertEqual(tasks[0]['result']['candidates'][0]['paper_id'], 'P1')
        self.assertNotIn('claim-reviewer', read(run / 'usage.json')['actors'])

    def test_arxiv_mcp_budget_finalizes_already_read_evidence(self):
        self.assertEqual(_sources(None), ['arxiv-mcp'])
        paper = {'arxiv_id': '2310.08560v2', 'title': 'Synthetic retrieval',
                 'authors': ['Fixture'], 'abstract': ABSTRACT, 'published': '2024-01-01'}
        client = SimpleNamespace(search=lambda query, limit: [paper])
        providers = {'arxiv-mcp': ArxivProvider(client, source='arxiv-mcp')}

        class NeedsFinalization(DeepDemoModel):
            def invoke(self, messages, tools):
                if messages[0]['content'].startswith('Finish a research report'):
                    payload = json.loads(messages[1]['content'])
                    evidence_id, = payload['available_evidence']
                    return _answer({'title': '阶段性报告', 'limitations': [],
                                    'claims': [{'statement': '合成基准中检索得分为 75%。',
                                                'claim_type': 'fact', 'evidence_ids': [evidence_id]}]})
                if messages[-1].get('tool_call_id') == 'evidence-read':
                    return _request('extra', 'search_papers', query='extra', limit=1)
                return super().invoke(messages, tools)

        settings = self.settings | {'max_steps': 8, 'enable_claim_review': True}
        run = run_deep(NeedsFinalization(), providers, self.downloader, settings=settings)
        evidence = read(run / 'evidence.json')
        usage = read(run / 'usage.json')
        self.assertEqual(evidence['status'], 'completed')
        self.assertEqual(evidence['queries'][0]['source'], 'arxiv-mcp')
        self.assertEqual(evidence['cited_evidence_ids'], ['E001'])
        self.assertEqual(evidence['documents']['P1']['version_id'], 'arxiv:2310.08560v2')
        self.assertEqual([row['query'] for row in evidence['queries']], ['synthetic retrieval benchmark'])
        self.assertEqual(usage['answer_repair']['trigger'], 'budget')
        self.assertEqual(usage['actors']['answer-finalize']['model_calls'], 1)
        self.assertEqual(read(run / 'claim_reviews.json')[0]['verdict'], 'supported')

    def test_changed_claim_gets_fresh_final_review(self):
        class RevisedModel(DeepDemoModel):
            def invoke(self, messages, tools):
                response = super().invoke(messages, tools)
                if messages[-1].get('tool_call_id') == 'claim-delegate':
                    message = response['choices'][0]['message']
                    output = json.loads(message['content'])
                    output['claims'][-1]['statement'] = '该合成试验中，两种方法的得分相差 15 个百分点。'
                    message['content'] = json.dumps(output)
                return response

        run = self.run_demo(model=RevisedModel(exaggerated=True),
                            settings=self.settings | {'enable_claim_review': True, 'enable_subagents': True})
        original, revised = read(run / 'claim_reviews.json')
        self.assertEqual(original['reviewer_task_id'], 'task-003')
        self.assertNotIn('reviewer_task_id', revised)
        self.assertEqual(revised['claim_id'], 'K003')
        self.assertEqual(read(run / 'usage.json')['actors']['claim-reviewer']['model_calls'], 1)

    def test_report_groups_topics_and_recovers_only_rechecked_claims(self):
        supported_text = '合成基准中，检索得分为 75%，近因基线得分为 60%。'
        unverified_text = '合成基准中，另一个未记录的方法得分为 93%。'
        original_text = supported_text + '因此所有任务都能获益。'

        class PartlySupportedModel(DeepDemoModel):
            def invoke(self, messages, tools):
                system = messages[0]['content']
                if not tools and system.startswith('Recover the useful'):
                    data = json.loads(messages[1]['content'])
                    assert set(data['available_evidence']) == {'E001'}
                    return _answer({'rewrites': [
                        {'claim_id': 'K001', 'statement': supported_text, 'evidence_ids': ['E001']},
                        {'claim_id': 'K003', 'statement': unverified_text, 'evidence_ids': ['E001']},
                        {'claim_id': 'K004', 'statement': '未经许可的引用。', 'evidence_ids': ['E999']},
                    ]})
                if not tools and system.startswith('You review whether'):
                    targets = json.loads(messages[1]['content'])
                    verdicts = {supported_text: 'supported', unverified_text: 'unsupported'}
                    reviews = [{'claim_id': cid, 'reason': '核对合成原文。', 'evidence_ids': ['E001'],
                                'verdict': verdicts.get(item['claim']['statement'], 'partially_supported')}
                               for cid, item in targets.items()]
                    return _answer({'reviews': reviews})
                response = super().invoke(messages, tools)
                if messages[-1].get('tool_call_id') == 'evidence-read':
                    claim = {'claim_type': 'fact', 'topic': '评测设置与结果', 'evidence_ids': ['E001']}
                    message = response['choices'][0]['message']
                    draft = json.loads(message['content'])
                    draft['claims'][0] = claim | {'statement': original_text}
                    draft['claims'].extend([
                        claim | {'statement': '测试中另有一种方法得分更高。'},
                        claim | {'statement': '作者报告了另一份数据集的结果。'},
                    ])
                    message['content'] = json.dumps(draft)
                return response

        store = CheckpointStore(self.root / 'report-topics.sqlite')
        run = self.run_demo(model=PartlySupportedModel(), store=store,
                            settings=self.settings | {'enable_claim_review': True})
        report = (run / 'report.md').read_text(encoding='utf-8')
        self.assertIn('### 评测设置与结果', report)
        self.assertIn(supported_text + ' [P1][E001]', report)
        self.assertNotIn(original_text, report)
        self.assertNotIn(unverified_text, report)
        self.assertNotIn('E999', report)
        claims = {item['claim_id']: item for item in read(run / 'claims.json')}
        self.assertTrue(claims['K001']['published'])
        self.assertEqual(claims['K001']['original_statement'], original_text)
        self.assertFalse(claims['K003']['published'])
        self.assertFalse(claims['K004']['published'])
        reviews = read(run / 'claim_reviews.json')
        self.assertEqual(reviews[0]['verdict'], 'supported')
        self.assertEqual(reviews[0]['prior_review']['verdict'], 'partially_supported')
        stats = read(run / 'usage.json')['actors']
        self.assertEqual(stats['claim-rewrite']['model_calls'], 1)
        self.assertEqual(stats['claim-recheck']['model_calls'], 1)
        from research.deep.viewer import render
        page = render(run.parent, run.name)
        self.assertIn('<h4 class="report-topic">评测设置与结果</h4>', page)
        self.assertIn('改写前', page)
        with patch.object(PartlySupportedModel, 'invoke', side_effect=AssertionError('Reopened completed report')):
            self.assertEqual(self.run_demo(model=PartlySupportedModel(), store=store, saved=store.load()), run)

    def test_new_markdown_draft_is_repaired_with_only_read_evidence_and_reviewed(self):
        model = MarkdownDraftModel()
        run = self.run_demo(model=model, settings=self.settings | {'enable_claim_review': True})
        inputs, = model.repair_inputs
        self.assertEqual(inputs['draft'], model.draft)
        self.assertEqual(set(inputs['available_evidence']), {'E001'})
        self.assertEqual(model.review_ids, ['K001'])
        self.assertEqual(read(run / 'evidence.json')['cited_evidence_ids'], ['E001'])
        self.assertNotIn('E099', (run / 'report.md').read_text(encoding='utf-8'))
        usage = read(run / 'usage.json')
        self.assertEqual(usage['answer_repair']['status'], 'repaired')
        self.assertEqual(usage['actors']['answer-repair']['model_calls'], 1)

    def test_api_output_constraints_only_go_to_tool_free_report_calls(self):
        for mode in ('json_object', 'json_schema'):
            with self.subTest(mode=mode):
                responses = MarkdownDraftModel()
                requests = []

                def create(**options):
                    requests.append(options)
                    reply = responses.invoke(options['messages'], options.get('tools', []))
                    return SimpleNamespace(model_dump=lambda **_: reply)

                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                adapter = OpenAIAdapter(client, 'fixture', report_format=mode)
                run = self.run_demo(model=adapter, settings=self.settings | {'enable_claim_review': True})
                research = [request for request in requests if request.get('tools')]
                self.assertTrue(research)
                self.assertTrue(all('response_format' not in request for request in research))
                publish = [request for request in requests if 'response_format' in request]
                self.assertEqual(len(publish), 2)
                self.assertTrue(all('tools' not in request for request in publish))
                self.assertEqual([request['response_format']['type'] for request in publish], [mode, mode])
                if mode == 'json_schema':
                    report_schema, review_schema = [request['response_format']['json_schema'] for request in publish]
                    self.assertEqual([report_schema['name'], review_schema['name']], ['ResearchAnswer', 'Reviews'])
                    self.assertTrue(report_schema['strict'])
                    self.assertEqual(set(report_schema['schema']['required']), {'title', 'claims', 'limitations'})
                    self.assertFalse(report_schema['schema']['additionalProperties'])
                self.assertEqual(read(run / 'usage.json')['answer_repair']['response_format'], mode)
                self.assertEqual(read(run / 'evidence.json')['cited_evidence_ids'], ['E001'])

    def test_resume_legacy_invalid_report_publishes_a_new_reviewed_report_once(self):
        settings = self.settings | {'enable_claim_review': True}
        store = CheckpointStore(self.root / 'checkpoint.sqlite')
        with patch('research.deep.session.repair_answer', return_value=None):
            original = self.run_demo(model=MarkdownDraftModel(), settings=settings, store=store)
        snapshot = store.load()
        original_text = (original / 'report.md').read_bytes()
        self.assertEqual(snapshot['reviews'], [])
        # Simulate the pre-repair snapshot and its immutable, already-published report.
        snapshot.pop('answer_repair')
        store.save(snapshot)
        model = MarkdownDraftModel()
        with (
            patch.object(DemoProvider, 'search', side_effect=AssertionError('Unexpected search')),
            patch.object(DemoDownloader, 'download', side_effect=AssertionError('Unexpected download')),
        ):
            recovered = self.run_demo(model=model, store=store, saved=store.load())
            after = store.load()
            self.assertEqual(self.run_demo(model=model, store=store, saved=after), recovered)
        self.assertNotEqual(original, recovered)
        self.assertEqual((original / 'report.md').read_bytes(), original_text)
        self.assertEqual(after['runtime']['answer'], model.draft)
        self.assertEqual(snapshot['deep']['used'], after['deep']['used'])
        self.assertEqual(snapshot['deep']['queries'], after['deep']['queries'])
        self.assertEqual(len(model.repair_inputs), 1)
        self.assertEqual(model.review_ids, ['K001'])
        self.assertEqual(read(recovered / 'evidence.json')['status'], 'completed')
        self.assertEqual(read(recovered / 'claim_reviews.json')[0]['verdict'], 'supported')

    def test_failed_repair_stays_unpublished_and_is_not_retried_on_resume(self):
        settings = self.settings | {'enable_claim_review': True}
        store = CheckpointStore(self.root / 'checkpoint.sqlite')
        model = MarkdownDraftModel(bad_repair=True)
        run = self.run_demo(model=model, settings=settings, store=store)
        self.assertEqual(read(run / 'evidence.json')['status'], 'insufficient_evidence')
        self.assertEqual(read(run / 'claims.json'), [])
        self.assertEqual(read(run / 'usage.json')['answer_repair']['status'], 'failed')
        self.assertEqual(self.run_demo(model=model, store=store, saved=store.load()), run)
        self.assertEqual(len(model.repair_inputs), 1)
        self.assertEqual(model.review_ids, [])

    def test_reviewer_cannot_submit_a_verdict_without_reading_the_evidence(self):
        class SkippingReviewer(DeepDemoModel):
            def invoke(self, messages, tools):
                simulated_read = {'role': 'tool', 'tool_call_id': 'unverified'}
                return super().invoke([*messages, simulated_read], tools)

        run = self.run_demo(
            settings=self.settings | {'enable_claim_review': True, 'enable_subagents': True},
            child_model_for=lambda role, _: SkippingReviewer(role) if role == 'reviewer' else DeepDemoModel(role),
        )
        reviewer = read(run / 'subagent_tasks.json')[-1]['result']
        self.assertEqual(reviewer['error']['code'], 'SUBAGENT_INVALID_RESULT')
        self.assertEqual(read(run / 'usage.json')['actors']['claim-reviewer']['model_calls'], 1)
        self.assertTrue(all('reviewer_task_id' not in item for item in read(run / 'claim_reviews.json')))

    def test_review_and_search_tools_enforce_scopes(self):
        ledger = DeepLedger(self.providers, self.docstore, self.downloader, ResourceBudget())
        ledger.search('memory', 2, ['arxiv'], 'main')
        searcher = build_registry(ledger, actor='searcher', allowed={'search_papers', 'read_paper'},
                                  discovered_only=True)
        args = json.dumps({'paper_id': 'P1'})
        self.assertEqual(searcher.execute('read_paper', args)['error']['code'], 'PAPER_SCOPE_DENIED')
        hits = searcher.execute('search_papers', json.dumps({'query': 'memory', 'limit': 2, 'sources': ['arxiv']}))
        self.assertTrue(hits['ok'])
        self.assertEqual(searcher.execute('read_paper', args)['error']['code'], 'PAPER_SCOPE_DENIED')
        seen(ledger, 'searcher', hits['result'])
        self.assertTrue(searcher.execute('read_paper', args)['ok'])
        seen(ledger, 'main', ledger.paper('P1'))
        eid = ledger.register('main', 'P1', None, ABSTRACT)['evidence_id']
        reviewer = build_registry(ledger, actor='reviewer', allowed={'read_evidence', 'read_paper'},
                                  paper_scope={'P1'}, evidence_scope=set())
        self.assertTrue(reviewer.execute('read_paper', args)['ok'])
        self.assertEqual(reviewer.execute('read_evidence', json.dumps({'evidence_id': eid}))['error']['code'],
                         'EVIDENCE_SCOPE_DENIED')
        self.assertEqual(reviewer.execute('register_evidence', '{}')['error']['code'], 'UNKNOWN_TOOL')

    def test_global_search_cache_and_exhaustion(self):
        budget = ResourceBudget({'search_requests': 1})
        ledger = DeepLedger(self.providers, self.docstore, self.downloader, budget)
        hit = ledger.search('memory', 1, ['arxiv', 'openalex'], 'main')
        self.assertEqual(len(hit), 1)
        self.assertEqual(hit, ledger.search('memory', 1, ['arxiv', 'openalex'], 'main'))
        self.assertEqual(budget.used['search_requests'], 1)
        with self.assertRaises(ToolExecutionError):
            ledger.search('unseen query', 1, ['arxiv'], 'main')

    def test_forged_evidence_wrong_scope_wrong_location_and_seen_gate(self):
        ledger = DeepLedger(self.providers, self.docstore, self.downloader, ResourceBudget())
        ledger.search('memory', 2, ['arxiv'], 'main')
        ledger.catalog.add(self.providers['arxiv'].get_paper('fixture:other'))
        ledger.fetch('P1', 'main')
        result = ledger.find_chunks('P1', 'retrieval scored', 'results', 1)[0]
        cid = result['chunk_id']
        chunk = ledger.read_chunk('P1', cid)
        with self.assertRaisesRegex(ToolExecutionError, 'receive it in a model turn'):
            ledger.register('main', 'P1', cid, RESULT)
        seen(ledger, 'main', chunk)
        with self.assertRaisesRegex(ToolExecutionError, 'exact text'):
            ledger.register('main', 'P1', cid, 'All real datasets improved.')
        with self.assertRaisesRegex(ToolExecutionError, 'exact text'):
            ledger.register('main', 'P1', cid, RESULT, 0)
        valid = ledger.register('main', 'P1', cid, RESULT)
        self.assertEqual(ledger.register('main', 'P1', cid, RESULT), valid)
        eid = valid['evidence_id']
        bad = ledger.evidence[eid] | {'page_number': 3}
        with self.assertRaisesRegex(ValueError, 'location mismatch'):
            ledger.check_record(bad)
        child = build_registry(ledger, actor='task-001', paper_scope={'P2'})
        reply = child.execute('read_evidence', json.dumps({'evidence_id': eid}))
        self.assertEqual(reply['error']['code'], 'PAPER_SCOPE_DENIED')
        forged = {'title': 'Study', 'limitations': [], 'claims': [
            {'statement': 'Claim [P2][E001]', 'evidence_ids': [eid], 'claim_type': 'fact'}]}
        clean = {'title': 'Study', 'limitations': [], 'claims': [
            {'statement': 'Claim', 'evidence_ids': [eid], 'claim_type': 'fact'}]}
        self.assertEqual(validate_answer(json.dumps(clean), ledger)[1], [])
        seen(ledger, 'main', ledger.evidence[eid])
        self.assertEqual(validate_answer(json.dumps(forged), ledger)[1], [])
        self.assertEqual(len(validate_answer(json.dumps(clean), ledger)[1]), 1)

    def test_abstract_evidence_has_no_pdf_location(self):
        ledger = DeepLedger(self.providers, self.docstore, self.downloader, ResourceBudget())
        ledger.search('memory', 2, ['arxiv'], 'main')
        seen(ledger, 'main', ledger.paper('P1'))
        item = ledger.register('main', 'P1', None, ABSTRACT)
        record = ledger.check_record(ledger.evidence[item['evidence_id']])
        self.assertEqual(record.evidence_type, 'abstract')
        self.assertIsNone(record.page_number)
        self.assertIsNone(record.document_hash)

    def test_resume_keeps_documents_ids_budget_and_completed_child(self):
        settings = self.settings | {'enable_subagents': True, 'enable_claim_review': True}
        store = CheckpointStore(self.root / 'checkpoint.sqlite')
        with self.assertRaises(ResearchPaused):
            self.run_demo(settings=settings, store=store, pause_after_batches=3)
        before = store.load()
        self.assertEqual(before['subagents']['tasks']['task-002']['status'], 'completed')
        self.assertEqual(before['deep']['used']['pdf_downloads'], 1)
        resumed_roles = []

        def model_for(role, task):
            resumed_roles.append(role)
            return DeepDemoModel(role)

        with patch.object(DemoDownloader, 'download', side_effect=AssertionError('duplicate download')):
            run = self.run_demo(settings=settings, store=store, saved=before, child_model_for=model_for)
        after = store.load()
        self.assertEqual(resumed_roles, ['reviewer'])
        self.assertEqual(after['deep']['documents'], before['deep']['documents'])
        self.assertEqual(after['deep']['records'], before['deep']['records'])
        self.assertEqual(after['deep']['used']['pdf_downloads'], 1)
        self.assertEqual(self.run_demo(settings=settings, store=store, saved=after), run)

    def test_modified_pdf_rejected_on_resume_and_cache_repaired_for_new_task(self):
        store = CheckpointStore(self.root / 'checkpoint.sqlite')
        with self.assertRaises(ResearchPaused):
            self.run_demo(store=store, pause_after_batches=3)
        snapshot = store.load()
        asset, = self.docstore.root.glob('fixture/pdf/*.pdf')
        data = bytearray(asset.read_bytes())
        data[-5] ^= 1
        asset.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'hash verification'):
            self.run_demo(store=store, saved=snapshot)
        self.run_demo()
        self.assertEqual(asset.read_bytes(), FIXTURE.read_bytes())

    def test_cross_task_memory_uses_cached_pdf_and_current_evidence(self):
        memory = {'db': self.root / 'memory.sqlite', 'namespace': 'test'}
        settings = self.settings | {'memory_options': memory}
        a = self.run_demo(settings=settings)
        first = read(a / 'evidence.json')
        store = MemoryStore(memory['db'], namespace='test', dataset='fixture')
        memories = store.search(memory_type='semantic')
        item, = memories
        self.assertEqual(item.payload.evidence_type, 'fulltext')
        self.assertEqual(item.payload.page_number, 2)
        self.assertEqual(item.payload.quote, RESULT)
        with patch.object(DemoDownloader, 'download', side_effect=AssertionError('Must reuse cache')):
            b = self.run_demo(settings=settings | {'task': TASK + ' retrieval memory'})
        self.assertNotEqual(a, b)
        second = read(b / 'evidence.json')
        used = read(b / 'memory_usage.json')
        self.assertIn(item.memory_id, used['recalled_ids'])
        self.assertIn(item.memory_id, used['accessed_ids'])
        self.assertEqual(second['queries'][0]['query'], 'fixture:toy-retrieval')
        self.assertEqual(second['cited_evidence_ids'], ['E001'])
        self.assertEqual(first['records']['E001']['document_hash'], second['records']['E001']['document_hash'])
        self.assertEqual(second['used'].get('pdf_downloads', 0), 0)
        self.assertEqual(store.get(item.memory_id).observation_count, 2)
        with self.assertRaisesRegex(ValueError, 'dataset mismatch'):
            MemoryStore(memory['db'], namespace='test').check()

    def test_v08_memory_compatibility_and_fulltext_location_validation(self):
        path = self.root / 'memory.sqlite'
        store = MemoryStore(path)
        identity = store.upsert(arxiv_record('v8-run'))
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE memory_meta SET value='2' WHERE key='schema_version'")
        self.assertEqual(store.get(identity).payload.evidence_type, 'abstract')
        store.upsert(arxiv_record('v9-run'))
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT value FROM memory_meta WHERE key='schema_version'").fetchone()[0], '3')
        self.assertEqual(store.get(identity).observation_count, 2)
        with self.assertRaisesRegex(ValueError, 'physical page span'):
            SemanticPayload(memory_type='semantic', paper_id='doi:10.1234/test', quote=RESULT, evidence_type='fulltext')
        draft = arxiv_record('bad-run').model_dump()
        draft['sources'][0].update(source_type='fulltext', verification='fulltext_match', provider='arxiv')
        with self.assertRaises(ValueError):
            MemoryDraft.model_validate(draft)

    def test_context_compaction_retains_deep_ids(self):
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'task'}]
        evidence = {'paper_id': 'P1', 'evidence_id': 'E001', 'quote': 'long' * 900}
        for identity, name, result in [('one', 'read_evidence', evidence), ('two', 'read_paper', {'paper_id': 'P1'})]:
            messages.append({'role': 'assistant', 'tool_calls': [
                {'id': identity, 'function': {'name': name, 'arguments': '{}'}}]})
            messages.append({'role': 'tool', 'tool_call_id': identity,
                             'content': json.dumps({'ok': True, 'result': result})})
        builder = ContextBuilder(ContextBudget(600, 50), keep_recent_batches=1)
        context = builder.build(messages=messages, tools=[])
        self.assertEqual(context.compaction['summary']['verified_evidence'], {'E001': 'P1'})
        self.assertIn('read_evidence', context.messages[2]['content'])
        self.assertNotIn('longlong', context.messages[2]['content'])

    def test_cli_cross_process_resume(self):
        output = self.root / 'reports'
        file = self.root / 'deep.sqlite'
        cmd = [sys.executable, 'main.py']
        start = subprocess.run([*cmd, '--demo-deep-research', '--session', str(file), '--output', str(output),
                                '--document-root', str(self.root / 'docs'), '--pause-after-batches', '2'],
                               cwd=PROJECT, check=True, capture_output=True, text=True, encoding='utf-8', timeout=20)
        self.assertIn('Paused:', start.stdout)
        done = subprocess.run([*cmd, '--resume', str(file)], cwd=PROJECT, check=True,
                              capture_output=True, text=True, encoding='utf-8', timeout=20)
        self.assertIn('Report:', done.stdout)
        self.assertEqual(len(list(output.glob('*/report.md'))), 1)

    def test_offline_quality_contrast(self):
        modes = evaluate(self.root)['results']
        self.assertEqual([row['status'] for row in modes], ['insufficient_evidence', 'completed', 'completed'])
        self.assertEqual([row['verified_citations'] for row in modes], [0, 1, 1])
        self.assertEqual(modes[-1]['claims_withheld_after_review'], 1)
