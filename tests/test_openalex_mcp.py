import json
import unittest
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

from anyio.from_thread import start_blocking_portal
from mcp.shared.auth import OAuthToken
from mcp.types import CallToolResult, TextContent, Tool

from mcp_integration.client import MCPClient
from mcp_integration.openalex import LoopbackConsent, OAuthCache, remote_session
from memory.store import MemoryStore
from research.deep.demo import ABSTRACT, RESULT, DeepDemoModel, DemoDownloader
from research.deep.documents import DocumentStore, parse_pdf, parser_version
from research.deep.evaluate import demo_settings
from research.deep.ledger import DeepLedger, ResourceBudget, build_registry
from research.deep.openalex_mcp import OpenAlexMcpProvider
from research.deep.session import run_deep
from research.deep.viewer import render
from tools.registry import ToolExecutionError


def schema(name, members, required):
    return Tool(name=name, inputSchema={'type': 'object', 'properties': members, 'required': required,
                                        'additionalProperties': False})


TEXT = {'type': 'string'}
INT = {'type': 'integer'}
TOOLS = [
    schema('search_works', {'query': TEXT, 'mode': {'enum': ['keyword', 'semantic', 'exact']}, 'limit': INT,
                           'from_year': INT, 'to_year': INT, 'open_access_only': {'type': 'boolean'}}, ['query']),
    schema('get_work', {'id': TEXT}, ['id']),
    schema('list_citations', {'work_id': TEXT, 'direction': TEXT, 'limit': INT}, ['work_id']),
    schema('create_alert', {'query': TEXT}, ['query']),
]
WORK = {'id': 'W12345', 'doi': '10.3141/synthetic', 'title': 'Synthetic retrieval benchmark',
        'year': 2025, 'is_oa': True, 'oa_url': 'https://aclanthology.org/2025-synthetic.pdf'}
DETAIL = WORK | {'authors': [{'name': 'Synthetic fixture'}], 'abstract': ABSTRACT,
                 'publication_date': '2025-01-01', 'pdf_url': WORK['oa_url']}


class Replay:
    def __init__(self, *, detail=DETAIL):
        self.calls = []
        self.detail = detail

    def list_tools(self):
        return {tool.name: tool for tool in TOOLS}

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == 'get_work':
            payload = self.detail
        elif name == 'list_citations':
            payload = {'results': [WORK | {'id': 'W67890', 'doi': '10.3141/related'}], 'returned': 1}
        elif arguments['query'] == 'empty':
            payload = {'total_results': 0, 'returned': 0}
        else:
            payload = {'results': [WORK | {'abstract': 'Truncated search abstract…', 'authors': ['Synthetic fixture']}],
                       'total_results': 1, 'returned': 1, 'oql': 'works where title has synthetic'}
        return CallToolResult(content=[TextContent(type='text', text=json.dumps(payload))])


class OpenAlexMcpTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.client = Replay()
        self.provider = OpenAlexMcpProvider(lambda: self.client)
        self.providers = {self.provider.source: self.provider}

    def test_runtime_schema_modes_metadata_and_citation_provenance(self):
        self.assertEqual(set(self.provider.discover()), {'search_works', 'get_work', 'list_citations'})
        docs = DocumentStore(self.root / 'docs.sqlite', self.root, 'fixture')
        ledger = DeepLedger(self.providers, docs, DemoDownloader(), ResourceBudget({'search_requests': 3}))
        registry = build_registry(ledger)
        search_schema = next(tool['function']['parameters'] for tool in registry.schemas()
                             if tool['function']['name'] == 'search_papers')
        self.assertNotIn('sources', search_schema['properties'])
        args = json.dumps({'query': 'synthetic', 'mode': 'semantic', 'from_year': 2024, 'limit': 2})
        hit, = registry.execute('search_papers', args)['result']
        self.assertEqual(hit['abstract_preview'], 'Truncated search abstract…')
        self.assertEqual(ledger.paper('P1')['abstract'], '')
        self.assertEqual(registry.execute('read_paper', '{"paper_id":"P1"}')['result']['abstract'], ABSTRACT)
        self.assertEqual(ledger.budget.used['metadata_requests'], 1)
        self.assertEqual(registry.execute('search_papers', args)['result'][0]['paper_id'], 'P1')
        self.assertTrue(registry.execute('search_papers', args.replace('semantic', 'keyword'))['ok'])
        linked, = registry.execute('search_citations', '{"paper_id":"P1","direction":"references"}')['result']
        self.assertEqual(linked['paper_id'], 'P2')
        self.assertEqual(self.client.calls[-1][1]['work_id'], 'W12345')
        self.assertEqual(ledger.queries[0]['oql'], 'works where title has synthetic')
        self.assertEqual(ledger.budget.used['search_requests'], 3)
        self.assertEqual(self.provider.search('empty', 3), [])

    def test_arxiv_exact_version_can_only_reuse_an_integrity_checked_exact_cache(self):
        base = '2601.00001'
        self.client.detail = DETAIL | {'doi': '10.48550/arXiv.' + base,
                                       'landing_page_url': 'https://arxiv.org/abs/' + base,
                                       'pdf_url': 'https://arxiv.org/pdf/' + base, 'oa_url': 'https://arxiv.org/abs/' + base}
        docs = DocumentStore(self.root / 'docs.sqlite', self.root, 'fixture')
        downloader = DemoDownloader()
        ledger = DeepLedger(self.providers, docs, downloader, ResourceBudget())
        stable_id = 'arxiv:' + base + 'v2'
        with self.assertRaisesRegex(ToolExecutionError, 'arXiv edition'):
            ledger.search(stable_id, 1, None, 'main')
        base_paper = self.provider.get_paper('arxiv:' + base)
        url = 'https://arxiv.org/pdf/' + base + 'v2'
        pinned = base_paper.model_copy(update={'arxiv_id': base + 'v2', 'version_id': stable_id, 'pdf_url': url})
        raw, _ = downloader.download(pinned, ledger.budget)
        docs.save(pinned, raw, parse_pdf(raw, 8), parser_version(), url)
        ref = ledger.search(stable_id, 1, None, 'main')[0]['paper_id']
        self.assertEqual(ledger.paper(ref)['abstract'], '')
        self.assertTrue(ledger.fetch(ref, 'main')['cache_hit'])
        self.assertEqual(downloader.pdf_reads, 1)
        self.client.detail['pdf_url'] = url
        verified = self.provider.get_paper(stable_id)
        self.assertEqual(verified.version_id, stable_id)
        self.assertIsNone(verified.abstract)

    def test_open_pdf_path_without_file_extension(self):
        url = 'https://www.mdpi.com/1424-8220/21/6/2166/pdf?version=1616494216'
        self.client.detail = DETAIL | {'pdf_url': None, 'oa_url': url}
        paper = self.provider.get_paper('doi:10.3141/synthetic')
        self.assertEqual(paper.pdf_url, url)

        self.client.detail['oa_url'] = url.split('/pdf?')[0]
        self.assertIsNone(self.provider.get_paper('doi:10.3141/synthetic').pdf_url)
        self.client.detail.update(is_oa=False, oa_url=url)
        self.assertIsNone(self.provider.get_paper('doi:10.3141/synthetic').pdf_url)

    def test_deep_report_and_three_memory_types_with_official_tool_shape(self):
        memory = self.root / 'memory.sqlite'
        settings = demo_settings(self.root) | {
            'demo': False, 'enable_subagents': True, 'enable_claim_review': True, 'write_run_memories': True,
            'memory_options': {'db': memory, 'namespace': 'test'},
        }
        run = run_deep(DeepDemoModel(exaggerated=True), self.providers, DemoDownloader(), settings=settings,
                       child_model_for=lambda role, task: DeepDemoModel(role))
        data = json.loads((run / 'evidence.json').read_text('utf-8'))
        self.assertEqual(data['status'], 'completed')
        self.assertEqual(data['records']['E001']['quote'], RESULT)
        self.assertEqual(data['queries'][0]['source'], 'openalex-mcp')
        self.assertEqual(len([c for c in self.client.calls if c[0] == 'get_work']), 1)
        store = MemoryStore(memory, namespace='test')
        self.assertEqual({record.payload.memory_type for record in store.search()}, {'semantic', 'episodic', 'procedural'})
        page = render(run.parent, run.name)
        self.assertIn('href="#E001"', page)
        self.assertIn('id="E001"', page)
        self.assertIn('task-003', page)
        self.assertIsNone(render(run.parent, '../outside'))

    def test_oauth_local_cache_and_loopback_callback(self):
        path = self.root / 'auth.json'
        cache = OAuthCache(path)
        with start_blocking_portal() as portal:
            portal.call(cache.set_tokens, OAuthToken(access_token='test-token'))
            self.assertEqual(portal.call(OAuthCache(path).get_tokens).access_token, 'test-token')
            # Port 0 selects a private ephemeral port for the test.
            handler = LoopbackConsent(0)
            with redirect_stderr(StringIO()):
                portal.call(handler.redirect, 'https://mcp.openalex.org/authorize?state=test-state')
            port = handler.server.server_port
            future = portal.start_task_soon(handler.callback)
            with self.assertRaises(HTTPError) as error:
                urlopen(f'http://127.0.0.1:{port}/callback?code=fake&state=wrong', timeout=3)
            self.assertEqual(error.exception.code, 400)
            with urlopen(f'http://127.0.0.1:{port}/callback?code=test-code&state=test-state', timeout=3) as response:
                self.assertEqual(response.status, 200)
            self.assertEqual(future.result(timeout=3), ('test-code', 'test-state'))

    def test_sdk_streamable_http_discovery_and_call(self):
        calls = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_error(405)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if 'id' not in request:
                    self.send_response(202)
                    self.end_headers()
                    return
                method = request['method']
                if method == 'initialize':
                    result = {'protocolVersion': request['params']['protocolVersion'], 'capabilities': {'tools': {}},
                              'serverInfo': {'name': 'OpenAlex fixture', 'version': '1'}}
                elif method == 'tools/list':
                    result = {'tools': [tool.model_dump(exclude_none=True) for tool in TOOLS]}
                else:
                    calls.append(request['params']['name'])
                    reply = Replay().call_tool(request['params']['name'], request['params']['arguments'])
                    result = reply.model_dump(exclude_none=True)
                body = json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(('127.0.0.1', 0), Endpoint) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/mcp'
                with start_blocking_portal() as portal:
                    with MCPClient(portal, 'fixture', session_context=remote_session(url)) as client:
                        provider = OpenAlexMcpProvider(lambda: client)
                        self.assertEqual(provider.search('retrieval', 3)[0].openalex_id, 'W12345')
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(calls, ['search_works'])
