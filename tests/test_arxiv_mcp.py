import json
import unittest
from types import SimpleNamespace

from research.arxiv_mcp import ArxivMcpClient
from research.deep.providers import ArxivProvider
from research.evidence import EvidenceLedger, build_research_registry


PAPER = {'id': '2310.08560', 'versioned_id': '2310.08560v2', 'title': ' A  paper ',
         'abstract': 'A complete test abstract.', 'published': '2023-10-12', 'authors': ['Test Author']}


class McpSearchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def registry(self, result):
        def call_tool(server, name, arguments):
            self.assertEqual(server, 'arxiv')
            self.calls.append((name, arguments))
            return result

        manager = SimpleNamespace(call_discovered_tool=call_tool)
        client = ArxivMcpClient(manager, SimpleNamespace(name='search_papers'))
        ledger = EvidenceLedger(client)
        return build_research_registry(ledger), ledger

    def test_text_response_maps_to_ledger_and_reuses_cache(self):
        response = {'abstract_mode': 'full', 'papers': [PAPER]}
        block = SimpleNamespace(type='text', text=json.dumps(response))
        result = SimpleNamespace(isError=False, structuredContent=None, content=[block])
        registry, ledger = self.registry(result)
        search = registry.execute('search_papers', '{"query": "ti:test", "limit": 1}')
        self.assertEqual(search, registry.execute('search_papers', '{"query": "ti:test", "limit": 1}'))
        self.assertTrue(search['ok'])
        self.assertNotIn('abstract', search['result'][0])
        self.assertEqual(ledger.read_ids, set())
        read = registry.execute('read_paper', '{"paper_id": "P1"}')
        self.assertEqual(read['result']['abstract'], PAPER['abstract'])
        self.assertEqual(read['result']['url'], 'https://arxiv.org/abs/2310.08560v2')
        self.assertEqual(ledger.manifest()['source'], 'arxiv-mcp')
        self.assertEqual(self.calls, [('search_papers', {'query': 'ti:test', 'max_results': 1, 'abstract_mode': 'full'})])

    def test_rate_limit_is_not_empty_success(self):
        result = SimpleNamespace(isError=False, structuredContent={'status': 'rate_limited', 'message': 'raw text'})
        registry, ledger = self.registry(result)
        search = registry.execute('search_papers', '{"query": "test"}')
        self.assertEqual(search['error']['code'], 'MCP_RATE_LIMITED')
        self.assertNotIn('raw text', search['error']['message'])
        self.assertEqual(ledger.queries[0]['status'], 'error')
        self.assertFalse(ledger.papers)

    def test_deep_arxiv_queries_and_exact_revision(self):
        response = {'abstract_mode': 'full', 'papers': [PAPER]}
        result = SimpleNamespace(isError=False, structuredContent=response)
        _, ledger = self.registry(result)
        provider = ArxivProvider(ledger.client, source='arxiv-mcp')
        record, = provider.search('EEG "driver fatigue"', 1)
        self.assertEqual(self.calls[-1][1]['query'], 'all:"EEG" AND all:"driver fatigue"')
        self.assertEqual(record.sources, ['arxiv-mcp'])
        self.assertEqual(record.pdf_url, 'https://arxiv.org/pdf/2310.08560v2')
        self.assertEqual(provider.search('https://arxiv.org/abs/2310.08560', 1), [record])
        self.assertEqual(self.calls[-1][1]['query'], 'id:2310.08560')
        self.assertEqual(provider.search('arxiv:2310.08560v1', 1), [])
        self.assertEqual(self.calls[-1][1]['query'], 'id:2310.08560v1')

    def test_snippets_and_invalid_ids_are_rejected(self):
        for payload in ({'abstract_mode': 'snippet', 'papers': [PAPER]},
                        {'abstract_mode': 'full', 'papers': [PAPER, dict(PAPER, versioned_id='bad/id')]}):
            with self.subTest(payload=payload):
                result = SimpleNamespace(isError=False, structuredContent=payload)
                registry, ledger = self.registry(result)
                search = registry.execute('search_papers', '{"query": "test"}')
                self.assertEqual(search['error']['code'], 'MCP_BAD_RESULT')
                self.assertFalse(ledger.papers)
