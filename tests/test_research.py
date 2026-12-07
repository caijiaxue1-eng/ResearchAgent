import json
import tempfile
import unittest
from pathlib import Path
from research.arxiv_client import parse_feed
from research.evidence import EvidenceLedger, build_research_registry
from research.fixture import FixtureClient, ResearchMock
from research.report import validate_citations
from research.service import run_research

ATOM = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2501.00001v2</id><title> Test  paper </title><summary>Test abstract</summary><published>2025-01-01T00:00:00Z</published><author><name>Test Author</name></author></entry></feed>'''

class ResearchTests(unittest.TestCase):
    def test_atom(self):
        paper = parse_feed(ATOM)[0]
        self.assertEqual(paper['arxiv_id'], '2501.00001v2')
        self.assertEqual(paper['title'], 'Test paper')
        self.assertEqual(paper['url'], 'https://arxiv.org/abs/2501.00001v2')
        self.assertEqual(paper['abstract'], 'Test abstract')
    def test_bad_feed(self):
        for raw in [b'<html/>', ATOM.replace(b'/abs/2501.00001v2',b'/api/errors'), b'<!DOCTYPE feed>'+ATOM]:
            with self.assertRaises(ValueError): parse_feed(raw)
    def test_empty_feed(self):
        self.assertEqual(parse_feed(b'<feed xmlns="http://www.w3.org/2005/Atom"/>'), [])
    def test_dedup_cache_and_budget(self):
        ledger = EvidenceLedger(FixtureClient(), max_searches=2)
        first = ledger.search('query',2)
        self.assertEqual(first, ledger.search('query',2))
        self.assertEqual(len(ledger.queries),1)
        self.assertEqual(first,ledger.search('other',2))
        self.assertEqual(len(ledger.papers),2)
        with self.assertRaises(RuntimeError): ledger.search('third',2)
    def test_read_and_validation(self):
        ledger = EvidenceLedger(FixtureClient())
        registry = build_research_registry(ledger)
        self.assertFalse(registry.execute('read_paper','{"paper_id":"P1"}')['ok'])
        self.assertTrue(registry.execute('search_papers','{"query":"test"}')['ok'])
        for body in ['No refs','[P1]','[P999]']:
            with self.assertRaises(ValueError): validate_citations(body,ledger)
        self.assertTrue(registry.execute('read_paper','{"paper_id":"P1"}')['ok'])
        self.assertEqual(validate_citations('A [P1]',ledger),['P1'])
        with self.assertRaises(ValueError): validate_citations('A [P1] [P2]',ledger)
        with self.assertRaisesRegex(ValueError, 'individual citation markers'):
            validate_citations('A [P1]. B [P1, P999].', ledger)
    def test_versions_count_as_one_cited_paper(self):
        ledger = EvidenceLedger(FixtureClient())
        ledger.search('query', 2)
        ledger.papers['P1']['arxiv_id'] = '2501.00001v1'
        ledger.papers['P2']['arxiv_id'] = '2501.00001v2'
        ledger.read('P1')
        ledger.read('P2')
        with self.assertRaisesRegex(ValueError, 'found 1'):
            validate_citations('A [P1]. B [P2].', ledger, min_cited_papers=2)
    def test_search_failure(self):
        class Broken(FixtureClient):
            def search(self,*args): raise TimeoutError()
        ledger = EvidenceLedger(Broken())
        result = build_research_registry(ledger).execute('search_papers','{"query":"test"}')
        self.assertFalse(result['ok'])
        self.assertEqual(ledger.queries[0]['status'],'error')
        self.assertFalse(ledger.papers)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            run = run_research(ResearchMock(),FixtureClient(),'test',d)
            report=(run/'report.md').read_text(encoding='utf-8')
            evidence=json.loads((run/'evidence.json').read_text(encoding='utf-8'))
            self.assertIn('OFFLINE FIXTURE',report)
            self.assertEqual(evidence['cited_ids'],['P1','P2'])
            self.assertEqual(evidence['read_ids'],['P1','P2'])
            self.assertEqual(len(evidence['queries']),1)
            self.assertIn('https://example.invalid/fixture-1',report)
    def test_no_report_on_invalid_citation(self):
        from models.mock_adapter import completion
        class BadModel:
            def invoke(self,*args): return completion({'role':'assistant','content':'fake [P1]'},'stop')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): run_research(BadModel(), FixtureClient(),'test',d)
            self.assertEqual(list(Path(d).iterdir()),[])
    def test_no_report_below_minimum_cited_papers(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'requires 3 distinct cited papers; found 2'):
                run_research(ResearchMock(), FixtureClient(), 'test', d, min_cited_papers=3)
            self.assertEqual(list(Path(d).iterdir()), [])
