import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from research.deep.demo import DemoDownloader, DemoProvider
from research.deep.dsh_tools import ResearchTools


FIXTURES = Path(__file__).resolve().parents[1] / 'research/deep/fixtures'
PDFS = [FIXTURES / 'demo_cross_subject.pdf', FIXTURES / 'demo_calibration.pdf']


class HarnessResearchToolTests(unittest.TestCase):
    @staticmethod
    def call(tools, name, **arguments):
        response = tools.execute(name, arguments)
        payload = json.loads(response.content[0].text)
        return payload['error'] if response.isError else payload['result']

    def test_publication_rejects_fabricated_citation_and_requires_coverage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = ResearchTools(root, PDFS, 'bm25')
            claim = {'statement': '核对目标被试的标签使用情况。', 'claim_type': 'fact', 'evidence_ids': ['E999']}
            answer = {'title': '两篇论文的实验设置', 'claims': [claim], 'limitations': []}
            rejected = self.call(tools, 'publish_report', answer=answer)
            self.assertEqual(rejected['code'], 'INVALID_CITATIONS')
            self.assertFalse((root / 'reports').exists())

            hit, = self.call(tools, 'search_paper_chunks', paper_id='P1',
                             query='held out target subject labels', top_k=1)
            chunk_id = hit['chunk_id']
            denied = self.call(tools, 'register_evidence_span', paper_id='P1', chunk_id=chunk_id, span_id='S01')
            self.assertEqual(denied['code'], 'EVIDENCE_NOT_SEEN')
            chunk = self.call(tools, 'read_paper_chunk', paper_id='P1', chunk_id=chunk_id)
            record = self.call(tools, 'register_evidence_span', paper_id='P1', chunk_id=chunk_id,
                               span_id=chunk['spans'][0]['span_id'])
            self.assertIn('No labels from the held-out', record['quote'])
            claim['evidence_ids'] = [record['evidence_id']]
            report = self.call(tools, 'publish_report', answer=answer)
            self.assertEqual(report['status'], 'insufficient_evidence')
            self.assertEqual(report['missing_paper_ids'], ['P2'])

            follow_up = ResearchTools(root, PDFS, 'bm25', focus=['P2'])
            denied = self.call(follow_up, 'read_evidence', evidence_id=record['evidence_id'])
            self.assertEqual(denied['code'], 'PAPER_SCOPE_DENIED')
            papers = self.call(follow_up, 'list_papers')
            self.assertEqual([paper['paper_id'] for paper in papers if paper['in_scope']], ['P2'])

    def test_discovery_and_fulltext_use_the_same_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            providers = {'fixture': DemoProvider('fixture')}
            tools = ResearchTools(root, [], 'bm25', providers=providers, downloader=DemoDownloader())
            self.assertEqual(self.call(tools, 'list_papers'), [])
            hit, = self.call(tools, 'search_papers', query='synthetic retrieval', limit=1)
            pdf = self.call(tools, 'fetch_paper_pdf', paper_id=hit['paper_id'])
            self.assertEqual(pdf['status'], 'parsed')
            hit, = self.call(tools, 'search_paper_chunks', paper_id='P1', query='toy benchmark', top_k=1)
            self.assertEqual(hit['paper_id'], 'P1')
