import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from research.deep.demo import DemoDownloader, DemoProvider
from research.deep.dsh_tools import ResearchTools
from research.deep.workspace import ResearchWorkspace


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

    def test_reviewer_must_independently_read_assigned_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = ResearchWorkspace(root)
            imported = [workspace.import_pdf(path.name, path.read_bytes())['id'] for path in PDFS]
            inputs, _ = workspace.prepare('第二篇使用标注吗？', imported, True, None, root / 'reports')
            input_path = root / 'input.json'
            input_path.write_text(inputs.model_dump_json(), encoding='utf-8')
            options = {'workspace_root': str(root), 'workspace_input': str(input_path),
                       'pinned': ['P1', 'P2'], 'focus': ['P2'], 'mode': 'bm25',
                       'tables': True, 'task': '第二篇使用标注吗？', 'arxiv': False}
            reader = ResearchTools(root, [], 'bm25', workflow=options, role='reader')
            hit, = self.call(reader, 'search_paper_chunks', paper_id='P2', top_k=1,
                             query='target passenger labeled windows fine tune held out')
            chunk = self.call(reader, 'read_paper_chunk', paper_id='P2', chunk_id=hit['chunk_id'])
            record = self.call(reader, 'register_evidence_span', paper_id='P2', chunk_id=chunk['chunk_id'],
                               span_id=chunk['spans'][0]['span_id'])
            claims = [{'statement': '第二篇使用目标被试标签进行校准。', 'claim_type': 'fact',
                       'topic': None, 'evidence_ids': [record['evidence_id']]}]
            self.assertEqual(self.call(reader, 'submit_draft',
                                       answer={'title': '校准', 'claims': claims, 'limitations': []})['claim_ids'], ['K001'])
            names = {row['function']['name'] for row in reader.registry.schemas()}
            self.assertIn('read_paper_table', names)
            self.assertNotIn('submit_reviews', names)
            reviewer = ResearchTools(root, [], 'bm25', workflow=options, role='reviewer')
            verdict = {'claim_id': 'K001', 'evidence_ids': [record['evidence_id']],
                       'verdict': 'supported', 'reason': '实验设置明确说明使用目标被试标签。'}
            self.assertEqual(self.call(reviewer, 'submit_reviews', answer={'reviews': [verdict]})['code'], 'INVALID_REVIEW')
            names = {row['function']['name'] for row in reviewer.registry.schemas()}
            self.assertEqual(names, {'get_claims', 'read_evidence', 'submit_reviews'})
            self.assertEqual(self.call(reviewer, 'read_evidence', evidence_id=record['evidence_id'])['page_number'], 4)
            saved = self.call(reviewer, 'submit_reviews', answer={'reviews': [verdict]})
            self.assertEqual(saved['reviewed_claims'], ['K001'])
