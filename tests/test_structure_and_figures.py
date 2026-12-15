import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from research.checkpoint import CheckpointStore
from research.deep.documents import DocumentStore, make_chunks
from research.deep.evaluate import demo_settings
from research.deep.ledger import DeepLedger, ResourceBudget, build_registry
from research.deep.session import run_deep
from research.deep.viewer import read_figure_asset, render
from research.deep.visual_demo import (FIGURE_TASK, FigureDemoDownloader, FigureDemoModel, FigureDemoProvider,
                                       FigureDemoVision)
from retrieval.evaluate_chunking import bind_page_gold, coverage, neighborhood
from tools.registry import dump


class StructureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.ledger = DeepLedger({'arxiv': FigureDemoProvider('arxiv')},
                                 DocumentStore(root / 'docs.sqlite', root / 'docs', 'fixture'),
                                 FigureDemoDownloader(), ResourceBudget(), structured_retrieval=True,
                                 figures_enabled=True)
        self.ledger.search('synthetic architecture', 1, None, 'searcher')
        self.ledger.fetch('P1', 'reader')
        self.tools = build_registry(self.ledger, actor='reader', paper_scope={'P1'})

    def test_soft_section_and_bookmarks(self):
        result = self.ledger.find_chunks('P1', 'cross-subject unseen driver', 'chapter that does not exist', 1)
        self.assertEqual(result[0]['page_number'], 2)
        outline = self.ledger.outline('P1')['headings']
        results = next(item for item in outline if item['section'] == 'results')
        self.assertEqual((results['source'], results['page_number']), ('bookmark', 2))
        self.assertEqual(result[0]['neighbors'][-1]['page_number'], 1)

    def test_repeated_search_reuses_ranking_without_sharing_result_mutations(self):
        inputs = ('P1', 'cross-subject unseen driver', 'results', 1)
        original = self.ledger.find_chunks(*inputs)
        expected = self.ledger.find_chunks(*inputs)
        original[0]['neighbors'].clear()
        self.assertEqual(self.ledger.find_chunks(*inputs), expected)
        self.assertEqual(self.ledger._rank_chunks.cache_info().hits, 2)
        self.ledger.find_chunks(*inputs[:-1], 2)
        self.assertEqual(self.ledger._rank_chunks.cache_info().misses, 2)

    def test_comparison_retains_separate_rankings_and_scope(self):
        args = {'paper_id': 'P1', 'queries': [
            {'condition': 'within', 'query': 'same driver within-subject'},
            {'condition': 'cross', 'query': 'unseen driver cross-subject'},
        ]}
        result = self.tools.execute('search_comparison_evidence', dump(args))
        self.assertTrue(result['ok'])
        self.assertEqual([group['condition'] for group in result['result']], ['within', 'cross'])
        self.assertTrue(all(group['hits'] for group in result['result']))
        denial = self.tools.execute('search_comparison_evidence', dump(args | {'paper_id': 'P2'}))
        self.assertEqual(denial['error']['code'], 'PAPER_SCOPE_DENIED')

    def test_adjacent_read_across_page_requires_delivery_before_registration(self):
        result = self.tools.execute('read_adjacent_chunks', dump({'paper_id': 'P1', 'chunk_id': 'C001'}))
        self.assertTrue(result['ok'])
        neighbor, = result['result']
        self.assertEqual(neighbor['page_number'], 2)
        args = dump({'paper_id': 'P1', 'chunk_id': neighbor['chunk_id'], 'span_id': neighbor['spans'][0]['span_id']})
        self.assertEqual(self.tools.execute('register_evidence_span', args)['error']['code'], 'EVIDENCE_NOT_SEEN')
        self.ledger.observe_context('reader', [{'role': 'tool', 'content': dump(result)}])
        registered = self.tools.execute('register_evidence_span', args)
        self.assertTrue(registered['ok'])
        self.assertEqual(registered['result']['page_number'], 2)

    def test_locates_figures_and_tables_by_label(self):
        self.assertEqual(self.ledger.search_visuals('P1', '图 1', 'figure', 3)[0]['page_number'], 1)
        self.assertEqual(self.ledger.search_visuals('P1', 'Table 1', 'table', 3)[0]['page_number'], 2)
        self.assertEqual(self.ledger.search_visuals('P1', 'Figure 9', 'figure', 3), [])


class ChunkingTests(unittest.TestCase):
    def test_source_anchors_can_be_covered_by_multiple_chunks(self):
        pages = ['methodword ' * 12 + 'unique alpha beta ' + 'middleword ' * 20 + 'distinct outcome gamma']
        question = {'id': 'Q1', 'targets': [{'page': 1, 'anchors': ['alpha beta', 'outcome gamma']}]}
        gold = bind_page_gold(question, pages)
        chunks = make_chunks(pages, max_chars=90, overlap=15)
        self.assertTrue(coverage(chunks, gold)[1])
        self.assertFalse(any(coverage([item], gold)[1] for item in chunks))
        seed = [chunks[1], chunks[2]]
        result = neighborhood(chunks, seed, 2)
        self.assertEqual([item['chunk_id'] for item in result], ['C002', 'C003', 'C001', 'C004'])


@unittest.skipUnless(find_spec('pymupdf') is not None, 'install requirements-visuals.txt for the PDF rendering test')
class FigureWorkflowTests(unittest.TestCase):
    def test_figure_report_and_assets_are_resumable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = CheckpointStore(root / 'run.sqlite')
            settings = demo_settings(root) | {'task': FIGURE_TASK, 'enable_subagents': True,
                                              'enable_claim_review': True, 'figures_enabled': True}
            common = {'settings': settings, 'store': store, 'vision_model': FigureDemoVision(),
                      'child_model_for': lambda role, task: FigureDemoModel(role)}
            args = FigureDemoModel(exaggerated=True), {'arxiv': FigureDemoProvider('arxiv')}, FigureDemoDownloader()
            run = run_deep(*args, **common)
            evidence = json.loads((run / 'evidence.json').read_text(encoding='utf-8'))
            self.assertEqual(evidence['status'], 'completed')
            figure = evidence['records']['E001']
            self.assertEqual(figure['evidence_type'], 'figure')
            self.assertEqual(len(figure['figure_source']['observation']['edges']), 3)
            self.assertTrue((run / 'figure-E001.png').read_bytes().startswith(b'\x89PNG'))
            self.assertIn('n3 --> n4', (run / 'figure-E001.mmd').read_text(encoding='utf-8'))
            self.assertIn('asset=figure-E001.png', render(run.parent, run.name))
            self.assertIsNone(read_figure_asset(run.parent, run.name, 'evidence.json'))
            self.assertEqual(read_figure_asset(run.parent, run.name, 'figure-E001.png')[1], 'image/png')
            self.assertEqual(run_deep(*args, saved=store.load(), **common), run)
