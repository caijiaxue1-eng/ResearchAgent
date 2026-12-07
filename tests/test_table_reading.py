import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research.checkpoint import CheckpointStore, ResearchPaused
from research.deep.demo import DeepDemoModel, DemoDownloader, DemoProvider, _answer, _request, _result
from research.deep.documents import DocumentStore
from research.deep.evaluate import demo_settings
from research.deep.ledger import DeepLedger, ResourceBudget, build_registry
from research.deep.session import run_deep
from research.deep.tables import cell_source
from research.deep.viewer import render
from tools.registry import ToolExecutionError


def page_tables():
    values = [['Model', 'Accuracy'], ['Retrieval', '75 percent'], ['Recency', '60 percent']]
    bbox = {'coordinates': [10, 20, 200, 80], 'origin': 'TOPLEFT'}
    return {
        'parser': 'docling-test',
        'tables_truncated': False,
        'tables': [{
            'table_number': 1, 'caption': 'Synthetic benchmark results', 'footnotes': ['Toy benchmark only'],
            'bbox': bbox, 'header_rows': [1],
            'rows': [{'row': index, 'cells': cells, 'cell_boxes': [bbox, bbox], 'label_columns': [1]}
                     for index, cells in enumerate(values, 1)],
        }],
    }


def call_tool(registry, name, **kwargs):
    return registry.execute(name, json.dumps(kwargs))


class TableReader(DeepDemoModel):
    def invoke(self, messages, tools):
        last = messages[-1]
        stage = last.get('tool_call_id')
        if stage == 'pdf':
            return _request('table', 'read_paper_table', paper_id='P1', page_number=2, row_query='retrieval')
        if stage == 'table':
            row = _result(last)['rows'][0]['row']
            return _request('registered', 'register_table_evidence', paper_id='P1', page_number=2,
                            table_number=1, row=row, column=2)
        return super().invoke(messages, tools)


class TableMain(DeepDemoModel):
    def invoke(self, messages, tools):
        last = messages[-1]
        stage = last.get('tool_call_id')
        claim = {'statement': '合成基准中的检索准确率为 75%。', 'claim_type': 'fact', 'evidence_ids': ['E001']}
        if stage == 'evidence-read':
            assert _result(last)['evidence_id'] == 'E001'
            return _request('audit-table', 'delegate_task', agent_type='reviewer', task='核对表格中的检索准确率',
                            paper_ids=['P1'], claims=[claim])
        if stage == 'audit-table':
            assert _result(last)['status'] == 'completed'
            return _answer({'title': '表格调研', 'claims': [claim], 'limitations': []})
        return super().invoke(messages, tools)


class TableReadingTests(unittest.TestCase):
    def test_scope_observation_cache_and_checkpoint_integrity(self):
        with TemporaryDirectory() as folder, patch('research.deep.ledger.read_tables', return_value=page_tables()) as parse:
            root = Path(folder)
            providers = {'arxiv': DemoProvider('arxiv')}
            store = DocumentStore(root / 'docs.sqlite', root, 'fixture')
            ledger = DeepLedger(providers, store, DemoDownloader(), ResourceBudget(), tables_enabled=True)
            paper = ledger.search('toy', 1, None, 'main')[0]['paper_id']
            ledger.fetch(paper, 'main')
            reader = build_registry(ledger, actor='reader', paper_scope={paper})
            args = {'paper_id': paper, 'page_number': 2, 'table_number': 1, 'row': 2, 'column': 2}
            with self.subTest('Reading is still scoped and validates the physical PDF page'):
                excluded = build_registry(ledger, actor='other', paper_scope=set())
                self.assertEqual(call_tool(excluded, 'read_paper_table', paper_id=paper, page_number=2)['error']['code'],
                                 'PAPER_SCOPE_DENIED')
                self.assertEqual(call_tool(reader, 'read_paper_table', paper_id=paper, page_number=3)['error']['code'],
                                 'TABLE_PAGE_UNKNOWN')
            table = call_tool(reader, 'read_paper_table', paper_id=paper, page_number=2, row_query='retrieval')
            self.assertTrue(table['ok'], table)
            self.assertEqual(call_tool(reader, 'register_table_evidence', **args)['error']['code'], 'EVIDENCE_NOT_SEEN')
            ledger.observe_context('reader', [{'role': 'tool', 'content': json.dumps(table)}])
            unseen = args | {'row': 3}
            self.assertEqual(call_tool(reader, 'register_table_evidence', **unseen)['error']['code'], 'EVIDENCE_NOT_SEEN')
            evidence_id = call_tool(reader, 'register_table_evidence', **args)['result']['evidence_id']
            self.assertEqual(call_tool(reader, 'register_table_evidence', **args)['result']['evidence_id'], evidence_id)
            self.assertEqual(ledger.evidence[evidence_id]['table_source']['value'], '75 percent')
            self.assertEqual(ledger.evidence[evidence_id]['table_source']['column_headings'], ['Accuracy'])
            self.assertIsNone(ledger.evidence[evidence_id]['start_offset'])
            snapshot = json.loads(json.dumps(ledger.manifest()))
            restored = DeepLedger(providers, store, DemoDownloader(), ResourceBudget(used=snapshot['used']),
                                  snapshot, tables_enabled=True)
            restored.read_table(paper, 2, 1, 1, 8, '')
            parse.assert_called_once()
            changed = deepcopy(snapshot)
            changed['records'][evidence_id]['table_source']['value'] = '95 percent'
            with self.assertRaisesRegex(ValueError, 'pinned table cell'):
                DeepLedger(providers, store, DemoDownloader(), ResourceBudget(), changed, tables_enabled=True)

    def test_ambiguous_merged_cell_is_rejected(self):
        table = page_tables()['tables'][0]
        table['rows'][1]['cells'][1] = '73.10 ± 1.94 79.80 ± 0.98'
        with self.assertRaisesRegex(ToolExecutionError, 'Several estimates'):
            cell_source(table, 2, 2)

    def test_reader_to_review_and_report_after_restart(self):
        with TemporaryDirectory() as folder, patch('research.deep.ledger.read_tables', return_value=page_tables()) as parse:
            root = Path(folder)
            settings = demo_settings(root) | {
                'tables_enabled': True, 'enable_claim_review': True, 'enable_subagents': True,
            }
            providers = {'arxiv': DemoProvider('arxiv')}
            children = lambda role, task: TableReader('reader') if role == 'reader' else DeepDemoModel(role)
            store = CheckpointStore(root / 'task.sqlite')
            with self.assertRaises(ResearchPaused):
                run_deep(TableMain(exaggerated=True), providers, DemoDownloader(), settings=settings, store=store,
                         child_model_for=children, pause_after_batches=2)
            run = run_deep(TableMain(exaggerated=True), providers, DemoDownloader(), settings=settings, store=store,
                           saved=store.load(), child_model_for=children)
            evidence = json.loads((run / 'evidence.json').read_text(encoding='utf-8'))
            self.assertEqual(evidence['cited_evidence_ids'], ['E001'])
            self.assertEqual(evidence['records']['E001']['evidence_type'], 'table')
            self.assertIn('PDF 第 2 页 · 本页表格 1 · 第 2 行第 2 列', (run / 'report.md').read_text(encoding='utf-8'))
            self.assertIn('#page=2', render(run.parent, run.name))
            parse.assert_called_once()
