import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from models.mock_adapter import completion
from research.deep import evaluate_report as evaluation


class ReportEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rubric = {'id': 'test', 'task': 'Research question', 'required_points': [
            {'id': 'Q1', 'question': 'What is the result?', 'full_credit': 'Report 85 percent.'},
        ]}
        record = {'evidence_id': 'E001', 'paper_id': 'P1', 'page_number': 4,
                  'evidence_type': 'fulltext', 'quote': 'Accuracy was 85 percent.'}
        self.run = {
            'report.md': '- Accuracy was 85 percent. [P1][E001]',
            'run_digest': 'fixture-a',
            'claims.json': [
                {'claim_id': 'K001', 'claim_type': 'fact', 'published': True, 'statement': 'Accuracy was 85 percent.',
                 'evidence_ids': ['E001']},
                {'claim_id': 'K002', 'claim_type': 'proposal', 'published': True, 'statement': 'Test another dataset.',
                 'evidence_ids': []},
            ],
            'evidence.json': {'task': self.rubric['task'], 'status': 'completed', 'cited_evidence_ids': ['E001'],
                              'records': {'E001': record}},
            'claim_reviews.json': [],
            'usage.json': {'total': {'model_calls': 3, 'calls_observed': 3, 'calls_with_prompt': 3,
                                     'prompt_tokens': 1000},
                           'evaluation_context': {'chat_model': 'fixture-model'}, 'resumed': False,
                           'limits': {}, 'research': {'limits': {'search_requests': 6}}},
        }

    def approved_review(self, run):
        result = evaluation.prepare(run, self.rubric)
        result['coverage'][0].update(status='covered', claim_ids=['K001'])
        result['support'][0]['status'] = 'full'
        return result

    def test_rate_and_comparison_with_complete_usage(self):
        before = evaluation.score_run(self.run, self.rubric, self.approved_review(self.run))
        candidate = deepcopy(self.run)
        candidate['run_digest'] = 'fixture-b'
        candidate['usage.json']['total']['prompt_tokens'] = 750
        self.assertEqual(before['key_point_coverage']['rate'], 1.0)
        self.assertEqual(before['claim_evidence_support']['total'], 1)
        after = evaluation.score_run(candidate, self.rubric, self.approved_review(candidate))
        self.assertEqual(evaluation.compare(before, after)['input_token_reduction_rate'], 0.25)
        candidate['usage.json']['total']['calls_with_prompt'] = 2
        partial = evaluation.score_run(candidate, self.rubric, self.approved_review(candidate))
        self.assertIsNone(evaluation.compare(before, partial)['input_token_reduction_rate'])
        candidate['usage.json']['total']['calls_with_prompt'] = 3
        candidate['usage.json']['resumed'] = True
        resumed = evaluation.score_run(candidate, self.rubric, self.approved_review(candidate))
        self.assertIsNone(evaluation.compare(before, resumed)['input_token_reduction_rate'])

    def test_report_binding_and_cited_evidence(self):
        review = self.approved_review(self.run)
        revised = deepcopy(self.run)
        revised['run_digest'] = 'fixture-b'
        with self.assertRaisesRegex(ValueError, 'different report'):
            evaluation.score_run(revised, self.rubric, review)
        revised['report.md'] = 'Missing citation'
        with self.assertRaisesRegex(ValueError, 'missing from the rendered report'):
            evaluation.prepare(revised, self.rubric)

    def test_hybrid_runner_and_judge_write_a_complete_score(self):
        decision = {'coverage': [{'id': 'Q1', 'status': 'covered', 'claim_ids': ['K001']}],
                    'support': [{'claim_id': 'K001', 'status': 'full'}]}
        model = SimpleNamespace(model='qa-judge', report_format='prompt',
                                invoke=lambda *a, **k: completion(
                                    {'role': 'assistant', 'content': json.dumps(decision)}, 'stop'))
        with TemporaryDirectory() as tmp:
            options = SimpleNamespace(profile='hybrid', run_root=Path(tmp), retrieval_device=None,
                                      retrieval_embedding_model=None, retrieval_reranker_model=None,
                                      retrieval_allow_download=True, trace=False, judge=True)
            with patch.object(evaluation.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as launch:
                with patch.object(evaluation, 'load_run', return_value=self.run), patch('config.build_model', return_value=model):
                    result = evaluation.run_live(options, self.rubric)
            argv = launch.call_args.args[0]
            self.assertEqual(argv[argv.index('--retrieval-mode') + 1], 'hybrid')
            self.assertEqual(argv[-1], self.rubric['task'])
            self.assertIn('--retrieval-allow-download', argv)
            self.assertNotIn('--retrieval-rerank', argv)
            self.assertEqual(result['score']['judge_model'], 'qa-judge')
            self.assertTrue((Path(result['trial']) / 'score.json').is_file())
