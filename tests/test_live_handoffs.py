import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pydantic import ValidationError

from research.deep.agents import DeepSubAgents, SearchAnswer, deep_roles
from research.deep.demo import DeepDemoModel, DemoDownloader, DemoProvider
from research.deep.evaluate import demo_settings
from research.deep.session import run_deep
from subagents.budget import GlobalBudgetExceeded
from subagents.models import SubAgentTask


class HandoffTests(unittest.TestCase):
    def test_search_handoff_keeps_observed_candidate_despite_free_text_fields(self):
        roles = deep_roles(scoped=True)
        manager = DeepSubAgents(roles, None, SimpleNamespace(discovered=lambda _actor: {'P1'}), 'main', {})
        task = SubAgentTask('task-001', 'main', 'searcher', 'Find papers', [])
        reply = {'summary': 'Candidates', 'paper_ids': ['P1'],
                 'findings': ['Free-form search note'], 'candidates': [
                     {'paper_id': 'P1', 'reason': '该论文研究跨被试迁移。' * 55, 'relevance': 'high'},
                 ]}
        answer = manager._validate(task, roles.get('searcher'), None, json.dumps(reply))
        self.assertIsInstance(answer, SearchAnswer)
        self.assertEqual(answer.findings, [])
        self.assertTrue(answer.candidates[0].reason.endswith('…'))
        self.assertLessEqual(len(answer.candidates[0].reason), 320)
        reply['paper_ids'] = ['P2']
        reply['candidates'][0]['paper_id'] = 'P2'
        with self.assertRaisesRegex(ValueError, 'must match its own search hits'):
            manager._validate(task, roles.get('searcher'), None, json.dumps(reply))

    def test_reader_retains_only_delivered_findings_from_mixed_handoff(self):
        roles = deep_roles(scoped=True)
        scope = {'E001': {'paper_id': 'P1'}, 'E002': {'paper_id': 'P1'}, 'E003': {'paper_id': 'P2'}}
        ledger = SimpleNamespace(evidence=scope, received_evidence=lambda _actor, eid: eid != 'E002',
                                 provenance=[], check_record=lambda _record: True)
        manager = DeepSubAgents(roles, None, ledger, 'main', {})
        task = SubAgentTask('task-001', 'main', 'reader', 'Read P1', ['P1'])
        statement = '受试者划分与验证条件。' * 36
        findings = [{'claim': statement, 'evidence_ids': ['E001']},
                    {'claim': 'Before the evidence is read', 'evidence_ids': ['E002']},
                    {'claim': 'Evidence from a different paper', 'evidence_ids': ['E003']},
                    {'claim': 'Long ' * 145, 'evidence_ids': ['E001']}]
        body = {'summary': '阅读目的与结果。' * 80, 'paper_ids': ['P1'], 'findings': findings}
        parsed = manager._validate(task, roles.get('reader'), None, json.dumps(body))
        result = manager._completed_result(task, None, SimpleNamespace(artifact_refs={}), parsed)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['findings'], [findings[0]])
        self.assertEqual(len(result['error']['details']), 3)
        self.assertLessEqual(len(result['summary']), 600)

    def test_reviewer_accepts_blank_suggestions_only_when_no_action_is_needed(self):
        roles = deep_roles(scoped=True)
        ledger = SimpleNamespace(received_evidence=lambda _actor, eid: eid == 'E001')
        manager = DeepSubAgents(roles, None, ledger, 'main', {})
        claims = {cid: {'evidence_ids': ['E001']} for cid in ('K001', 'K002')}
        task = SubAgentTask('task-001', 'main', 'reviewer', 'Review P1', ['P1'], inputs={'claims': claims})
        supported = {'claim_id': 'K001', 'verdict': 'supported', 'reason': 'The excerpt supports the claim.',
                     'evidence_ids': ['E001'], 'next_action': 'none'}
        rewrite = {'claim_id': 'K002', 'verdict': 'partially_supported', 'reason': 'The estimate needs context.',
                   'evidence_ids': ['E001'], 'next_action': 'rewrite', 'suggestion': 'State the test condition.'}
        answer = {'summary': 'Reviewed both claims.', 'paper_ids': ['P1'], 'reviews': [supported, rewrite]}

        for blank in ('', ' \t\n', None):
            with self.subTest(blank=blank):
                supported['suggestion'] = blank
                parsed = manager._validate(task, roles.get('reviewer'), None, json.dumps(answer))
                self.assertIsNone(parsed.reviews[0].suggestion)
                self.assertEqual(parsed.reviews[1].suggestion, 'State the test condition.')

        rewrite['suggestion'] = ' '
        with self.assertRaises(ValidationError) as caught:
            manager._validate(task, roles.get('reviewer'), None, json.dumps(answer))
        self.assertEqual(caught.exception.errors()[0]['loc'], ('reviews', 1, 'suggestion'))

    def test_reviewer_can_use_budget_reserved_from_research(self):
        manager = DeepSubAgents(deep_roles(), None, None, 'main', {'max_total_model_calls': 12})
        manager.reliable, manager.reserve, manager.reviewer_reserve = True, 4, 4
        main = manager.observer('main', None)
        for step in range(1, 5):
            main('model_request', step=step, estimated_tokens=1)
        with self.assertRaises(GlobalBudgetExceeded):
            main('model_request', step=5, estimated_tokens=1)
        manager.tasks['task-001'] = {'task': {'agent_type': 'reviewer'}, 'status': 'running'}
        reviewer = manager.observer('task-001', None)
        reviewer('model_request', step=1, estimated_tokens=1)
        self.assertEqual(manager.budget.remaining, 7)

    def test_live_mode_creates_reviewer_task_when_main_never_delegates_review(self):
        with TemporaryDirectory() as root:
            settings = demo_settings(root) | {'demo': False, 'reliability': True, 'enable_subagents': True,
                                              'enable_claim_review': True,
                                              'subagent_options': {'max_subagent_tasks': 3, 'max_total_model_calls': 29}}
            run = run_deep(DeepDemoModel(exaggerated=True, delegate_review=False), {'arxiv': DemoProvider('arxiv')},
                           DemoDownloader(), settings=settings, child_model_for=lambda role, task: DeepDemoModel(role))
            tasks = json.loads((run / 'subagent_tasks.json').read_text(encoding='utf-8'))
            self.assertEqual([item['task']['agent_type'] for item in tasks], ['searcher', 'reader', 'reviewer'])
            self.assertEqual(tasks[-1]['status'], 'completed')
            reviews = json.loads((run / 'claim_reviews.json').read_text(encoding='utf-8'))
            self.assertTrue(all(row['reviewer_task_id'] == tasks[-1]['task']['task_id'] for row in reviews))
            usage = json.loads((run / 'usage.json').read_text(encoding='utf-8'))
            self.assertEqual(usage['reviewer_reserved_calls'], 4)
            self.assertLessEqual(usage['total']['model_calls'], 29)


if __name__ == '__main__':
    unittest.main()
