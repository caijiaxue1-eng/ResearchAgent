import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from research.deep.demo import DeepDemoModel, DemoDownloader, DemoProvider, _request
from research.deep.evaluate import demo_settings
from research.deep.session import run_deep


class RoleProbe(DeepDemoModel):
    forbidden_calls = {
        'main': ('search_papers', {'query': 'bypass the searcher', 'limit': 1}),
        'searcher': ('fetch_paper_pdf', {'paper_id': 'P1'}),
        'reader': ('search_papers', {'query': 'bypass the searcher', 'limit': 1}),
        'reviewer': ('search_paper_chunks', {'paper_id': 'P1', 'query': 'retrieval scored'}),
    }

    def __init__(self, role='main'):
        super().__init__(role, exaggerated=role == 'main')
        self.offered = None

    def invoke(self, messages, tools):
        if self.offered is None:
            self.offered = {item['function']['name'] for item in tools}
            tool, arguments = self.forbidden_calls[self.role]
            return _request('attempt-outside-role', tool, **arguments)
        if self.role == 'reviewer' and messages[-1].get('tool_call_id') == 'attempt-outside-role':
            return _request('review-E001', 'read_evidence', evidence_id='E001')
        return super().invoke(messages, tools)


class ResearchRolePermissionsTests(unittest.TestCase):
    def test_new_tasks_block_out_of_role_calls_and_publish_verified_report(self):
        actors = {role: RoleProbe(role) for role in ('main', 'searcher', 'reader', 'reviewer')}
        with TemporaryDirectory() as directory:
            settings = demo_settings(directory) | {
                'enable_subagents': True, 'enable_claim_review': True, 'tables_enabled': True,
            }
            run = run_deep(actors['main'], {'arxiv': DemoProvider('arxiv')}, DemoDownloader(), settings=settings,
                           child_model_for=lambda role, task: actors[role])
            trace = [json.loads(line) for line in (run / 'execution_trace.jsonl').read_text().splitlines()]
            evidence = json.loads((run / 'evidence.json').read_text())
            usage = json.loads((run / 'usage.json').read_text())

        self.assertEqual(actors['main'].offered, {'delegate_task', 'get_subagent_result', 'read_evidence'})
        self.assertEqual(actors['searcher'].offered, {'search_papers', 'read_paper'})
        self.assertIn('read_paper_table', actors['reader'].offered)
        self.assertIn('register_table_evidence', actors['reader'].offered)
        self.assertNotIn('search_papers', actors['reader'].offered)
        self.assertEqual(actors['reviewer'].offered, {'read_evidence'})
        roles = {'main': 'main'} | {event['actor']: event['agent_type'] for event in trace
                                   if event['event'] == 'delegated'}
        probe_calls = [event for event in trace if event['event'] == 'tool_result'
                       and event['call_id'] == 'attempt-outside-role']
        self.assertEqual({roles[event['actor']] for event in probe_calls}, set(actors))
        self.assertTrue(all(not event['ok'] and event['error_code'] == 'UNKNOWN_TOOL' for event in probe_calls))
        self.assertEqual([roles[event['actor']] for event in trace if event['event'] == 'tool_result'
                          and event['tool'] == 'search_papers' and event['ok']], ['searcher'])
        self.assertEqual(roles[evidence['records']['E001']['extracted_by']], 'reader')
        self.assertEqual(evidence['status'], 'completed')
        self.assertEqual(evidence['cited_evidence_ids'], ['E001'])
        self.assertTrue(usage['scope_tools_by_role'])
