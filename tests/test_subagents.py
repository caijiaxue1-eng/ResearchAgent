import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from context.artifacts import ArtifactStore
from context.compaction import compact_history
from core.runtime import RuntimeState
from models.mock_adapter import call, completion
from research.checkpoint import CheckpointStore
from research.evidence import EvidenceLedger, build_research_registry
from research.report import validate_citations
from research.subagent_demo import DemoWorkerModel, SubAgentDemoClient
from research.subagent_profiles import research_agents
from subagents.budget import GlobalBudgetExceeded, RunBudget
from subagents.factory import AgentFactory
from subagents.manager import SubAgentManager
from subagents.models import SubAgentTask
from tools.registry import ToolExecutionError


PROJECT = Path(__file__).resolve().parents[1]


def recorded_result(content):
    return completion({'role': 'assistant', 'content': json.dumps(content)}, 'stop')


def model_calls(*calls):
    return completion({'role': 'assistant', 'tool_calls': list(calls)}, 'tool_calls')


def manager_for(directory, model_for=None, **limits):
    ledger = EvidenceLedger(SubAgentDemoClient())
    ledger.provenance = []
    factory = AgentFactory(model_for=model_for or (lambda role, task: DemoWorkerModel(role)),
                           tools_for=lambda spec, task: build_research_registry(
                               ledger, actor=task.task_id, allowed_tools=spec.allowed_tools, paper_scope=set(task.paper_ids)),
                           artifact_root=Path(directory), options={}, max_steps=limits.get('max_child_steps', 6),
                           trace=False)
    return SubAgentManager(research_agents(), factory, ledger, 'root', limits)


class SubAgentTests(unittest.TestCase):
    def test_registry_factory_scopes_tools_and_state(self):
        with TemporaryDirectory() as directory:
            manager = manager_for(directory)
            self.assertEqual([x['name'] for x in manager.registry.catalog()], ['searcher', 'reader', 'reviewer'])
            reader = manager.registry.get('reader')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                manager.registry.register(reader)
            one = SubAgentTask('task-001', 'root', 'reader', 'Read only P1', ['P1'])
            two = SubAgentTask('task-002', 'root', 'reader', 'Read only P2', ['P2'])
            agent, harness, state, scope = manager.factory.create(reader, one, manager.observer)
            other, other_harness, other_state, other_scope = manager.factory.create(reader, two, manager.observer)
            self.assertEqual(json.loads(scope), {'objective': 'Read only P1', 'paper_ids': ['P1']})
            self.assertNotIn('Read only P2', str(state.messages))
            self.assertTrue(other_scope.endswith('["P2"]}'))
            self.assertIsNot(agent.registry, other.registry)
            self.assertIsNot(state, other_state)
            self.assertIsNot(harness.runtime.skill_manager, other_harness.runtime.skill_manager)
            harness.runtime.prepare_skills(state)
            self.assertEqual(list(state.skill_state['active_skills']), ['paper-reading'])
            self.assertEqual(other_state.skill_state, {})
            for tool in ('search_papers', 'delegate_task', 'get_subagent_result'):
                self.assertEqual(agent.registry.execute(tool, '{}')['error']['code'], 'UNKNOWN_TOOL')
            denied = agent.registry.execute('read_paper', '{"paper_id":"P2"}')
            self.assertEqual(denied['error']['code'], 'PAPER_SCOPE_DENIED')

    def test_shared_ids_and_delivery_gate(self):
        with TemporaryDirectory() as directory:
            manager = manager_for(directory)
            first = manager.run('searcher', 'Find papers', [])
            second = manager.run('searcher', 'Find the same papers', [])
            self.assertEqual(first['paper_ids'], second['paper_ids'])
            self.assertEqual(len(manager.ledger.queries), 1)
            self.assertTrue(any(x.get('cached') for x in manager.ledger.provenance))
            result = manager.run('reader', 'Compare the abstracts', ['P1', 'P2'])
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(manager.ledger.read_ids, {'P1', 'P2'})
            with self.assertRaisesRegex(ValueError, 'without evidence delivered'):
                validate_citations('A result [P1].', manager.ledger)
            observer = manager.observer('main', RuntimeState.start('rules', 'task'))
            observer('tool_result', step=1, name='delegate_task', call_id='child',
                     result={'ok': True, 'result': result}, reference=None)
            self.assertEqual(validate_citations('A result [P1].', manager.ledger), ['P1'])
            self.assertIs(manager.get_result(result['task_id']), result)

    def test_invalid_child_evidence_and_unknown_scope_fail_cleanly(self):
        class ForgingModel:
            def invoke(self, messages, tools):
                if len(messages) == 2:
                    return model_calls(call('read', 'read_paper', {'paper_id': 'P1'}))
                return recorded_result({'summary': 'Read one paper.', 'paper_ids': ['P1'],
                                        'findings': [{'claim': 'Accuracy doubled.', 'evidence': [
                                            {'paper_id': 'P1', 'quote': 'The accuracy doubled.'}]}]})

        with TemporaryDirectory() as directory:
            manager = manager_for(directory, model_for=lambda role, task: ForgingModel())
            manager.ledger.search('seed', 2)
            with self.assertRaises(ToolExecutionError) as unknown:
                manager.run('reader', 'Compare', ['P99'])
            self.assertEqual(unknown.exception.code, 'SUBAGENT_PAPER_SCOPE')
            failed = manager.run('reader', 'Compare', ['P1'])
            self.assertEqual(failed['error']['code'], 'SUBAGENT_INVALID_RESULT')
            self.assertEqual(manager.get_result(failed['task_id'])['status'], 'failed')
            self.assertEqual(manager.ledger.delivered_ids, set())

    def test_budget_reserves_parent_call_and_limits_task_count(self):
        with TemporaryDirectory() as directory:
            manager = manager_for(directory, max_total_model_calls=3, max_subagent_tasks=1)
            budget = manager.budget
            budget.request('main', 1, 400)
            failed = manager.run('searcher', 'Find candidates', [])
            self.assertEqual(failed['error']['code'], 'SUBAGENT_BUDGET')
            self.assertEqual(budget.remaining, 1)
            with self.assertRaises(ToolExecutionError) as more:
                manager.run('searcher', 'Retry', [])
            self.assertEqual(more.exception.code, 'SUBAGENT_TASK_LIMIT')
            budget.request('main', 2, 450)
            with self.assertRaises(GlobalBudgetExceeded):
                budget.request('main', 3, 500)
            self.assertEqual(budget.usage()['total']['model_calls'], 3)
            self.assertEqual(RunBudget(saved={'calls': budget.calls}, **budget.limits).remaining, 0)

    def test_child_artifact_names_are_isolated(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = ArtifactStore(root / 'task-001')
            ref = first.put('synthetic child-owned payload')
            request = json.dumps({'artifact_id': ref['artifact_id']})
            self.assertTrue(first.reader_registry({'3': ref}).execute('read_artifact', request)['ok'])
            second = ArtifactStore(root / 'task-002')
            self.assertEqual(second.reader_registry({}).execute('read_artifact', request)['error']['code'],
                             'ARTIFACT_UNKNOWN')

    def test_compaction_keeps_task_id_without_child_history(self):
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'task'},
                    {'role': 'assistant', 'tool_calls': [call('d', 'delegate_task', {})]},
                    {'role': 'tool', 'tool_call_id': 'd', 'content': json.dumps({'ok': True, 'result': {
                        'task_id': 'task-001', 'status': 'completed', 'summary': 'A long delegated result'}})}]
        compact = compact_history(messages, 2, len(messages), {})['summary']
        self.assertEqual(compact['subagent_tasks'], {'task-001': 'completed'})
        self.assertNotIn('A long delegated result', str(compact))


class SubAgentSessionTests(unittest.TestCase):
    def test_cli_resume_preserves_task_ids_usage_and_compaction(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'subagents.sqlite'
            output = Path(directory) / 'reports'

            def cli(*args):
                result = subprocess.run([sys.executable, 'main.py', *map(str, args)], cwd=PROJECT, check=True,
                                        capture_output=True, text=True, timeout=30)
                return result.stdout

            paused = cli('--demo-subagents', '--session', path, '--pause-after-batches', 1, '--output', output,
                         '--context-window', 2600, '--reserve-output-tokens', 300, '--keep-recent-batches', 1)
            self.assertIn('Paused: 1 tool batches', paused)
            before = CheckpointStore(path).load()
            self.assertEqual(list(before['subagents']['tasks']), ['task-001'])
            self.assertEqual(len(before['subagents']['budget']['calls']), 3)
            resumed = cli('--resume', path, '--trace')
            self.assertNotIn('[Tool Call] search search_papers', resumed)
            self.assertIn('Context Compaction', resumed)
            self.assertIn('recover-reader get_subagent_result', resumed)
            final = CheckpointStore(path).load()
            self.assertEqual(final['subagents']['tasks']['task-001'], before['subagents']['tasks']['task-001'])
            self.assertEqual(len(final['subagents']['budget']['calls']), 11)
            run = output / final['report_id']
            self.assertEqual(json.loads((run / 'evidence.json').read_text(encoding='utf-8'))['cited_ids'], ['P1', 'P2', 'P3'])
            usage = json.loads((run / 'usage.json').read_text(encoding='utf-8'))
            self.assertEqual(usage['total']['model_calls'], 11)
            records = json.loads((run / 'subagent_tasks.json').read_text(encoding='utf-8'))
            self.assertEqual([record['task']['agent_type'] for record in records], ['searcher', 'reader', 'reviewer'])
            self.assertTrue((run / 'execution_trace.jsonl').is_file())
            self.assertNotIn('[Tool Call]', cli('--resume', path, '--trace'))
