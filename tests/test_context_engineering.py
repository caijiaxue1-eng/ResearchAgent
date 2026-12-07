import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from context.budget import ContextBudget, ContextBudgetExceeded
from context.builder import ContextBuilder
from context.token_counter import Utf8TokenCounter
from context.usage import api_usage, total_api_usage
from core.agent import Agent
from core.runtime import AgentRuntime, RuntimeState
from models.mock_adapter import completion
from research.checkpoint import CheckpointStore, ResearchPaused
from research.fixture import FixtureClient, ResearchMock
from research.service import run_research
from tools.registry import ToolRegistry


class ContextBuilderTests(unittest.TestCase):
    def test_utf8_counter_accounts_for_multibyte_input(self):
        counter = Utf8TokenCounter()
        self.assertEqual(counter.count(''), 0)
        self.assertEqual(counter.count('abcd'), 2)
        self.assertEqual(counter.count('论文摘要'), 4)

    def test_builder_counts_copies_and_preserves_tool_message_pairs(self):
        class CharacterCounter:
            name = 'test-characters'

            def count(self, text):
                return len(text)

        builder = ContextBuilder(counter=CharacterCounter())
        messages = [
            {'role': 'system', 'content': 'Review papers.'},
            {'role': 'user', 'content': '论文'},
            {'role': 'assistant', 'tool_calls': [{'id': 'search-1'}]},
            {'role': 'tool', 'tool_call_id': 'search-1', 'content': '{"result": "P1"}'},
        ]
        tools = [{'type': 'function', 'function': {'name': 'search_papers'}}]
        context = builder.build(messages=messages, tools=tools)
        self.assertEqual(context.messages, messages)
        self.assertEqual(context.tools, tools)
        estimates = (context.estimate.system, context.estimate.user, context.estimate.assistant_history,
                     context.estimate.tool_history, context.estimate.tool_schemas)
        self.assertEqual(context.estimate.input_tokens, sum(estimates))
        self.assertTrue(all(estimate > 0 for estimate in estimates))
        context.messages[2]['tool_calls'][0]['id'] = 'changed'
        context.tools[0]['function']['name'] = 'changed'
        self.assertEqual(messages[2]['tool_calls'][0]['id'], messages[3]['tool_call_id'])
        self.assertEqual(tools[0]['function']['name'], 'search_papers')

    def test_budget_allows_exact_boundary_and_blocks_before_model_call(self):
        budget = ContextBudget(12000, 2000)
        self.assertEqual(budget.input_limit, 10000)
        budget.check(10000)
        with self.assertRaises(ContextBudgetExceeded):
            budget.check(10001)
        with self.assertRaises(ValueError):
            ContextBudget(100, 100)
        with self.assertRaises(ValueError):
            ContextBudget(reserve_output=1)

        class NoModel:
            def invoke(self, *args):
                raise AssertionError('An over-budget request must not call the model')

        agent = Agent('test', 'A system message.', NoModel(), ToolRegistry())
        state = RuntimeState.start(agent.instructions, 'A task.')
        builder = ContextBuilder(ContextBudget(5, 0))
        with self.assertRaisesRegex(ContextBudgetExceeded, 'Before model call 1'):
            AgentRuntime(trace=False, context_builder=builder).run(agent, 'A task.', state=state)
        self.assertEqual(state, RuntimeState.start(agent.instructions, 'A task.'))


class ContextSessionTests(unittest.TestCase):
    def test_usage_aliases_and_missing_counters(self):
        missing = api_usage(1, None)
        partial = api_usage(2, {'prompt_tokens': 0, 'completion_tokens': None})
        aliased = api_usage(3, {'input_tokens': 10, 'output_tokens': 3})
        self.assertEqual(total_api_usage([missing, partial, aliased]),
                         {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13,
                          'calls_with_total': 1, 'calls_observed': 3})
        self.assertIsNone(total_api_usage([missing])['total_tokens'])

    def test_usage_and_context_options_survive_session_resume(self):
        class ReportingMock(ResearchMock):
            def invoke(self, messages, tools):
                response = super().invoke(messages, tools)
                response['usage'] = {'prompt_tokens': 20, 'completion_tokens': 5, 'total_tokens': 25}
                return response

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'progress.sqlite'
            options = {'context_window': 24000, 'reserve_output': 4000}
            with self.assertRaises(ResearchPaused):
                run_research(ReportingMock(3), FixtureClient(3), 'task', str(Path(directory) / 'reports'),
                             min_cited_papers=3, store=CheckpointStore(path), pause_after_batches=2,
                             context_options=options)
            store = CheckpointStore(path)
            saved = store.load()
            self.assertEqual(total_api_usage(saved['runtime']['usage'])['total_tokens'], 50)
            self.assertEqual(saved['evidence']['read_ids'], ['P1', 'P2'])
            project = Path(__file__).resolve().parents[1]
            rejected = subprocess.run([sys.executable, 'main.py', '--resume', str(path), '--context-window', '4100'],
                                      cwd=project, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('Before model call 3', rejected.stderr)
            self.assertEqual(store.load(), saved)
            run = run_research(ReportingMock(3), FixtureClient(3), **saved['settings'], store=store, saved=saved)
            saved = store.load()
            self.assertEqual(saved['settings']['context_options'], options)
            self.assertEqual([record['step'] for record in saved['runtime']['usage']], [1, 2, 3, 4])
            self.assertEqual(total_api_usage(saved['runtime']['usage'])['total_tokens'], 100)
            self.assertEqual(json.loads((run / 'evidence.json').read_text(encoding='utf-8'))['cited_ids'],
                             ['P1', 'P2', 'P3'])
