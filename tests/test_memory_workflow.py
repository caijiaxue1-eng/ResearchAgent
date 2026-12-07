import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from context.budget import ContextBudget
from context.builder import ContextBuilder
from context.token_counter import Utf8TokenCounter
from memory.manager import MemoryManager
from memory.models import MemoryDraft, evidence_digest
from memory.store import MemoryStore
from models.mock_adapter import call, completion
from research.checkpoint import CheckpointStore, ResearchPaused
from research.fixture import FixtureClient, ResearchMock
from research.memory_evaluation import evaluate
from research.memory_workflow_demo import MemoryDemoClient, MemoryDemoModel
from research.service import run_research
from research.subagent_demo import DemoParentModel, DemoWorkerModel, SubAgentDemoClient
from tools.registry import ToolRegistry
from test_memory_store import arxiv_record


PROJECT = Path(__file__).resolve().parents[1]
TASK = '比较 Synthetic Agent Memory 和长期记忆的检索方法'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tools_response(*calls):
    return completion({'role': 'assistant', 'content': None, 'tool_calls': list(calls)}, 'tool_calls')


class MemoryWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'memory.sqlite'
        self.output = self.root / 'runs'
        self.options = {'db': self.path, 'namespace': 'test'}
        self.memories = MemoryStore(self.path, namespace='test', dataset='fixture')

    def run_stage(self, stage='a', *, memory=None, **settings):
        return run_research(MemoryDemoModel(stage), MemoryDemoClient(stage), TASK, self.output,
                            memory_options=self.options if memory is None else memory, **settings)

    def command(self, *args):
        return subprocess.run([sys.executable, 'main.py', *args], cwd=PROJECT, check=True,
                              capture_output=True, encoding='utf-8', timeout=20,
                              env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}).stdout

    def test_two_processes_extract_three_types_and_obtain_fresh_citation_ids(self):
        common = ('--memory-db', str(self.path), '--memory-namespace', 'test', '--output', str(self.output))
        a, b = self.root / 'a.sqlite', self.root / 'b.sqlite'
        self.command('--demo-memory-task', 'a', '--session', str(a), *common)
        self.command('--demo-memory-task', 'b', '--memory-read-only', '--session', str(b), *common)
        snap_a, snap_b = CheckpointStore(a).load(), CheckpointStore(b).load()
        run_a, run_b = self.output / snap_a['report_id'], self.output / snap_b['report_id']
        self.assertEqual(read_json(run_a / 'evidence.json')['cited_ids'], ['P1'])
        self.assertEqual(read_json(run_b / 'evidence.json')['cited_ids'], ['P2'])
        self.assertEqual(snap_b['evidence']['queries'][0]['query'], 'id:1')
        records = self.memories.search()
        self.assertEqual({record.payload.memory_type for record in records}, {'semantic', 'episodic', 'procedural'})
        semantic, = [record for record in records if record.payload.memory_type == 'semantic']
        self.assertEqual(semantic.payload.paper_id, 'fixture:1')
        self.assertIn(semantic.payload.quote, snap_a['evidence']['papers']['P1']['abstract'])
        self.assertEqual(semantic.sources[0].verification, 'abstract_match')
        self.assertEqual(semantic.sources[0].original_paper_id, 'P1')
        self.assertEqual(semantic.sources[0].evidence_hash, evidence_digest(semantic.payload.quote))
        audit = read_json(run_b / 'memory_usage.json')
        self.assertIn(semantic.memory_id, audit['recalled_ids'])
        self.assertIn(semantic.memory_id, audit['accessed_ids'])
        self.assertEqual(semantic.observation_count, 1)

    def test_completed_sessions_commit_once_but_independent_observations_accumulate(self):
        checkpoint = self.root / 'b.sqlite'
        self.run_stage()
        run = self.run_stage('b', store=CheckpointStore(checkpoint))
        saved_store = CheckpointStore(checkpoint)
        saved = saved_store.load()
        retry = self.run_stage('b', store=saved_store, saved=saved)
        self.assertEqual(run, retry)
        record, = self.memories.search(memory_type='semantic')
        self.assertEqual(record.observation_count, 2)
        self.assertEqual({source.original_paper_id for source in record.sources}, {'P1', 'P2'})

    def test_memory_commit_failure_leaves_report_and_resume_skips_model(self):
        checkpoint = self.root / 'a.sqlite'
        store = CheckpointStore(checkpoint)
        with patch.object(MemoryStore, 'commit_run', side_effect=sqlite3.OperationalError('simulated write failure')):
            with self.assertRaisesRegex(RuntimeError, 'Report saved.*--resume'):
                self.run_stage(store=store)
        saved = store.load()
        self.assertTrue((self.output / saved['report_id'] / 'report.md').is_file())
        self.assertFalse(self.path.exists())
        with patch.object(MemoryDemoModel, 'invoke', side_effect=AssertionError('finished task should be reused')):
            run_research(MemoryDemoModel('a'), MemoryDemoClient('a'), TASK, self.output,
                         store=store, saved=saved)
        self.assertEqual(len(self.memories.search()), 3)

    def test_resume_keeps_snapshot_and_excludes_revoked_replies_from_projection(self):
        self.run_stage()
        checkpoint = self.root / 'b.sqlite'
        store = CheckpointStore(checkpoint)
        with self.assertRaises(ResearchPaused):
            self.run_stage('b', store=store, pause_after_batches=2)
        saved = store.load()
        record, = self.memories.search(memory_type='semantic')
        self.assertIn(record.memory_id, [item['memory_id'] for item in saved['runtime']['memory_state']['recalled']])
        self.memories.set_status(record.memory_id, 'invalidated')
        model = MemoryDemoModel('b')
        original_invoke = model.invoke
        observed = []

        def invoke(messages, tools):
            observed.append(messages)
            self.assertTrue(all(record.memory_id not in message['content'] for message in messages
                                if message['role'] in ('tool', 'assistant') and message.get('content')))
            return original_invoke(messages, tools)

        model.invoke = invoke
        run_research(model, MemoryDemoClient('b'), TASK, self.output, store=store, saved=saved)
        self.assertEqual(saved['runtime']['memory_state']['recalled'], store.load()['runtime']['memory_state']['recalled'])
        self.assertEqual(len(observed), 3)
        historical_result = next(message for message in observed[0] if message.get('tool_call_id') == 'recall2')
        self.assertEqual(json.loads(historical_result['content'])['error']['code'], 'MEMORY_UNAVAILABLE')

    def test_recall_budget_keyword_ranking_scope_and_invalidation(self):
        self.run_stage()
        counter = Utf8TokenCounter()
        no_recall = MemoryManager(**self.options, dataset='fixture', budget=0)
        no_recall.bind({}, TASK, counter)
        self.assertIsNone(no_recall.context_message())
        memory = MemoryManager(**self.options, dataset='fixture', top_k=1, budget=500)
        memory.bind({}, 'Synthetic Agent Memory A retrieval-based', counter)
        recall = memory.context_message()
        self.assertEqual(recall['role'], 'assistant')
        self.assertIsNone(memory.context_message(20))
        items = json.loads(recall['content'].split('\n', 1)[1])
        item, = items
        self.assertEqual(item['type'], 'semantic')
        self.assertLessEqual(counter.count(json.dumps(recall, ensure_ascii=False, separators=(',', ':'))), 500)
        self.assertEqual(self.memories.ranked('长期记忆', memory_type='episodic')[0].payload.task, TASK)
        self.assertEqual(self.memories.ranked('distant unrelated topic'), [])
        main, child = ToolRegistry(), ToolRegistry()
        memory.register(main)
        memory.register(child, scope=frozenset({item['memory_id']}))
        self.assertEqual({t['function']['name'] for t in child.schemas()}, {'read_memory'})
        self.assertTrue(child.execute('read_memory', json.dumps({'memory_id': item['memory_id']}))['ok'])
        private, = self.memories.search(memory_type='episodic')
        self.assertEqual(child.execute('read_memory', json.dumps({'memory_id': private.memory_id}))['error']['code'],
                         'MEMORY_SCOPE_DENIED')
        reply = main.execute('list_related_runs', json.dumps({'query': '长期记忆'}))
        self.assertEqual(reply['result'][0]['memory_id'], private.memory_id)
        self.memories.delete(item['memory_id'])
        self.assertIsNone(memory.context_message())
        self.assertEqual(child.execute('read_memory', json.dumps({'memory_id': item['memory_id']}))['error']['code'],
                         'MEMORY_UNAVAILABLE')

    def test_root_grants_only_read_memory_and_child_still_proves_current_evidence(self):
        self.run_stage()
        record, = self.memories.search(memory_type='semantic')
        test = self

        class Parent(DemoParentModel):
            def invoke(self, messages, tools):
                response = super().invoke(messages, tools)
                calls = response['choices'][0]['message'].get('tool_calls') or []
                for request in calls:
                    function = request['function']
                    if function['name'] == 'delegate_task' and 'reader' in function['arguments']:
                        arguments = json.loads(function['arguments'])
                        arguments['memory_ids'] = [record.memory_id]
                        function['arguments'] = json.dumps(arguments)
                return response

        class Reader(DemoWorkerModel):
            def invoke(self, messages, tools):
                names = {t['function']['name'] for t in tools}
                test.assertTrue('read_memory' in names and not names & {'search_memory', 'list_related_runs'})
                test.assertFalse(any('[Historical memory hints]' in (message.get('content') or '') for message in messages))
                if len(messages) == 2:
                    return tools_response(call('grant-read', 'read_memory', {'memory_id': record.memory_id}))
                memory_replies = [message for message in messages if message.get('tool_call_id') == 'grant-read']
                test.assertTrue(json.loads(memory_replies[0]['content'])['ok'])
                fresh = [message for message in messages
                         if message.get('tool_call_id') != 'grant-read'
                         and not any(request['id'] == 'grant-read' for request in message.get('tool_calls', []))]
                return super().invoke(fresh, tools)

        run = run_research(Parent(), SubAgentDemoClient(), TASK, self.output, subagent_options={},
                           memory_options=self.options,
                           child_model_for=lambda role, task: Reader(role) if task.memory_ids else DemoWorkerModel(role))
        reader = read_json(run / 'subagent_tasks.json')[1]
        self.assertEqual(reader['status'], 'completed')
        self.assertEqual(reader['task']['memory_ids'], [record.memory_id])
        self.assertEqual(read_json(run / 'evidence.json')['cited_ids'], ['P1', 'P2', 'P3'])

    def test_compaction_preserves_batches_and_omits_memory_snippets(self):
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'task'}]
        for kind, name in enumerate(('read_memory', 'read_paper')):
            identity = str(kind)
            messages += [
                {'role': 'assistant', 'content': None, 'tool_calls': [call(identity, name, {})]},
                {'role': 'tool', 'tool_call_id': identity,
                 'content': json.dumps({'ok': True, 'result': {'old_data': 'SENSITIVE' * (600 if kind == 0 else 1)}})}
            ]
        hint = {'role': 'assistant', 'content': 'historical data only'}
        builder = ContextBuilder(ContextBudget(600, 50), keep_recent_batches=1)
        context = builder.with_memory(builder.build(messages=messages, tools=[]), hint)
        self.assertEqual(context.messages[2], hint)
        self.assertGreater(context.estimate.memory, 0)
        self.assertLessEqual(context.estimate.input_tokens, 550)
        self.assertEqual(context.messages[-2:], messages[-2:])
        self.assertNotIn('SENSITIVE', context.messages[3]['content'])
        self.assertIn('SENSITIVE', messages[3]['content'])

    def test_invalid_report_does_not_write_memory_or_treat_old_id_as_evidence(self):
        self.run_stage()
        class StaleReport:
            def invoke(self, messages, tools):
                assert any('[Historical memory hints]' in (message.get('content') or '') for message in messages)
                return completion({'role': 'assistant', 'content': 'An old paper [P1].'}, 'stop')
        with self.assertRaisesRegex(ValueError, 'unknown or unread'):
            run_research(StaleReport(), MemoryDemoClient('b'), TASK, self.output, memory_options=self.options)
        self.assertEqual(len(self.memories.search()), 3)

    def test_disabled_memory_and_read_only_empty_store_do_not_create_database(self):
        run = run_research(ResearchMock(), FixtureClient(), TASK, self.output)
        self.assertFalse((run / 'memory_usage.json').exists())
        self.run_stage(memory=self.options | {'read_only': True})
        self.assertFalse(self.path.exists())

    def test_v1_store_can_be_read_and_migrated_in_place(self):
        self.run_stage()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("ALTER TABLE memory_sources DROP COLUMN metadata")
            db.execute("UPDATE memory_meta SET value='1' WHERE key='schema_version'")
        record, = self.memories.search(memory_type='semantic')
        self.assertEqual(record.sources[0].verification, 'recorded')
        self.run_stage('b')
        after = self.memories.get(record.memory_id)
        self.assertEqual(after.observation_count, 2)
        self.assertEqual({source.verification for source in after.sources}, {'recorded', 'abstract_match'})

    def test_research_recall_prefers_latest_version_and_skips_unverified_import(self):
        store = MemoryStore(self.path, namespace='test')
        new = store.upsert(arxiv_record('run-v2'))
        old = store.upsert(arxiv_record('run-v1', paper_id='arxiv:2310.08560v1'))
        self.assertEqual([item.memory_id for item in store.ranked('memory')], [new, old])
        memory = MemoryManager(**self.options, dataset='research')
        memory.bind({}, 'memory', Utf8TokenCounter())
        self.assertIsNone(memory.context_message())
        self.assertIsNone(memory._active(new))
        values = arxiv_record('run-verified').model_dump()
        values['sources'][0].update(provider='arxiv', verification='abstract_match', original_paper_id='P1')
        self.assertEqual(store.upsert(MemoryDraft.model_validate(values)), new)
        memory.bind({}, 'memory', Utf8TokenCounter())
        self.assertIn(new, memory.context_message()['content'])

    def test_extractor_leaves_credentials_and_generated_conclusions_out_of_memory(self):
        secret = 'sk-secret-dummy-for-test123'
        class Model(ResearchMock):
            def invoke(self, messages, tools):
                response = super().invoke(messages, tools)
                message = response['choices'][0]['message']
                if not messages[-1].get('tool_call_id'):
                    arguments = {'query': 'api_key=' + secret, 'limit': 2}
                    message['tool_calls'][0]['function']['arguments'] = json.dumps(arguments)
                if message.get('content'):
                    message['content'] += ' Generated paper conclusion outside the abstract.'
                return response

        run_research(Model(), FixtureClient(), f'{TASK} api_key={secret}', self.output, memory_options=self.options)
        values = self.memories.search()
        self.assertEqual({record.payload.memory_type for record in values}, {'semantic', 'episodic'})
        serialized = str([record.model_dump() for record in values])
        self.assertNotIn(secret, serialized)
        self.assertNotIn('Generated paper conclusion', serialized)

    def test_offline_comparison_captures_changed_query_without_citation_shortcut(self):
        off, auto, tools = evaluate(self.root)['results']
        self.assertEqual([item['first_query'] for item in (off, auto, tools)], ['all:"agent memory"', 'id:1', 'id:1'])
        self.assertEqual([item['citation_ids'] for item in (off, auto, tools)], [['P2']] * 3)
        self.assertEqual([item['external_searches'] for item in (off, auto, tools)], [1] * 3)
