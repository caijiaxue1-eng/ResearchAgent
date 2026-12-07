import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from context.artifacts import ArtifactStore
from context.budget import ContextBudget
from context.builder import ContextBuilder
from context.compaction import completed_boundaries
from core.agent import Agent
from core.runtime import AgentRuntime
from mcp_integration.config import load_mcp_config
from mcp_integration.manager import MCPManager
from mcp_integration.workflow import build_mcp_registry
from models.mock_adapter import call, completion
from research.checkpoint import CheckpointStore


PROJECT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_scoped_read_uses_unicode_offsets_and_validates_the_digest(self):
        with TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            ref = store.put('学术🔎资料')
            artifact_id = ref['artifact_id']
            self.assertEqual(ref, store.put('学术🔎资料'))
            args = json.dumps({'artifact_id': artifact_id, 'offset': 2, 'limit': 2})
            registry = store.reader_registry({'3': ref})
            page = registry.execute('read_artifact', args)['result']
            self.assertEqual(page['text'], '🔎资')
            self.assertEqual(page['next_offset'], 4)
            other_session = store.reader_registry({})
            self.assertEqual(other_session.execute('read_artifact', args)['error']['code'], 'ARTIFACT_UNKNOWN')
            invalid = registry.execute('read_artifact', json.dumps({'artifact_id': '../secret'}))
            self.assertEqual(invalid['error']['code'], 'INVALID_ARGUMENTS')
            (Path(directory) / (artifact_id + '.txt')).write_text('modified', encoding='utf-8')
            self.assertEqual(registry.execute('read_artifact', args)['error']['code'], 'ARTIFACT_CORRUPT')

    @unittest.skipUnless(find_spec('mcp'), 'Install requirements-mcp.txt')
    def test_real_stdio_result_above_previous_limit_is_offloaded(self):
        class PagingModel:
            artifact_id = None

            def invoke(self, messages, tools):
                tool_call_id = messages[-1].get('tool_call_id')
                if tool_call_id == 'page':
                    chunk = json.loads(messages[-1]['content'])['result']
                    assert 'END OF MCP FIXTURE' in chunk['text']
                    assert '界' * 10 in chunk['text']
                    return completion({'role': 'assistant', 'content': 'Recovered document tail.'}, 'stop')
                if tool_call_id == 'doc':
                    ref = json.loads(messages[-1]['content'])['result']
                    assert ref['total_chars'] > 50_000
                    assert 'END OF MCP FIXTURE' not in messages[-1]['content']
                    assert len(messages[-1]['content']) < 800
                    self.artifact_id = ref['artifact_id']
                    calls = [call('page', 'read_artifact', {'artifact_id': self.artifact_id,
                                                           'offset': ref['total_chars'] - 140, 'limit': 140})]
                else:
                    calls = [call('doc', 'demo__large_text', {})]
                return completion({'role': 'assistant', 'tool_calls': calls}, 'tool_calls')

        config = load_mcp_config(PROJECT / 'mcp_servers.json')['demo']
        config.tools = ['large_text']
        with TemporaryDirectory() as directory, MCPManager({'demo': config}) as manager:
            model = PagingModel()
            agent = Agent('mcp', 'Read the synthetic document.', model, build_mcp_registry(manager))
            runtime = AgentRuntime(artifact_store=ArtifactStore(directory), trace=False)
            self.assertEqual(runtime.run(agent, 'Read the ending.'), 'Recovered document tail.')
            self.assertGreater((Path(directory) / (model.artifact_id + '.txt')).stat().st_size, 50_000)


class CompactionTests(unittest.TestCase):
    def test_unpaired_tool_batch_is_ineligible(self):
        original = [{'role': 'system', 'content': 'Rules'}, {'role': 'user', 'content': 'Task'},
                    {'role': 'assistant', 'tool_calls': [{'id': 'a'}, {'id': 'b'}]},
                    {'role': 'tool', 'tool_call_id': 'a', 'content': 'Result'}]
        self.assertEqual(completed_boundaries(original), (2, []))

    def test_artifacts_and_compaction_across_independent_processes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'session.sqlite'
            output = Path(directory) / 'reports'

            def cli(*args):
                result = subprocess.run([sys.executable, 'main.py', *map(str, args)], cwd=PROJECT, check=True,
                                        capture_output=True, text=True, timeout=25)
                return result.stdout

            first = cli('--provider', 'context-demo', '--context-window', 2500, '--reserve-output-tokens', 300,
                        '--keep-recent-batches', 1, '--offload-chars', 2048, '--min-cited-papers', 3,
                        '--output', output, '--session', path, '--pause-after-batches', 2)
            self.assertIn('Paused: 2 tool batches saved', first)
            initial = CheckpointStore(path).load()
            refs = initial['runtime']['artifact_refs']
            index, ref = next(iter(refs.items()))
            complete_result = initial['runtime']['messages'][int(index)]['content']
            artifact = output / '.artifacts' / initial['report_id'] / (ref['artifact_id'] + '.txt')
            self.assertEqual(artifact.read_bytes().decode(), complete_result)

            middle = cli('--resume', path, '--pause-after-batches', 5, '--trace')
            self.assertIn('[Tool Call] inspect read_artifact', middle)
            self.assertNotIn('[Tool Call] search search_papers', middle)
            self.assertIn('Context Compaction', middle)
            saved = CheckpointStore(path).load()['runtime']
            compacted = saved['compaction']
            self.assertIn('P1', compacted['summary']['read_paper_ids'])
            self.assertIn(ref['artifact_id'], compacted['summary']['artifact_ids'])
            self.assertEqual(saved['messages'][:len(initial['runtime']['messages'])], initial['runtime']['messages'])

            builder = ContextBuilder(ContextBudget(10_000, 0), keep_recent_batches=1)
            projected = builder.build(messages=saved['messages'], tools=[], artifact_refs=saved['artifact_refs'],
                                      compaction=compacted)
            self.assertEqual(projected.compaction, compacted)
            self.assertEqual(projected.messages[:2], saved['messages'][:2])
            suffix = projected.messages[3:]
            observed = {msg['tool_call_id'] for msg in suffix if msg['role'] == 'tool'}
            requested = {item['id'] for msg in suffix for item in msg.get('tool_calls', [])}
            self.assertEqual(observed, requested)

            last = cli('--resume', path, '--trace')
            self.assertNotIn('[Tool Call]', last)
            self.assertIn('Context Compaction', last)
            final = json.loads((output / initial['report_id'] / 'evidence.json').read_text(encoding='utf-8'))
            self.assertEqual(final['read_ids'], final['cited_ids'])
            self.assertEqual(final['cited_ids'], ['P1', 'P2', 'P3'])
