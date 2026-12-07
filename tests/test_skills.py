import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from context.builder import ContextBuilder
from core.agent import Agent
from core.runtime import AgentRuntime, RuntimeState
from models.mock_adapter import call, completion
from research.checkpoint import CheckpointStore
from skill_system.loader import SkillLoader
from skill_system.manager import DEFAULT_ROOT, SkillManager
from skill_system.registry import SkillRegistry
from skill_system.tools import skill_tools
from tools.registry import ToolRegistry


PROJECT = Path(__file__).resolve().parents[1]
LIT = 'literature-review'
REFERENCE = 'references/search-strategy.md'


def tool_message(messages):
    return json.loads(messages[-1]['content'])


class SkillLoaderTests(unittest.TestCase):
    def test_metadata_discovery_and_duplicate_names(self):
        loader = SkillLoader()
        registry = SkillRegistry.discover(DEFAULT_ROOT, loader)
        names = [item.name for item in registry.list_skills()]
        self.assertEqual(names, ['experiment-design', 'literature-review', 'paper-reading'])
        item = registry.get(LIT)
        self.assertEqual(item.version, '1.0')
        self.assertIn('检查首批结果', loader.load_skill(item).instructions)
        with self.assertRaisesRegex(ValueError, 'Duplicate skill'):
            registry.register(item)

    def test_invalid_and_unsafe_frontmatter_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'test-skill' / 'SKILL.md'
            path.parent.mkdir()
            for fields in ('name: Test--skill\ndescription: text', 'name: other-skill\ndescription: text',
                           'name: test-skill\ndescription: " "', 'name: test-skill\ndescription: [',
                           'name: test-skill\ndescription: !!python/object:example.Object {}'):
                with self.subTest(fields=fields):
                    path.write_text(f'---\n{fields}\n---\n# Body\n', encoding='utf-8')
                    with self.assertRaises(ValueError):
                        list(SkillLoader().discover(path.parent.parent))


class SkillManagerTests(unittest.TestCase):
    def test_progressive_context_duplicate_activation_and_state_isolation(self):
        state = RuntimeState.start('Original rules', 'Task')
        manager = SkillManager(DEFAULT_ROOT)
        manager.bind(state.skill_state)
        tools = skill_tools(manager, state)
        builder = ContextBuilder()
        before = builder.build(messages=state.messages, tools=tools.schemas(), skill_context=manager.context())
        args = json.dumps({'name': LIT})
        response = tools.execute('activate_skill', args)
        self.assertEqual(response['result']['status'], 'activated')
        self.assertNotIn('instructions', response['result'])
        missing = tools.execute('activate_skill', '{"name":"unknown"}')
        self.assertEqual(missing['error']['code'], 'SKILL_UNKNOWN')
        self.assertEqual(tools.execute('activate_skill', args)['result']['status'], 'already_active')
        after = builder.build(messages=state.messages, tools=tools.schemas(), skill_context=manager.context())
        self.assertNotIn('检查首批结果', before.messages[0]['content'])
        self.assertEqual(after.messages[0]['content'].count('检查首批结果'), 1)
        self.assertNotIn('先写一个可被证伪的假设', after.messages[0]['content'])
        self.assertGreater(after.estimate.skills, before.estimate.skills)
        self.assertGreater(after.estimate.input_tokens, before.estimate.input_tokens)
        self.assertEqual(after.estimate.system, before.estimate.system)
        self.assertEqual(state.messages[0]['content'], 'Original rules')
        self.assertEqual(state.skill_state['activation_history'], [{'name': LIT, 'batch': 1}])
        other = SkillManager(DEFAULT_ROOT)
        other.bind({})
        self.assertEqual(other.context()['active_skills'], {})

    def test_resources_are_scoped_versioned_and_read_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'skills'
            shutil.copytree(DEFAULT_ROOT, root)
            (root / LIT / 'references' / '.env').write_text('secret')
            (root / LIT / 'scripts').mkdir()
            (root / LIT / 'scripts' / 'example.py').write_text('raise RuntimeError()')
            try:
                (root / LIT / 'references' / 'link.md').symlink_to(root / 'paper-reading' / 'SKILL.md')
            except OSError:
                pass  # Some Windows accounts cannot create symlinks.
            state = RuntimeState.start('Rules', 'Task')
            manager = SkillManager(root)
            manager.bind(state.skill_state)
            tools = skill_tools(manager, state)
            read = lambda path: tools.execute('read_skill_resource', json.dumps({'name': LIT, 'path': path, 'limit': 10}))
            self.assertEqual(read(REFERENCE)['error']['code'], 'SKILL_NOT_ACTIVE')
            manager.activate(LIT, batch=0)
            self.assertEqual(read(REFERENCE)['result']['next_offset'], 10)
            for path in ('../SKILL.md', '/etc/hosts', 'C:/Windows/win.ini', 'references/.env',
                         'references\\search-strategy.md', 'references/link.md', 'scripts/example.py'):
                self.assertEqual(read(path)['error']['code'], 'SKILL_RESOURCE_DENIED')
            (root / LIT / REFERENCE).write_text('changed', encoding='utf-8')
            self.assertEqual(read(REFERENCE)['error']['code'], 'SKILL_RESOURCE_ERROR')

    def test_mixed_batch_cannot_execute_tools_or_expand_permissions(self):
        registry = ToolRegistry()
        called = []

        @registry.tool
        def existing_tool() -> int:
            """A tool the base agent is allowed to call."""
            called.append(True)
            return 1

        class MixedModel:
            def invoke(self, messages, tools):
                if len(messages) == 2:
                    calls = [call('activate', 'activate_skill', {'name': LIT}), call('action', 'existing_tool', {})]
                    return completion({'role': 'assistant', 'tool_calls': calls}, 'tool_calls')
                assert all(json.loads(item['content'])['error']['code'] == 'SKILL_REQUIRES_SOLO_CALL'
                           for item in messages[-2:])
                assert {tool['function']['name'] for tool in tools} == {
                    'existing_tool', 'activate_skill', 'read_skill_resource'}
                return completion({'role': 'assistant', 'content': 'Rejected the mixed batch.'}, 'stop')

        manager = SkillManager(DEFAULT_ROOT)
        AgentRuntime(trace=False, skill_manager=manager).run(Agent('test', 'Rules', MixedModel(), registry), 'Task')
        self.assertEqual(called, [])
        self.assertEqual(manager.context()['active_skills'], {})


class SkillSessionTests(unittest.TestCase):
    def test_manual_activation_is_saved_before_first_model_call(self):
        manager = SkillManager(DEFAULT_ROOT)
        state = RuntimeState.start('Rules', 'Task')

        class InspectModel:
            def invoke(self, messages, tools):
                assert '先写一个可被证伪的假设' in messages[0]['content']
                return completion({'role': 'assistant', 'content': 'Preloaded.'}, 'stop')

        runtime = AgentRuntime(trace=False, skill_manager=manager, initial_skills=('experiment-design',))
        runtime.run(Agent('test', 'Rules', InspectModel(), ToolRegistry()), 'Task', state=state)
        self.assertEqual(state.skill_state['activation_history'], [{'name': 'experiment-design', 'batch': 0}])

    def test_checkpoint_freezes_active_body_catalog_and_resource_versions(self):
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            root = temp / 'skills'
            shutil.copytree(DEFAULT_ROOT, root)
            root_state = {}
            original = SkillManager(root)
            original.bind(root_state)
            original.activate(LIT, batch=1)
            store = CheckpointStore(temp / 'skills.sqlite')
            store.create({'skill_state': root_state})
            (root / LIT / 'SKILL.md').write_text('Invalid updated on-disk body', encoding='utf-8')
            saved = CheckpointStore(store.path).load()['skill_state']
            resumed = SkillManager(root)
            resumed.bind(saved)
            self.assertIn('检查首批结果', resumed.context()['active_skills'][LIT]['instructions'])
            self.assertEqual(resumed.catalog(), original.catalog())
            self.assertIn('搜索策略', resumed.read_resource(LIT, REFERENCE, 0, 10)['text'])
            self.assertEqual(resumed.activate('experiment-design', batch=2)['status'], 'activated')

    def test_cli_compaction_and_resume_avoids_reactivation_and_search_replay(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'skills.sqlite'
            reports = Path(directory) / 'reports'

            def cli(*args):
                return subprocess.run([sys.executable, 'main.py', *map(str, args)], cwd=PROJECT, check=True,
                                      capture_output=True, text=True, timeout=25).stdout

            first = cli('--demo-skills', '--session', path, '--pause-after-batches', 3, '--output', reports)
            self.assertIn('Paused: 3 tool batches', first)
            result = cli('--resume', path, '--trace')
            self.assertIn('Context Compaction', result)
            self.assertIn('skill-experiment activate_skill', result)
            self.assertNotIn('[Tool Call] skill-review activate_skill', result)
            self.assertNotIn('[Tool Call] search search_papers', result)
            state = CheckpointStore(path).load()['runtime']
            self.assertEqual(list(state['skill_state']['active_skills']), [LIT, 'experiment-design'])
            self.assertNotIn('检查首批结果', state['messages'][0]['content'])
            evidence, = reports.glob('*/evidence.json')
            self.assertEqual(json.loads(evidence.read_text(encoding='utf-8'))['cited_ids'], ['P1', 'P2', 'P3'])
