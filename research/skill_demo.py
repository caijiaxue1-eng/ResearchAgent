"""A fixed offline scenario that checks progressive skill loading on each turn."""
import json

from models.mock_adapter import call, completion
from .context_demo import ContextDemoClient


LITERATURE = 'literature-review'
EXPERIMENT = 'experiment-design'
REFERENCE = 'references/search-strategy.md'
LITERATURE_MARKER = '检查首批结果的相关性'
EXPERIMENT_MARKER = '先写一个可被证伪的假设'


class SkillDemoClient(ContextDemoClient):
    source = 'fixture-skills'


class SkillDemoModel:
    def invoke(self, messages, tools):
        system = messages[0]['content']
        last = messages[-1]
        step = last.get('tool_call_id')
        result = json.loads(last['content']) if step else None
        if result is not None and not result['ok']:
            raise RuntimeError(f'Skill demo encountered {result["error"]["code"]} at {step}')
        if step is None:
            if LITERATURE not in system or LITERATURE_MARKER in system or EXPERIMENT_MARKER in system:
                raise RuntimeError('Expected a metadata-only catalog before activation')
            calls = [call('skill-review', 'activate_skill', {'name': LITERATURE})]
        elif LITERATURE_MARKER not in system:
            raise RuntimeError('Expected active literature skill in the projected context')
        elif step == 'skill-review':
            if EXPERIMENT_MARKER in system:
                raise RuntimeError('An unrelated skill body was disclosed early')
            calls = [call('skill-reference', 'read_skill_resource', {'name': LITERATURE, 'path': REFERENCE})]
        elif step == 'skill-reference':
            if '检索' not in result['result']['text']:
                raise RuntimeError('Expected the search strategy reference')
            calls = [call('search', 'search_papers', {'query': 'offline skills demo', 'limit': 3})]
        elif step == 'search':
            calls = [call('read1', 'read_paper', {'paper_id': 'P1'})]
        elif step == 'read1':
            calls = [call('read2', 'read_paper', {'paper_id': 'P2'})]
        elif step == 'read2':
            calls = [call('read3', 'read_paper', {'paper_id': 'P3'})]
        elif step == 'read3':
            calls = [call('skill-experiment', 'activate_skill', {'name': EXPERIMENT})]
        elif step == 'skill-experiment' and EXPERIMENT_MARKER in system:
            return completion({'role': 'assistant', 'content': '# Skills demo\n\n'
                               '合成摘要支持三种示例路线 [P1] [P2] [P3]。\n\n'
                               '实验计划：固定数据、模型与检索预算，只改变记忆策略，记录任务指标。'}, 'stop')
        else:
            raise RuntimeError(f'Unexpected skill demo observation: {step}')
        return completion({'role': 'assistant', 'content': None, 'tool_calls': calls}, 'tool_calls')
