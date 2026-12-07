"""Two separate offline tasks. B can use A's history and re-read fresh evidence."""
import json

from models.mock_adapter import call, completion
from .fixture import FixtureClient


class MemoryDemoClient(FixtureClient):
    def __init__(self, stage):
        super().__init__(paper_count=2)
        self.source = f'fixture-memory-{stage}'

    def search(self, query, limit):
        papers = super().search(query, 2)
        if self.source.endswith('-b'):
            papers.reverse()
        return papers[:limit]


def _calls(*calls):
    return completion({'role': 'assistant', 'content': None, 'tool_calls': list(calls)}, 'tool_calls')


class MemoryDemoModel:
    def __init__(self, stage, *, use_memory_tools=True):
        self.stage = stage
        self.use_memory_tools = use_memory_tools

    def invoke(self, messages, tools):
        last = messages[-1]
        call_id = last.get('tool_call_id')
        names = {tool['function']['name'] for tool in tools}
        if call_id is None:
            if self.stage == 'b' and self.use_memory_tools and 'search_memory' in names:
                return _calls(call('recall1', 'search_memory', {'query': 'Synthetic Agent Memory retrieval',
                                                                'memory_type': 'semantic'}))
            hints = next((message['content'].split('\n', 1)[1] for message in messages
                          if message['content'] and message['content'].startswith('[Historical memory hints]')), '[]')
            known = json.loads(hints)
            stable_id = next((item['stable_paper_id'] for item in known if item.get('stable_paper_id') == 'fixture:1'), None)
            return self._fresh_search(stable_id)
        if call_id == 'recall1':
            result = json.loads(last['content'])
            candidates = result['result'] if result['ok'] else []
            match = next((item for item in candidates if item.get('stable_paper_id') == 'fixture:1'), None)
            if match:
                return _calls(call('recall2', 'read_memory', {'memory_id': match['memory_id']}))
            return self._fresh_search()
        if call_id == 'recall2':
            result = json.loads(last['content'])
            stable_id = result['result']['stable_paper_id'] if result['ok'] else None
            return self._fresh_search(stable_id)
        if call_id == 'search':
            ref = 'P1' if self.stage == 'a' else 'P2'
            return _calls(call('paper', 'read_paper', {'paper_id': ref}))
        ref = 'P1' if self.stage == 'a' else 'P2'
        return completion({'role': 'assistant', 'content': (
            f'# 离线记忆演示 {self.stage.upper()}\n\n'
            f'已在当前任务重新读取检索式记忆的合成摘要 [{ref}]。')}, 'stop')

    @staticmethod
    def _fresh_search(stable_id=None):
        expression = 'id:' + stable_id.split(':', 1)[1] if stable_id else 'all:"agent memory"'
        return _calls(call('search', 'search_papers', {'query': expression, 'limit': 2}))
