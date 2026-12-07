"""An offline research run driven by action IDs, even after compaction."""
import json

from models.mock_adapter import call, completion
from .fixture import FixtureClient


class ContextDemoClient(FixtureClient):
    source = 'fixture-context'

    def __init__(self):
        super().__init__(3)

    def search(self, query, limit):
        papers = super().search(query, limit)
        for paper in papers:
            paper['abstract'] += ' OFFLINE_DEMO_ONLY. ' * 900
        return papers


class ContextDemoModel:
    def invoke(self, messages, tools):
        last = messages[-1]
        call_id = last.get('tool_call_id')
        if call_id is None:
            calls = [call('search', 'search_papers', {'query': 'offline context demo', 'limit': 3})]
        elif call_id == 'search':
            calls = [call('read1', 'read_paper', {'paper_id': 'P1'})]
        elif call_id == 'read1':
            payload = json.loads(last['content'])['result']
            if 'artifact_id' not in payload:
                raise RuntimeError('Context demo expected an offloaded abstract. Use --offload-chars 2048.')
            calls = [call('inspect', 'read_artifact', {'artifact_id': payload['artifact_id'], 'limit': 1400})]
        elif call_id == 'inspect':
            if 'OFFLINE_DEMO_ONLY' not in json.loads(last['content'])['result']['text']:
                raise RuntimeError('Context demo did not recover the original text')
            calls = [call('read2', 'read_paper', {'paper_id': 'P2'})]
        elif call_id == 'read2':
            calls = [call('read3', 'read_paper', {'paper_id': 'P3'})]
        elif call_id == 'read3':
            return completion({'role': 'assistant', 'content': '# Context demo\n\n'
                               'Synthetic paper abstracts were reviewed [P1] [P2] [P3].'}, 'stop')
        else:
            raise RuntimeError(f'Unexpected context demo observation: {call_id}')
        return completion({'role': 'assistant', 'content': None, 'tool_calls': calls}, 'tool_calls')
