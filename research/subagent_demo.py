"""Fixed replay for verifying parent/child orchestration without model credentials."""
import json

from models.mock_adapter import call, completion
from .fixture import FixtureClient


class SubAgentDemoClient(FixtureClient):
    source = 'fixture-subagents'

    def __init__(self):
        super().__init__(3)


def _tool_calls(*calls):
    return completion({'role': 'assistant', 'content': None, 'tool_calls': list(calls)}, 'tool_calls')


def _answer(content):
    return completion({'role': 'assistant', 'content': content}, 'stop')


def demo_report(paper_ids):
    citations = ' '.join(f'[{ref}]' for ref in paper_ids)
    return _answer('# SubAgent offline demo\n\n'
                   f'Synthetic summaries illustrate three memory strategies {citations}.\n\n'
                   'Proposed experiment: keep the data and model fixed and vary the memory strategy.')


class DemoParentModel:
    """Choose the next tool from the most recent observation, including on resume."""

    def invoke(self, messages, tools):
        last = messages[-1]
        step = last.get('tool_call_id')
        if step is None:
            return _tool_calls(call('delegate-search', 'delegate_task', {
                'agent_type': 'searcher', 'task': 'Find candidate papers about long-term memory.', 'paper_ids': []}))
        envelope = json.loads(last['content'])
        if not envelope['ok'] or envelope['result'].get('status') == 'failed':
            return _answer('The delegated work could not finish within this demo’s limits.')
        result = envelope['result']
        if step == 'delegate-search':
            return _tool_calls(call('delegate-read', 'delegate_task', {
                'agent_type': 'reader', 'task': 'Read and compare the proposed memory methods.',
                'paper_ids': result['paper_ids']}))
        if step == 'delegate-read':
            return _tool_calls(call('delegate-review', 'delegate_task', {
                'agent_type': 'reviewer', 'task': 'Check the cited abstracts and propose a controlled comparison.',
                'paper_ids': result['paper_ids']}))
        if step == 'delegate-review':
            return _tool_calls(call('recover-reader', 'get_subagent_result', {'task_id': 'task-002'}))
        if step == 'recover-reader':
            return demo_report(result['paper_ids'])
        raise RuntimeError('Unexpected parent demo observation')


class DemoWorkerModel:
    def __init__(self, role):
        self.role = role

    def invoke(self, messages, tools):
        names = {tool['function']['name'] for tool in tools}
        if {'delegate_task', 'get_subagent_result'} & names:
            raise RuntimeError('Worker received parent-only tools')
        scope = json.loads(messages[1]['content'])
        if len(messages) == 2:
            if self.role == 'searcher':
                return _tool_calls(call('search', 'search_papers', {'query': 'fixture long-term memory', 'limit': 3}))
            return _tool_calls(*(call(f'read-{ref}', 'read_paper', {'paper_id': ref}) for ref in scope['paper_ids']))
        observations = [json.loads(msg['content']) for msg in messages if msg['role'] == 'tool']
        if not all(record['ok'] for record in observations):
            raise RuntimeError('Worker observed a failed tool execution')
        if self.role == 'searcher':
            return _answer(json.dumps({'summary': 'Found synthetic candidate titles.',
                                       'paper_ids': [paper['paper_id'] for paper in observations[-1]['result']]}))
        papers = [record['result'] for record in observations]
        findings = [{'claim': 'The abstract describes a synthetic memory method.',
                     'evidence': [{'paper_id': paper['paper_id'], 'quote': paper['abstract']}]} for paper in papers]
        return _answer(json.dumps({'summary': 'Checked the assigned synthetic abstracts.',
                                   'paper_ids': [paper['paper_id'] for paper in papers],
                                   'findings': findings,
                                   'limitations': ['The example uses synthetic abstract-level evidence.']}))
