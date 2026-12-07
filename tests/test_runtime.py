import json
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from core.agent import Agent
from core.runtime import AgentRuntime
from core.harness import AgentHarness
from models.mock_adapter import MockAdapter, call, completion
from models.openai_adapter import OpenAIAdapter
from tools.paper_tools import build_paper_registry
from tools.registry import ToolRegistry

class Scripted:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
    def invoke(self, messages, tools):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        return next(self.responses)

def final(text='done', reason='stop'):
    return completion({'role':'assistant','content':text}, reason)

def batch(*calls):
    return completion({'role':'assistant','content':None,'tool_calls':list(calls)}, 'tool_calls')

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.registry = build_paper_registry()
        self.runtime = AgentRuntime(trace=False)
    def agent(self, model, registry=None):
        return Agent('test','test instructions',model, self.registry if registry is None else registry)
    def test_mock_roundtrip(self):
        self.assertEqual(AgentHarness(self.runtime).run(self.agent(MockAdapter()),'demo'), '共找到 3 篇示例论文。')
    def test_direct_answer(self):
        m = Scripted(final())
        self.assertEqual(self.runtime.run(self.agent(m),'question'),'done')
        self.assertEqual(len(m.requests),1)
    def test_reuse_and_isolation(self):
        m=Scripted(final('one'),final('two'))
        a=Agent('a','instruction A',m,self.registry)
        b=Agent('b','instruction B',m,build_paper_registry(include_count=False))
        self.assertEqual(self.runtime.run(a,'task A'),'one')
        self.assertEqual(self.runtime.run(b,'task B'),'two')
        self.assertEqual(m.requests[1][0],[{'role':'system','content':'instruction B'},{'role':'user','content':'task B'}])
        self.assertEqual([t['function']['name'] for t in m.requests[1][1]],['search_papers'])
    def test_multiple_calls_and_error_feedback(self):
        m=Scripted(batch(call('a','search_papers',{'query':'Memory'}),call('b','missing',{})),final())
        self.runtime.run(self.agent(m),'demo')
        msgs=m.requests[1][0]
        self.assertEqual([x['role'] for x in msgs],['system','user','assistant','tool','tool'])
        self.assertEqual([x['tool_call_id'] for x in msgs[-2:]],['a','b'])
        self.assertTrue(json.loads(msgs[-2]['content'])['ok'])
        self.assertEqual(json.loads(msgs[-1]['content'])['error']['code'],'UNKNOWN_TOOL')
    def test_budget_prevents_pending_execution(self):
        registry=ToolRegistry(); executed=[]
        @registry.tool
        def mark() -> int:
            """Record an execution."""
            executed.append(1); return 1
        m=Scripted(batch(call('a','mark',{})))
        with self.assertRaisesRegex(RuntimeError,'Maximum'):
            AgentRuntime(max_steps=1,trace=False).run(self.agent(m,registry),'demo')
        self.assertEqual(executed,[])
    def test_unavailable_tool_reports_only_offered_options(self):
        model = Scripted(batch(call('search', 'search_papers', {'query': 'Memory'})), final())
        runtime = AgentRuntime(trace=False, turn_policy=lambda *_: ('Use the offered tool.', {'count_papers'}))
        self.assertEqual(runtime.run(self.agent(model), 'demo'), 'done')
        messages, _ = model.requests[1]
        failure = json.loads(messages[-1]['content'])['error']
        self.assertEqual(failure['code'], 'TOOL_NOT_AVAILABLE')
        self.assertEqual(failure['available_tools'], ['count_papers'])
    def test_invalid_batch_has_no_side_effect(self):
        registry=ToolRegistry(); executed=[]
        @registry.tool
        def mark() -> int:
            """Record an execution."""
            executed.append(1); return 1
        m=Scripted(batch(call('a','mark',{}),call('a','mark',{})))
        with self.assertRaisesRegex(RuntimeError,'duplicate'):
            self.runtime.run(self.agent(m,registry),'demo')
        self.assertEqual(executed,[])
    def test_abnormal_finish(self):
        with self.assertRaisesRegex(RuntimeError,'length'):
            self.runtime.run(self.agent(Scripted(final('partial','length'))),'demo')
    def test_openai_adapter(self):
        class FakeResponse:
            def __init__(self,data): self.data=data
            def model_dump(self,**kwargs): return deepcopy(self.data)
        class FakeCompletions:
            def create(self,**kwargs):
                assert kwargs['model']=='fake' and kwargs['stream'] is False
                assert kwargs['tool_choice']=='auto'
                return FakeResponse(MockAdapter().invoke(kwargs['messages'],kwargs['tools']))
        client=NS(chat=NS(completions=FakeCompletions()))
        self.assertEqual(self.runtime.run(self.agent(OpenAIAdapter(client,'fake')),'demo'),'共找到 3 篇示例论文。')
    def test_invalid_budget(self):
        for n in [0,-1,True]:
            with self.assertRaises(ValueError): AgentRuntime(n)
    def test_registry_regression(self):
        p=self.registry.schemas()[0]['function']['parameters']
        self.assertEqual(p['required'],['query'])
        self.assertFalse(p['additionalProperties'])
        self.assertEqual(p['properties']['limit']['default'],5)
        self.assertEqual(len(self.registry.execute('search_papers','{"query":"Agent","limit":2}')['result']),2)
        self.assertEqual(self.registry.execute('count_papers','{"papers":[]}')['result'],0)
        for raw in ['{}','{"query":"Agent","limit":"2"}','{"query":"Agent","limit":21}']:
            self.assertEqual(self.registry.execute('search_papers',raw)['error']['code'],'INVALID_ARGUMENTS')
        self.assertEqual(self.registry.execute('search_papers','{bad')['error']['code'],'INVALID_JSON')
