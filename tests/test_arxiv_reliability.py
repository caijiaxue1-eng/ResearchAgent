"""Deterministic regression tests for the observed arXiv research failures."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from context.builder import ContextBuilder
from models.mock_adapter import call, completion
from research.checkpoint import CheckpointStore
from research.deep.agents import DeepSubAgents, deep_roles
from research.deep.claims import repair_answer, recover_source_evidence, validate_evidence, parse_answer
from research.deep.cli import RELIABLE_SUBAGENT_OPTIONS
from research.deep.demo import DemoDownloader, DemoProvider, DeepDemoModel, RESULT, _answer, _request
from research.deep.documents import DocumentStore
from research.deep.evaluate import demo_settings
from research.deep.ledger import DeepLedger, ResourceBudget, build_registry
from research.deep.progress import turn_policy
from research.deep.session import run_deep
from subagents.budget import RunBudget, GlobalBudgetExceeded
from subagents.models import SubAgentTask


def observe(ledger, actor, data):
    ledger.observe_context(actor, [{'role':'tool','content':json.dumps({'ok':True,'result':data})}])


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.providers = {'arxiv-mcp': DemoProvider('arxiv-mcp')}
        self.ledger = DeepLedger(self.providers, DocumentStore(self.root/'docs.sqlite', self.root/'docs', 'fixture'),
                                 DemoDownloader(), ResourceBudget())
        self.ledger.search('test', 1, None, 'main')
        self.builder = ContextBuilder.from_options(context_window=32000, reserve_output=4096)

    def test_span_selection_requires_observed_source_and_preserves_exact_quote(self):
        l = self.ledger
        registry = build_registry(l, actor='task-001', paper_scope={'P1'})
        args = json.dumps({'paper_id':'P1','span_id':'S01'})
        self.assertEqual(registry.execute('register_evidence_span',args)['error']['code'], 'EVIDENCE_NOT_SEEN')
        abstract = registry.execute('read_paper','{"paper_id":"P1"}')['result']
        observe(l, 'task-001', abstract)
        result = registry.execute('register_evidence_span',args)
        self.assertTrue(result['ok'])
        record = l.evidence[result['result']['evidence_id']]
        self.assertEqual(record['quote'], abstract['abstract'][record['start_offset']:record['end_offset']])
        self.assertEqual(record['evidence_type'], 'abstract')
        l.check_record(record)
        denied = build_registry(l, actor='reviewer', allowed={'read_evidence'})
        self.assertEqual(denied.execute('register_evidence_span',args)['error']['code'],'UNKNOWN_TOOL')

    def test_partial_child_retains_verified_ids_not_unvalidated_claims(self):
        l = self.ledger
        observe(l, 'task-001', l.paper('P1'))
        eid = l.register_span('task-001','P1',None,'S01')['evidence_id']
        manager = DeepSubAgents(deep_roles(), None, l, 'parent', {})
        manager.reliable = True
        task = SubAgentTask('task-001','parent','reader','read',['P1'])
        failed = manager._failure(task,'SUBAGENT_INVALID_RESULT','bad JSON')
        partial = manager._recover_result(task,failed)
        self.assertEqual(partial['status'],'partial')
        self.assertEqual(partial['registered_evidence_ids'],[eid])
        self.assertEqual(partial['findings'],[])
        self.assertFalse(l.received_evidence('main',eid))

    def test_finalizer_delivers_shared_evidence_and_rejects_unknown_id(self):
        l = self.ledger
        observe(l,'task-001',l.paper('P1'))
        eid = l.register_span('task-001','P1',None,'S01')['evidence_id']
        self.assertFalse(l.received_evidence('main',eid))
        class Model:
            def invoke(self,messages,tools,**kwargs):
                supplied = json.loads(messages[1]['content'])['available_evidence']
                assert supplied[eid] == l.evidence[eid]
                return _answer({'title':'test','claims':[
                    {'statement':'A toy retrieval memory benchmark is described.','claim_type':'fact','evidence_ids':[eid]},
                    {'statement':'invented','claim_type':'fact','evidence_ids':['E999']}], 'limitations':[]})
        budget = RunBudget(max_total_model_calls=4)
        repaired = repair_answer(Model(),'',None,l,budget,self.builder,require_review=True,research_task='test',recover_shared=True)
        self.assertEqual(repaired['status'],'repaired')
        self.assertTrue(l.received_evidence('main',eid))
        self.assertEqual(len(validate_evidence(parse_answer(repaired['answer']),l)[1]),1)
        self.assertEqual(budget.remaining,3)

    def test_source_recovery_only_selects_real_observed_spans(self):
        l = self.ledger
        observe(l,'task-001',l.paper('P1'))
        class Model:
            def invoke(self,messages,tools,**kwargs):
                supplied = json.loads(messages[1]['content'])['sources']
                assert 'R001' in supplied
                return _answer({'selections':[{'source_id':'R001','span_id':'S01'}, {'source_id':'R999','span_id':'S01'}]})
        outcome = recover_source_evidence(Model(),'test',l,RunBudget(max_total_model_calls=4),self.builder,require_review=True)
        self.assertEqual(outcome['status'],'recovered')
        self.assertEqual(len(l.evidence),1)
        self.assertTrue(l.check_record(next(iter(l.evidence.values()))))

    def test_reserve_stops_research_and_leaves_finalizer_budget(self):
        m = DeepSubAgents(deep_roles(),None,self.ledger,'parent',{'max_total_model_calls':6})
        m.reliable,m.reserve=True,4
        observer=m.observer('main',None)
        for i in range(2):
            observer('model_request',step=i+1,estimated_tokens=1)
        with self.assertRaises(GlobalBudgetExceeded):
            observer('model_request',step=3,estimated_tokens=1)
        self.assertEqual(m.budget.remaining,4)
        note, allowed=turn_policy(m,'main')(None,3,24)
        self.assertEqual(allowed,set())
        self.assertIn('finalization_reserved_calls',note)

    def test_end_to_end_empty_draft_recovers_and_reviews_evidence(self):
        self._assert_recovery(_answer({'title': 'empty', 'claims': [], 'limitations': []}), 'empty_or_unusable_claims')

    def test_reader_can_read_new_passages_at_turn_ten_and_preserves_finalization(self):
        manager = DeepSubAgents(deep_roles(), None, self.ledger, 'parent', RELIABLE_SUBAGENT_OPTIONS)
        manager.reserve = 4
        manager.tasks['task-001'] = {'task': {'agent_type': 'reader', 'paper_ids': ['P1']}}
        policy = turn_policy(manager, 'task-001', scoped=True)
        max_steps = manager.budget.limits['max_child_steps']

        self.assertEqual(max_steps, 18)
        _, offered = policy(None, 10, max_steps)
        self.assertIsNone(offered)
        for step in (16, 17):
            note, offered = policy(None, step, max_steps)
            self.assertIn('Closing stage', note)
            self.assertNotIn('Use search_paper_chunks', note)
            self.assertNotIn('read_paper_chunk', offered)
            self.assertTrue({'register_evidence_span', 'read_evidence'} <= offered)
        _, offered = policy(None, 18, max_steps)
        self.assertEqual(offered, set())

        while manager.budget.remaining > manager.reserve + 2:
            manager.budget.request('main', 1, 10)
        note, offered = policy(None, 10, max_steps)
        self.assertIn('Closing stage', note)
        self.assertIn('read_evidence', offered)
        self.assertNotIn('read_paper_chunk', offered)

    def test_empty_and_truncated_model_outputs_recover_and_resume(self):
        responses = {
            'no_text': completion({'role': 'assistant', 'content': None}, 'stop'),
            'no_choices': {'choices': [], 'usage': None},
            'truncated': completion({'role': 'assistant', 'content': '{"title":'}, 'length'),
        }
        for name, response in responses.items():
            with self.subTest(name=name):
                self._assert_recovery(response, 'model_output_incomplete', name=name)

    def test_empty_model_output_without_evidence_saves_insufficient_report(self):
        class NoEvidenceModel:
            def invoke(self, messages, tools):
                return completion({'role': 'assistant', 'content': ''}, 'stop')

        settings = demo_settings(self.root / 'no-evidence') | {'reliability': True, 'enable_claim_review': True}
        run = run_deep(NoEvidenceModel(), self.providers, DemoDownloader(), settings=settings)
        data = json.loads((run / 'evidence.json').read_text())
        usage = json.loads((run / 'usage.json').read_text())
        self.assertEqual(data['status'], 'insufficient_evidence')
        self.assertEqual(data['cited_evidence_ids'], [])
        self.assertEqual(usage['total']['model_calls'], 1)
        self.assertIn('输出为空或被截断', (run / 'report.md').read_text(encoding='utf-8'))

    def _assert_recovery(self, final_response, trigger, *, name='empty-draft'):
        class RecoveryModel(DeepDemoModel):
            def invoke(self,messages,tools,**kwargs):
                system=messages[0]['content']
                if system.startswith('Select only exact source spans'):
                    sources=json.loads(messages[1]['content'])['sources']
                    key=next(iter(sources))
                    return _answer({'selections':[{'source_id':key,'span_id':'S01'}]})
                if system.startswith('Finish a research report'):
                    evidence=json.loads(messages[1]['content'])['available_evidence']
                    return _answer({'title':'Recovered','claims':[{'statement':'A toy retrieval memory benchmark is described.',
                        'claim_type':'fact','evidence_ids':[next(iter(evidence))]}],'limitations':['Abstract only']})
                if system.startswith('You review whether'):
                    return super().invoke(messages,tools)
                stage=messages[-1].get('tool_call_id')
                if stage is None: return _request('search','search_papers',query='toy retrieval',limit=1)
                if stage=='search': return _request('abstract','read_paper',paper_id='P1')
                return final_response
        settings=demo_settings(self.root/name) | {'reliability':True,'enable_claim_review':True,
                    'subagent_options':{'max_total_model_calls':10},'max_steps':8}
        store = CheckpointStore(self.root / (name + '.sqlite'))
        run=run_deep(RecoveryModel(),self.providers,DemoDownloader(),settings=settings,store=store)
        data=json.loads((run/'evidence.json').read_text())
        usage=json.loads((run/'usage.json').read_text())
        self.assertEqual(data['status'],'completed')
        self.assertEqual(len(data['cited_evidence_ids']),1)
        self.assertEqual(usage['evidence_recovery']['status'],'recovered')
        self.assertEqual(usage['answer_repair']['trigger'], trigger)
        self.assertLessEqual(usage['total']['model_calls'],10)
        if trigger == 'model_output_incomplete':
            self.assertIn('输出为空或被截断', (run / 'report.md').read_text(encoding='utf-8'))

        class UnexpectedCallModel:
            def invoke(self, *args, **kwargs):
                raise AssertionError('The recovered report and review should be reused')

        resumed = run_deep(UnexpectedCallModel(), self.providers, DemoDownloader(), settings=settings,
                           store=store, saved=store.load())
        self.assertEqual(resumed, run)

if __name__ == '__main__': unittest.main()
