"""Offline paper catalog and deterministic Chat Completions replay."""
import json
from pathlib import Path

from models.mock_adapter import call, completion

from .documents import check_pdf
from .providers import PaperRecord

RESULT = 'On the toy benchmark, retrieval scored 75 percent and recency scored 60 percent.'
ABSTRACT = 'We describe a toy retrieval memory benchmark for testing a research workflow.'
FIXTURE = Path(__file__).with_name('fixtures') / 'study.pdf'
TASK = '核对 Synthetic retrieval benchmark 的实验结果，并提出后续实验。'


class DemoProvider:
    def __init__(self, source):
        self.source = source

    def search(self, query, limit):
        stable_id = 'fixture:toy-retrieval'
        return [self.get_paper(stable_id)] if not query.startswith('fixture:') or query == stable_id else []

    def get_paper(self, stable_id):
        return PaperRecord(work_id=stable_id, version_id=stable_id, title='Synthetic retrieval benchmark',
                           authors=['Synthetic fixture'], abstract=ABSTRACT, published='2025-01-01',
                           sources=[self.source], pdf_url='https://arxiv.org/pdf/fixture-toy-retrieval',
                           license='Synthetic project fixture')


class DemoDownloader:
    pdf_reads = 0

    def download(self, paper, budget):
        budget.use('pdf_downloads')
        self.pdf_reads += 1
        data = FIXTURE.read_bytes()
        check_pdf(data)
        budget.use('download_bytes', len(data))
        return data, paper.pdf_url


def _request(label, name, **kwargs):
    return completion({'role': 'assistant', 'content': None, 'tool_calls': [call(label, name, kwargs)]}, 'tool_calls')


def _answer(data):
    return completion({'role': 'assistant', 'content': json.dumps(data, ensure_ascii=False)}, 'stop')


def _result(message):
    result = json.loads(message['content'])
    if not result['ok']:
        raise RuntimeError('Demo tool failed: ' + str(result.get('error')))
    return result['result']


def _verdict(statement):
    return 'unsupported' if '所有任务' in statement else 'supported'


class DeepDemoModel:
    model = 'deterministic-deep-fixture'

    def __init__(self, role='main', exaggerated=False, *, delegate_review=True):
        self.role, self.exaggerated = role, exaggerated
        self.delegate_review = delegate_review

    def invoke(self, messages, tools):
        first = messages[0]['content']
        if not tools and 'You review whether' in first:
            inputs = json.loads(messages[1]['content'])
            return _answer({'reviews': [
                {'claim_id': cid, 'verdict': _verdict(item['claim']['statement']),
                 'reason': '仅适用于合成 benchmark。', 'evidence_ids': item['claim']['evidence_ids']}
                for cid, item in inputs.items()]})
        last = messages[-1]
        stage = last.get('tool_call_id')
        ref = 'P1'
        names = {item['function']['name'] for item in tools}
        if self.role == 'searcher':
            if stage == 'searcher-abstract':
                paper_id = _result(last)['paper_id']
                return _answer({'summary': '找到一篇相关的合成基准论文。', 'paper_ids': [paper_id],
                                'candidates': [{'paper_id': paper_id, 'relevance': 'high',
                                                'reason': '摘要涉及记忆检索基准。'}]})
            if stage == 'searcher-hits':
                return _request('searcher-abstract', 'read_paper', paper_id=_result(last)[0]['paper_id'])
            objective = json.loads(messages[1]['content'])['objective']
            query = 'fixture:toy-retrieval' if 'fixture:toy-retrieval' in objective else 'synthetic retrieval benchmark'
            return _request('searcher-hits', 'search_papers', query=query, limit=3)
        if self.role == 'reviewer':
            targets = json.loads(messages[1]['content'])['claims']
            evidence = list(dict.fromkeys(eid for item in targets.values() for eid in item['evidence_ids']))
            if stage is None:
                return completion({'role': 'assistant', 'content': None, 'tool_calls': [
                    call('review-' + eid, 'read_evidence', {'evidence_id': eid}) for eid in evidence]}, 'tool_calls')
            reviews = []
            for cid, item in targets.items():
                verdict = _verdict(item['statement'])
                reviews.append({'claim_id': cid, 'verdict': verdict, 'reason': '该结果来自合成 benchmark。',
                                'evidence_ids': item['evidence_ids'],
                                'next_action': 'none' if verdict == 'supported' else 'rewrite',
                                'suggestion': '将结论限定到合成 benchmark。' if verdict != 'supported' else None})
            return _answer({'summary': '已对照原文证据检查数据和适用范围。', 'paper_ids': [ref], 'reviews': reviews})
        if stage == 'memory':
            item = _result(last)
            if 'search_papers' not in names:
                return _request('search-delegate', 'delegate_task', agent_type='searcher', paper_ids=[],
                                task=f"按稳定版本编号 {item['stable_paper_id']} 查询这篇论文。")
            return _request('catalog', 'search_papers', query=item['stable_paper_id'], limit=3)
        if stage in ('evidence-read', 'claim-delegate'):
            if stage == 'claim-delegate':
                _result(last)
                evidence = next(_result(message)['evidence_id'] for message in messages
                                if message.get('tool_call_id') == 'evidence-read')
            else:
                evidence = _result(last)['evidence_id']
            if self.role == 'reader':
                return _answer({'summary': '已定位到合成 PDF 的结果。', 'paper_ids': [ref],
                                'findings': [{'claim': RESULT, 'evidence_ids': [evidence]}]})
            claims = [{'statement': '在合成 benchmark 中，检索得分为 75%，按近因选择得分为 60%。',
                       'claim_type': 'fact', 'evidence_ids': [evidence]},
                      {'statement': '在相同上下文预算下，再比较不同检索器。',
                       'claim_type': 'proposal', 'evidence_ids': []}]
            if self.exaggerated:
                claims.append({'statement': '检索方法在所有任务上都提高了 50%。',
                               'claim_type': 'fact', 'evidence_ids': [evidence]})
                if self.delegate_review and stage == 'evidence-read' and 'delegate_task' in names:
                    return _request('claim-delegate', 'delegate_task', agent_type='reviewer',
                                    task='核对结果数值、实验条件和外推范围。', paper_ids=[ref],
                                    claims=[item for item in claims if item['claim_type'] != 'proposal'])
            return _answer({'title': '离线全文科研报告', 'claims': claims,
                            'limitations': ['PDF 是专为验收制作的合成样本。']})
        if stage == 'delegate':
            result = _result(last)
            if result['status'] != 'completed':
                raise RuntimeError(str(result))
            return _request('evidence-read', 'read_evidence', evidence_id=result['findings'][0]['evidence_ids'][0])
        if stage == 'registered':
            return _request('evidence-read', 'read_evidence', evidence_id=_result(last)['evidence_id'])
        if stage == 'result-chunk':
            return _request('registered', 'register_evidence', paper_id=ref, chunk_id=_result(last)['chunk_id'], quote=RESULT)
        if stage == 'chunk-search':
            return _request('result-chunk', 'read_paper_chunk', paper_id=ref, chunk_id=_result(last)[0]['chunk_id'])
        if stage == 'outline':
            return _request('chunk-search', 'search_paper_chunks', paper_id=ref, query='retrieval scored', section='results')
        if stage == 'pdf':
            return _request('outline', 'get_paper_outline', paper_id=ref)
        if stage in ('catalog', 'search-delegate') and 'delegate_task' in names:
            candidates = _result(last)['paper_ids'] if stage == 'search-delegate' else [ref]
            return _request('delegate', 'delegate_task', agent_type='reader', task='核对实验结果，登记原文。',
                            paper_ids=candidates)
        if stage == 'catalog' or self.role == 'reader':
            return _request('pdf', 'fetch_paper_pdf', paper_id=ref)
        for message in messages:
            content = message.get('content') or ''
            if content.startswith('[Historical memory hints]'):
                items = json.loads(content.split('\n', 1)[1])
                hint = next((item for item in items if item.get('stable_paper_id') == 'fixture:toy-retrieval'
                             and item.get('evidence_type') == 'fulltext'), None)
                if hint:
                    return _request('memory', 'read_memory', memory_id=hint['memory_id'])
        if 'delegate_task' in names and (self.exaggerated or 'search_papers' not in names):
            return _request('search-delegate', 'delegate_task', agent_type='searcher',
                            task='在学术源中查找合成记忆检索基准，并按相关性推荐。', paper_ids=[])
        return _request('catalog', 'search_papers', query='synthetic retrieval benchmark', limit=3)
