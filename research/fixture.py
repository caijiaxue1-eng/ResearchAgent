"""Deterministic offline data: expressly synthetic, no live search."""
from models.mock_adapter import call, completion


class FixtureClient:
    source = 'fixture'

    def __init__(self, paper_count=2):
        self.paper_count = paper_count

    def search(self, query, limit):
        papers = [
            (1, 'Synthetic Agent Memory A', 'An illustrative retrieval-based memory approach.'),
            (2, 'Synthetic Agent Memory B', 'An illustrative summary-based memory approach.'),
            (3, 'Synthetic Agent Memory C', 'An illustrative selective memory update approach.'),
        ]
        return [{'arxiv_id': f'fixture-{i}', 'title': title, 'abstract': abstract,
                 'abstract_truncated': False, 'authors': ['Synthetic author'], 'published': '2025-01-01',
                 'url': f'https://example.invalid/fixture-{i}'}
                for i, title, abstract in papers[:min(limit, self.paper_count)]]


class ResearchMock:
    def __init__(self, paper_count=2):
        self.paper_count = paper_count

    def invoke(self, messages, tools):
        last_call = messages[-1].get('tool_call_id')
        if last_call is None:
            calls = [call('search1', 'search_papers', {'query': 'all:"agent memory"', 'limit': self.paper_count})]
        elif last_call == 'search1':
            calls = [call('read1','read_paper',{'paper_id':'P1'}),call('read2','read_paper',{'paper_id':'P2'})]
        elif last_call == 'read2' and self.paper_count == 3:
            calls = [call('read3', 'read_paper', {'paper_id': 'P3'})]
        else:
            comparison = '合成示例对比：检索式记忆 [P1] 与摘要式记忆 [P2]。'
            if self.paper_count == 3:
                comparison += '第三个示例采用选择性记忆更新 [P3]。'
            return completion({'role':'assistant', 'content':f'# 离线模拟报告\n\n{comparison}\n\n此处不是实际科研发现。'}, 'stop')
        return completion({'role':'assistant','content':None,'tool_calls':calls}, 'tool_calls')
