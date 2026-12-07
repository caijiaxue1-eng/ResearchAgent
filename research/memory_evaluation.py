"""Compare memory configurations with one fixed synthetic task pair."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from context.builder import ContextBuilder
from .memory_workflow_demo import MemoryDemoClient, MemoryDemoModel
from .service import run_research


class MeasuredModel:
    def __init__(self, use_memory_tools):
        self.model = MemoryDemoModel('b', use_memory_tools=use_memory_tools)
        self.estimate = ContextBuilder()
        self.calls = self.tokens = 0

    def invoke(self, messages, tools):
        self.calls += 1
        self.tokens += self.estimate.build(messages=messages, tools=tools).estimate.input_tokens
        return self.model.invoke(messages, tools)


def evaluate(root):
    root = Path(root)
    results = []
    for name in ('off', 'auto_recall', 'auto_and_tools'):
        work = root / name
        options = {'db': work / 'memory.sqlite', 'namespace': 'evaluation'}
        run_research(MemoryDemoModel('a'), MemoryDemoClient('a'), '首次调研 Synthetic Agent Memory',
                     work, memory_options=options)
        model = MeasuredModel(use_memory_tools=name == 'auto_and_tools')
        client = MemoryDemoClient('b')
        start = perf_counter()
        result = run_research(model, client, '复核 Synthetic Agent Memory 的检索方法', work,
                              memory_options=None if name == 'off' else options | {'read_only': True})
        seconds = perf_counter() - start
        evidence = json.loads((result / 'evidence.json').read_text(encoding='utf-8'))
        audit = result / 'memory_usage.json'
        recalled = json.loads(audit.read_text(encoding='utf-8'))['recalled_ids'] if audit.exists() else []
        results.append({'configuration': name, 'model_calls': model.calls, 'estimated_input_tokens': model.tokens,
                        'external_searches': len(evidence['queries']), 'first_query': evidence['queries'][0]['query'],
                        'recalled_count': len(recalled), 'citation_ids': evidence['cited_ids'],
                        'latency_ms': round(seconds * 1000, 1)})
    return {'dataset': 'synthetic task pair; measures workflow behavior only', 'results': results}


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        print(json.dumps(evaluate(directory), indent=2, ensure_ascii=False))
