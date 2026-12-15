"""Compare BM25 with a selected profile on two labeled, synthetic collections."""
import argparse
import json
from math import ceil, log2
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from .config import add_arguments, build_retriever, options_for
from .models import RetrievalDocument


CHUNKS = {
    'C001': 'We train on data from nineteen participants and test on the remaining participant, repeating the process.',
    'C002': 'Baseline evaluations randomly split trial windows into training and testing sets within each participant.',
    'C003': '消融实验固定输入窗口，分别移除音频特征和眼动特征，以衡量各输入模态的贡献。',
    'C004': '验证集用于选择学习率和每批样本数，测试集仅用于最终评价。',
    'C005': 'The macro F1 score dropped as electrode channels were removed. It was 0.64 with eight channels.',
    'C006': 'Each subject wore the same model of headset. Sessions were conducted during the afternoon.',
    'C007': '撤下过半电极后，模型对高认知负荷样本的召回率出现明显下降。',
}
MEMORIES = {
    'M001': '在 arXiv 上按论文版本检索。新版 PDF 发布后要重新打开和登记证据。',
    'M002': 'OpenAlex 查重时先用 DOI，再检查同一作品是否有不同的论文版本。',
    'M003': 'For similar benchmark papers, compare participant splits before aggregating accuracies across studies.',
    'M004': 'When a PDF has no usable text layer, fall back to the abstract and mark statements as abstract-level.',
    'M005': '实验汇报先检查准确率和宏平均 F1 的定义，按指标分别列出结果。',
    'M006': '为提高参考文献覆盖率，上一次任务使用关键词扩展后检索到两篇新论文。',
    'M007': '上一次 PDF 是整页扫描图片，解析返回空文本。报告只使用论文摘要。',
}
BENCHMARK = {
    'paper_chunks': (
        {'paper_id': 'P1'}, CHUNKS,
        [
            ('held out participant training split', {'C001': 2, 'C002': 1}),
            ('完全留出一名被试验证泛化', {'C001': 2}),
            ('消融移除音频', {'C003': 2}),
            ('fewer sensors effect recognition quality', {'C005': 2, 'C007': 1}),
        ],
    ),
    'memories': (
        {'namespace': 'evaluation', 'dataset': 'fixture', 'status': 'active'}, MEMORIES,
        [
            ('arXiv 论文版本重新登记证据', {'M001': 2, 'M002': 1}),
            ('how to cite an image-only article', {'M004': 2, 'M007': 1}),
            ('能否合并跨论文准确率', {'M003': 2, 'M005': 1}),
            ('宏平均 F1 指标', {'M005': 2}),
        ],
    ),
}


def _dcg(grades):
    return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def _metrics(ids, relevance, top_k):
    grades = [relevance.get(identity, 0) for identity in ids]
    first = next((rank for rank, grade in enumerate(grades, 1) if grade > 0), None)
    return {
        'recall_at_k': sum(grade > 0 for grade in grades) / len(relevance),
        'mrr_at_k': 1 / first if first else 0.0,
        'ndcg_at_k': _dcg(grades) / _dcg(sorted(relevance.values(), reverse=True)[:top_k]),
    }


def ranking_metrics(engine, top_k):
    summary = {}
    for collection, (scope, texts, queries) in BENCHMARK.items():
        documents = [RetrievalDocument(identity, text, collection, scope) for identity, text in texts.items()]
        if collection == 'paper_chunks':
            outside_scope = scope | {'paper_id': 'P2'}
        else:
            outside_scope = scope | {'status': 'invalidated'}
        for index, (query, _) in enumerate(queries, 1):
            documents.append(RetrievalDocument(f'decoy-{index}', query, collection, outside_scope))
        results = []
        for query, relevance in queries:
            start = perf_counter()
            hits = engine.search(query, collection, documents=documents, required_filters=scope, top_k=top_k)
            latency = (perf_counter() - start) * 1000
            identities = [hit.document.id for hit in hits]
            results.append({'query': query, 'returned': identities, 'relevance': relevance,
                            'latency_ms': round(latency, 3), **_metrics(identities, relevance, top_k)})
        times = sorted(item['latency_ms'] for item in results)
        metrics = {name: round(mean(item[name] for item in results), 4)
                   for name in ('recall_at_k', 'mrr_at_k', 'ndcg_at_k')}
        summary[collection] = {
            'top_k': top_k,
            **metrics,
            'mean_latency_ms': round(mean(times), 3),
            'p95_latency_ms': times[ceil(0.95 * len(times)) - 1],
            'queries': results,
        }
    return summary


def workflow_metrics(engine):
    from research.deep.demo import RESULT, TASK, DeepDemoModel, DemoDownloader, DemoProvider
    from research.deep.evaluate import demo_settings
    from research.deep.session import run_deep

    results = []
    with TemporaryDirectory() as location:
        root = Path(location)
        settings = demo_settings(root) | {'enable_subagents': True, 'enable_claim_review': True}
        memory = {'db': root / 'memory.sqlite', 'namespace': 'evaluation'}
        providers = {name: DemoProvider(name) for name in ('arxiv', 'openalex')}
        for stage, read_only in (('initial', False), ('follow_up', True)):
            config = settings | {
                'task': TASK if stage == 'initial' else TASK + ' 复核 retrieval memory。',
                'memory_options': memory | {'read_only': read_only},
            }
            start = perf_counter()
            report = run_deep(DeepDemoModel(exaggerated=True), providers, DemoDownloader(), settings=config,
                              child_model_for=lambda role, task: DeepDemoModel(role), retriever=engine)
            elapsed = round((perf_counter() - start) * 1000, 3)
            evidence = json.loads((report / 'evidence.json').read_text('utf-8'))
            usage = json.loads((report / 'usage.json').read_text('utf-8'))
            audit = json.loads((report / 'memory_usage.json').read_text('utf-8'))
            expected = any(evidence['records'][ref]['quote'] == RESULT and evidence['records'][ref]['page_number'] == 2
                           for ref in evidence['cited_evidence_ids'])
            results.append({
                'task': stage,
                'status': evidence['status'],
                'expected_fulltext_citation': expected,
                'cited_evidence_count': len(evidence['cited_evidence_ids']),
                'memory_recalled': len(audit['recalled_ids']),
                'memory_read': len(audit['accessed_ids']),
                'reused_pdf': bool(evidence['documents']) and evidence['used'].get('pdf_downloads', 0) == 0,
                'pdf_downloads': evidence['used'].get('pdf_downloads', 0),
                'search_requests': evidence['used'].get('search_requests', 0),
                'model_calls': usage['total']['model_calls'],
                'latency_ms': elapsed,
            })
    return results


def run_evaluation(options, *, top_k, workflow=False):
    profiles = [{}]
    if options.get('mode', 'bm25') != 'bm25' or options.get('rerank'):
        profiles.append(options)
    results = []
    for profile in profiles:
        start = perf_counter()
        engine = build_retriever(**profile)
        load_ms = round((perf_counter() - start) * 1000, 3)
        report = {'mode': engine.mode, 'rerank': engine.reranker is not None, 'model_load_ms': load_ms,
                  'collections': ranking_metrics(engine, top_k)}
        if workflow:
            report['workflow'] = workflow_metrics(engine)
        results.append(report)
    return {'dataset': 'Synthetic bilingual relevance judgments. Workflow uses a fixed offline model and PDF.',
            'profiles': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--workflow', action='store_true', help='Also run the two-session offline research task')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    try:
        result = run_evaluation(options_for(args), top_k=args.top_k, workflow=args.workflow)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Retrieval evaluation failed: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
