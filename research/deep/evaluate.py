"""Offline contrast between abstract access and text-layer PDF evidence."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .demo import DeepDemoModel, DemoDownloader, DemoProvider, RESULT, TASK, _answer, _request
from .session import run_deep


class AbstractModel:
    def invoke(self, messages, tools):
        stage = messages[-1].get('tool_call_id')
        if stage is None:
            return _request('search', 'search_papers', query='synthetic retrieval benchmark', limit=3)
        if stage == 'search':
            return _request('abstract', 'read_paper', paper_id='P1')
        return _answer({'title': '摘要级对照', 'claims': [], 'limitations': ['摘要缺少所问的实验结果。']})


def demo_settings(root):
    root = Path(root)
    return dict(demo=True, task=TASK, output_root=root / 'reports', max_steps=24, min_cited_papers=1,
                enable_subagents=False, enable_claim_review=False, document_db=root / 'documents.sqlite',
                document_root=root / 'documents')


def evaluate(root):
    outputs = []
    for name, model in [('abstract_only', AbstractModel()), ('pdf_evidence', DeepDemoModel()),
                        ('pdf_and_review', DeepDemoModel(exaggerated=True))]:
        settings = demo_settings(Path(root) / name)
        settings['enable_claim_review'] = name == 'pdf_and_review'
        run = run_deep(model, {'arxiv': DemoProvider('arxiv')}, DemoDownloader(), settings=settings)
        evidence = json.loads((run / 'evidence.json').read_text('utf-8'))
        usage = json.loads((run / 'usage.json').read_text('utf-8'))
        claims = json.loads((run / 'claims.json').read_text('utf-8'))
        outputs.append({'mode': name, 'status': evidence['status'],
                        'pdfs': len(evidence['documents']), 'verified_citations': len(evidence['cited_evidence_ids']),
                        'claims_withheld_after_review': sum(not claim['published'] for claim in claims),
                        'model_calls': usage['total']['model_calls'],
                        'resources_used': usage['research']['used']})
    return {'dataset': 'fixed synthetic fixture', 'results': outputs}


def evaluate_matrix(root):
    """Change one workflow feature at a time on the same fixed PDF and task."""
    from retrieval import Retriever
    from retrieval.evaluate import ranking_metrics

    root = Path(root)
    providers = {'arxiv': DemoProvider('arxiv')}
    memory = {'db': root / 'memory.sqlite', 'namespace': 'matrix'}
    common = demo_settings(root / 'comparison')
    profiles = (
        ('single_agent', common | {'enable_claim_review': True}),
        ('multi_agent', common | {'enable_claim_review': True, 'enable_subagents': True}),
        ('no_review', common | {'enable_subagents': True}),
        ('memory_seed', common | {'enable_subagents': True, 'enable_claim_review': True, 'memory_options': memory}),
        ('no_memory_follow_up', common | {'enable_subagents': True, 'enable_claim_review': True, 'task': TASK + ' retrieval memory'}),
        ('with_memory_follow_up', common | {'enable_subagents': True, 'enable_claim_review': True,
                                            'memory_options': memory | {'read_only': True}, 'task': TASK + ' retrieval memory'}),
    )
    results = []
    for name, settings in profiles:
        start = perf_counter()
        model = DeepDemoModel(exaggerated=True, delegate_review=settings['enable_claim_review'])
        run = run_deep(model, providers, DemoDownloader(), settings=settings,
                       child_model_for=lambda role, task: DeepDemoModel(role))
        elapsed = round((perf_counter() - start) * 1000, 2)

        def load(file):
            return json.loads((run / file).read_text(encoding='utf-8'))

        evidence, claims, usage = load('evidence.json'), load('claims.json'), load('usage.json')
        audit = load('memory_usage.json') if (run / 'memory_usage.json').is_file() else {}
        results.append({
            'configuration': name,
            'status': evidence['status'],
            'expected_evidence': any(evidence['records'][eid]['quote'] == RESULT for eid in evidence['cited_evidence_ids']),
            'known_overstatement_published': any(claim['published'] and '所有任务' in claim['statement'] for claim in claims),
            'selected_papers': len(evidence['cited_ids']),
            'memory_recalled': len(audit.get('recalled_ids', [])),
            'retrieval_source': evidence['queries'][0]['source'],
            'first_query': evidence['queries'][0]['query'],
            'model_calls': usage['total']['model_calls'],
            'token_usage': usage['total'],
            'elapsed_ms': elapsed,
            'search_requests': evidence['used'].get('search_requests', 0),
            'pdf_downloads': evidence['used'].get('pdf_downloads', 0),
        })
    return {'dataset': 'Synthetic offline replay with predetermined expected evidence and overstatement.',
            'ranking_bm25': ranking_metrics(Retriever(), 3), 'workflow': results}


def compare_live(root, query, limit, relevant):
    """Compare the official MCP with the legacy dual-source entry on a user-supplied query."""
    from dotenv import load_dotenv

    from .documents import DocumentStore
    from .ledger import DeepLedger, ResourceBudget
    from .providers import live_providers
    from tools.registry import ToolExecutionError

    load_dotenv()
    root = Path(root)
    comparisons, ranked_ids = [], {}
    for name, sources in (('openalex_mcp', ['openalex-mcp']), ('legacy_dual', ['arxiv', 'openalex'])):
        started = perf_counter()
        with live_providers(sources, 'mcp') as providers:
            ledger = DeepLedger(providers, DocumentStore(root / 'index.sqlite', root, 'research'), None,
                                ResourceBudget({'search_requests': 6}))
            try:
                raw = ledger.search(query, limit, None, 'benchmark')
                error = None
            except ToolExecutionError as exc:
                raw, error = [], exc.code
            matches = []
            for item in raw:
                matches.append(set(filter(None, (item.get('version_id'), item.get('work_id'),
                                                  'doi:' + item['doi'] if item.get('doi') else None,
                                                  'openalex:' + item['openalex_id'] if item.get('openalex_id') else None))))
            ranked_ids[name] = set().union(*matches)
            labels_found = set(relevant) & ranked_ids[name]
            report = {'configuration': name, 'error': error, 'returned': len(raw),
                      'titles': [item['title'] for item in raw],
                      'wall_ms': round((perf_counter() - started) * 1000, 2),
                      'search_requests': ledger.budget.used['search_requests'], 'queries': ledger.queries}
            if relevant:
                report['labeled_recall_at_k'] = len(labels_found) / len(set(relevant))
            comparisons.append(report)
    return {'query': query, 'limit': limit, 'shared_identifiers': sorted(set.intersection(*ranked_ids.values())),
            'profiles': comparisons}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument('--matrix', action='store_true', help='Run offline multi-agent, memory and review ablations')
    commands.add_argument('--live-search', metavar='QUERY', help='Run both external search configurations')
    parser.add_argument('--limit', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--relevant', action='append', default=[], metavar='STABLE_ID')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        if args.live_search:
            result = compare_live(directory, args.live_search, args.limit, args.relevant)
        elif args.matrix:
            result = evaluate_matrix(directory)
        else:
            result = evaluate(directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
