"""Evaluate the Agent's chunk retrieval on versioned real PDFs and manually labeled questions."""
import argparse
import json
import os
import platform
import re
import sys
import unicodedata
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from dotenv import load_dotenv

from research.deep.documents import (
    DocumentStore, digest, make_chunks, open_pdf_downloader, parse_pdf, parser_version, retrieve,
)
from research.deep.ledger import ResourceBudget
from research.deep.providers import PaperRecord, archive_id_from_url, arxiv_base
from tools.registry import ToolExecutionError

from .config import add_arguments, build_retriever, options_for
from .reranker import BGEReranker

DATASET = Path(__file__).with_name('fixtures') / 'eeg_fatigue_real.json'
PROFILES = ('bm25', 'hybrid', 'hybrid-rerank')


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def load_corpus(dataset, document_root, pdf_dir, *, page_texts=None):
    store = DocumentStore(document_root / 'documents.sqlite', document_root, 'research')
    parser = parser_version()
    indexes, manifest = {}, {}
    budget = ResourceBudget({'pdf_downloads': len(dataset['papers'])})
    with ExitStack() as stack:
        downloader = stack.enter_context(
            open_pdf_downloader(os.getenv('RESEARCH_PDF_PROXY', '').strip())) if pdf_dir is None else None
        for source in dataset['papers']:
            ident = source['arxiv_id']
            if not re.fullmatch(r'\d{4}\.\d{4,5}v[1-9]\d*', ident) or ident in indexes:
                raise ValueError(f'Expected a distinct, versioned arXiv ID: {ident}')
            url = 'https://arxiv.org/pdf/' + ident
            paper = PaperRecord(work_id='arxiv:' + arxiv_base(ident), version_id='arxiv:' + ident,
                                title=source['title'], authors=[], arxiv_id=ident, pdf_url=url, sources=['arxiv'])
            cached = store.cached(paper, parser) if pdf_dir is None else None
            if cached is None:
                if pdf_dir is None:
                    raw, actual_url = downloader.download(paper, budget)
                else:
                    raw, actual_url = (pdf_dir / (ident + '.pdf')).read_bytes(), url
                if archive_id_from_url(actual_url) != ident or digest(raw) != source['sha256']:
                    raise ValueError(f'PDF version or SHA-256 mismatch for {ident}')
                info, pages = store.save(paper, raw, parse_pdf(raw, 100), parser, actual_url)
            else:
                info, pages = cached
                if info['pdf_hash'] != source['sha256']:
                    raise ValueError(f'Cached PDF SHA-256 mismatch for {ident}')
            indexes[ident] = make_chunks(pages)
            if page_texts is not None:
                page_texts[ident] = pages
            manifest[ident] = {
                'sha256': info['pdf_hash'], 'pages': len(pages), 'chunks': len(indexes[ident]),
                'source_url': info['source_url'], 'parser': parser,
            }
    return indexes, manifest


def bind_gold(queries, indexes):
    bound = {}
    for query in queries:
        ident = query['id']
        if ident in bound or not query['text'].strip() or not query['targets']:
            raise ValueError(f'Expected distinct nonempty questions with evidence targets: {ident}')
        groups = []
        for target in query['targets']:
            anchors = [normalize(text) for text in target['anchors']]
            if not anchors or not all(anchors):
                raise ValueError(f'Expected nonempty evidence anchors for {ident}')
            accepted = [
                chunk['chunk_id'] for chunk in indexes[query['paper']] if chunk['page_number'] == target['page']
                and all(term in normalize(chunk['text']) for term in anchors)
            ]
            if not accepted:
                raise ValueError(f'Annotated evidence is missing for {ident}, page {target["page"]}: {target["anchors"]}. '
                                 'Check the PDF and parser version.')
            groups.append(accepted)
        bound[ident] = groups
    return bound


def score(hits, groups):
    hit_ids = [hit['chunk_id'] for hit in hits]
    retrieved = set(hit_ids)
    first = next((rank for rank, chunk_id in enumerate(hit_ids, 1)
                  if any(chunk_id in group for group in groups)), None)
    return {
        'recall_at_k': sum(bool(retrieved.intersection(group)) for group in groups) / len(groups),
        'mrr_at_k': 1 / first if first else 0.0,
    }


def run_profile(engine, indexes, queries, gold, top_k):
    rows = []
    for question in queries:
        paper = question['paper']
        start = perf_counter()
        hits = retrieve(indexes[paper], question['text'], None, top_k, retriever=engine, paper_id=paper)
        elapsed = (perf_counter() - start) * 1000
        groups = gold[question['id']]
        rows.append(question | {
            'gold_chunk_groups': groups,
            'returned': [{key: hit[key] for key in ('chunk_id', 'page_number', 'score')} for hit in hits],
            'query_ms': round(elapsed, 3), **score(hits, groups),
        })
    summaries = {}
    for subgroup in ['all', *sorted({q['language'] for q in queries})]:
        items = rows if subgroup == 'all' else [row for row in rows if row['language'] == subgroup]
        summaries[subgroup] = {
            'queries': len(items),
            'recall_at_k': round(mean(row['recall_at_k'] for row in items), 6),
            'mrr_at_k': round(mean(row['mrr_at_k'] for row in items), 6),
            'median_query_ms': round(median(row['query_ms'] for row in items), 3),
        }
    return summaries, rows


def evaluate(args):
    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    indexes, corpus = load_corpus(dataset, args.document_root, args.pdf_dir)
    queries = dataset['queries']
    if not queries:
        raise ValueError('Provide at least one question')
    gold = bind_gold(queries, indexes)
    print(f'Bound {len(queries)} questions to {sum(map(len, gold.values()))} evidence targets in '
          f'{len(corpus)} verified PDFs.', file=sys.stderr, flush=True)
    model_options = options_for(args)
    model_options.pop('mode', None)
    model_options.pop('rerank', None)
    first_query = {}
    for query in queries:
        first_query.setdefault(query['paper'], query)
    dependencies = {'pypdf': version('pypdf')}
    if any(profile != 'bm25' for profile in args.profiles):
        import torch
        if args.cpu_threads:
            torch.set_num_threads(args.cpu_threads)
        dependencies.update(torch=version('torch'), transformers=version('transformers'))
    engines, results = {}, []
    for profile in dict.fromkeys(args.profiles):
        print(f'Running {profile}...', file=sys.stderr, flush=True)
        mode = 'bm25' if profile == 'bm25' else 'hybrid'
        start = perf_counter()
        if mode not in engines:
            options = {} if mode == 'bm25' else model_options
            engines[mode] = build_retriever(mode=mode, **options)
            initialize = True
        else:
            initialize = False
        engine = engines[mode]
        engine.reranker = None
        if initialize:
            for paper, query in first_query.items():
                retrieve(indexes[paper], query['text'], None, args.top_k, retriever=engine, paper_id=paper)
        if profile == 'hybrid-rerank':
            engine.reranker = BGEReranker(
                model_options.get('reranker_model', 'BAAI/bge-reranker-v2-m3'),
                device=model_options.get('device', 'cpu'), allow_download=model_options.get('allow_download', False),
            )
            first = queries[0]
            retrieve(indexes[first['paper']], first['text'], None, args.top_k,
                     retriever=engine, paper_id=first['paper'])
        setup_s = round(perf_counter() - start, 3)
        metrics, rows = run_profile(engine, indexes, queries, gold, args.top_k)
        results.append({'profile': profile, 'setup_s': setup_s, 'metrics': metrics, 'questions': rows})
        print(f'{profile}: {metrics["all"]}', file=sys.stderr, flush=True)
    return {
        'dataset': dataset['name'], 'dataset_sha256': digest(args.dataset.read_bytes()), 'top_k': args.top_k,
        'scope': 'Search within the known paper. Each target is satisfied by any matching chunk on its labeled PDF page.',
        'latency_scope': 'Warm document indexes. Excludes model loading, PDF parsing, and index warm-up.',
        'papers': corpus, 'model_options': model_options, 'python': platform.python_version(),
        'dependencies': dependencies, 'cpu_threads': args.cpu_threads, 'profiles': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--document-root', type=Path, default=Path('workspace/retrieval-eval/documents'))
    parser.add_argument('--pdf-dir', type=Path, help='Use local PDFs named by versioned arXiv ID')
    parser.add_argument('--output', type=Path, default=Path('workspace/retrieval-eval/results.json'))
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=PROFILES)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--cpu-threads', type=int, help='Set the PyTorch CPU thread count')
    args = parser.parse_args()
    if args.top_k < 1 or (args.cpu_threads is not None and args.cpu_threads < 1):
        parser.error('--top-k and --cpu-threads must be positive')
    if args.retrieval_mode or args.retrieval_rerank:
        parser.error('Use --profiles to select the ranking profiles to compare')
    load_dotenv()
    try:
        result = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except (ImportError, KeyError, OSError, RuntimeError, ToolExecutionError, ValueError) as exc:
        parser.exit(1, f'Real-PDF retrieval evaluation failed: {exc}\n')
    print(f'Results: {args.output.resolve()}')


if __name__ == '__main__':
    main()
