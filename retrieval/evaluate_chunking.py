"""Compare chunk limits against PDF page offsets and measure the cost of extra reading."""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from research.deep.documents import make_chunks, retrieve

from .config import add_arguments, build_retriever, options_for
from .evaluate_real import DATASET, load_corpus, normalize


def _normalized_offsets(text):
    chars = []
    offsets = []
    for offset, char in enumerate(text):
        part = unicodedata.normalize('NFKC', char).casefold()
        for normalized in part:
            if not normalized.isspace():
                chars.append(normalized)
                offsets.append(offset)
    return ''.join(chars), offsets


def bind_page_gold(question, pages):
    targets = []
    for target in question['targets']:
        page = target['page']
        if not 1 <= page <= len(pages):
            raise ValueError(f"Question {question['id']} has an invalid evidence page")
        text, offsets = _normalized_offsets(pages[page - 1])
        anchors = []
        for literal in target['anchors']:
            needle = normalize(literal)
            if not needle:
                raise ValueError(f"Question {question['id']} has an empty evidence anchor")
            spans = [(offsets[match.start()], offsets[match.end() - 1] + 1)
                     for match in re.finditer(re.escape(needle), text)]
            if not spans:
                raise ValueError(f"Question {question['id']} has an unmatched source anchor on page {page}: {literal}")
            anchors.append(spans)
        targets.append((page, anchors))
    return targets


def coverage(chunks, targets):
    intervals = defaultdict(list)
    for chunk in sorted(chunks, key=lambda row: (row['page_number'], row['start_offset'])):
        bounds = intervals[chunk['page_number']]
        start, end = chunk['start_offset'], chunk['end_offset']
        if bounds and start <= bounds[-1][1]:
            bounds[-1] = bounds[-1][0], max(end, bounds[-1][1])
        else:
            bounds.append((start, end))
    flags = [
        all(any(left <= start and end <= right for start, end in alternatives for left, right in intervals[page])
            for alternatives in anchors)
        for page, anchors in targets
    ]
    return mean(flags), all(flags)


def neighborhood(chunks, hits, neighbor_seeds):
    ranks = {chunk['chunk_id']: index for index, chunk in enumerate(chunks)}
    selected = list(dict.fromkeys(ranks[hit['chunk_id']] for hit in hits))
    for index in tuple(selected[:neighbor_seeds]):
        selected.extend(position for position in (index - 1, index + 1) if 0 <= position < len(chunks))
    return [chunks[index] for index in dict.fromkeys(selected)]


def evaluate(dataset, pages, engine, sizes, overlap, top_k, neighbor_seeds):
    gold = {q['id']: bind_page_gold(q, pages[q['paper']]) for q in dataset['queries']}
    profiles = []
    for size in sizes:
        index = {ref: make_chunks(text, max_chars=size, overlap=overlap) for ref, text in pages.items()}
        rows = []
        for q in dataset['queries']:
            paper = q['paper']
            chunks = index[paper]
            hits = retrieve(chunks, q['text'], None, top_k, retriever=engine, paper_id=paper)
            targets = gold[q['id']]
            row = {'id': q['id'], 'language': q['language'], 'indexed_coverage': coverage(chunks, targets)[0]}
            for key, boost in [('top_k', 0), ('plus_neighbors', neighbor_seeds)]:
                selected = neighborhood(chunks, hits, boost)
                recall, complete = coverage(selected, targets)
                row[key] = {'recall': recall, 'complete': complete, 'chunks_read': len(selected),
                            'chars_read': sum(len(chunk['text']) for chunk in selected),
                            'chunk_ids': [chunk['chunk_id'] for chunk in selected]}
            rows.append(row)
        summary = {key: {
            'mean_recall': mean(row[key]['recall'] for row in rows),
            'complete_questions': sum(row[key]['complete'] for row in rows),
            'mean_chunks_read': mean(row[key]['chunks_read'] for row in rows),
            'mean_chars_read': mean(row[key]['chars_read'] for row in rows),
        } for key in ('top_k', 'plus_neighbors')}
        profiles.append({'max_chars': size, 'chunks': sum(map(len, index.values())), 'summary': summary, 'questions': rows})
    return {'top_k': top_k, 'overlap': overlap, 'neighbor_seeds': neighbor_seeds,
            'ranking_mode': engine.mode, 'rerank': engine.reranker is not None, 'profiles': profiles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--document-root', type=Path, default=Path('workspace/retrieval-eval/documents'))
    parser.add_argument('--pdf-dir', type=Path, help='Directory of versioned local PDFs')
    parser.add_argument('--output', type=Path, default=Path('workspace/retrieval-eval/chunking.json'))
    parser.add_argument('--sizes', nargs='+', type=int, default=[900, 1300, 1800])
    parser.add_argument('--overlap', type=int, default=240)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--neighbor-seeds', type=int, default=2)
    args = parser.parse_args()
    if (args.overlap < 0 or min(args.sizes) <= args.overlap or args.top_k < 1
            or not 0 <= args.neighbor_seeds <= args.top_k):
        parser.error('Require size > overlap >= 0 and 0 <= neighbor-seeds <= top-k')
    load_dotenv()
    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    pages = {}
    _, corpus = load_corpus(dataset, args.document_root, args.pdf_dir, page_texts=pages)
    engine = build_retriever(**options_for(args))
    result = evaluate(dataset, pages, engine, args.sizes, args.overlap, args.top_k, args.neighbor_seeds)
    result.update(papers=corpus, dataset=str(args.dataset))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Chunking evaluation: {args.output.resolve()}')


if __name__ == '__main__':
    main()
