"""Compare PDF text and table structure on four labeled cells on fixed EEG pages."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from retrieval.evaluate_real import DATASET, normalize
from tools.registry import ToolExecutionError

from .documents import digest, parse_pdf
from .tables import cell_source, read_tables

# These labels were checked against the source tables in the pinned PDFs.
TARGETS = (
    ('Q02', '2602.14071v3', 7, 'INTRA-SUBJECT EVALUATION RESULTS', 'DeltaGateNet (Ours)',
     ('SEED-VIG', 'Acc ↑'), '81.89 ± 0.66'),
    ('Q02', '2602.14071v3', 8, 'INTER-SUBJECT EVALUATION RESULTS', 'DeltaGateNet (Ours)',
     ('SEED-VIG', 'Acc ↑'), '55.55 ± 3.96'),
    ('Q11', '2408.16145v2', 6, 'Results of different methods on SEED-VIG', 'DrowzEE-G-Mamba',
     ('Accuracy',), '83.24 ± 0.24'),
    ('Q11', '2408.16145v2', 6, 'Results of different methods on SEED-VIG', 'EEGNet (41)',
     ('Accuracy',), '80.74 ± 0.75'),
)


def matching_cell(tables, caption, model, headings, value):
    matches = []
    for table in tables:
        if normalize(caption) not in normalize(table['caption']):
            continue
        for row in table['rows']:
            labels = [row['cells'][column - 1] for column in row['label_columns']]
            if normalize(model) not in {normalize(label) for label in labels}:
                continue
            for column, data in enumerate(row['cells'], 1):
                if column < 2 or normalize(data) != normalize(value):
                    continue
                try:
                    source = cell_source(table, row['row'], column)
                except ToolExecutionError:
                    continue
                if [normalize(text) for text in source['column_headings']] == [normalize(text) for text in headings]:
                    matches.append(source)
    return matches[0] if len(matches) == 1 else None


def evaluate(pdf_dir):
    corpus = json.loads(DATASET.read_text(encoding='utf-8'))
    expected_hashes = {paper['arxiv_id']: paper['sha256'] for paper in corpus['papers']}
    raw_by_paper, text_by_paper, page_results, timings = {}, {}, {}, {}
    rows = []
    for query, paper, page, caption, model, headings, value in TARGETS:
        if paper not in raw_by_paper:
            raw = (pdf_dir / f'{paper}.pdf').read_bytes()
            if digest(raw) != expected_hashes[paper]:
                raise ValueError(f'{paper}: PDF hash differs from the version pinned in the retrieval benchmark.')
            raw_by_paper[paper] = raw
            text_by_paper[paper] = parse_pdf(raw, 100)
        key = (paper, page)
        if key not in page_results:
            start = perf_counter()
            page_results[key] = read_tables(raw_by_paper[paper], page)
            timings[f'{paper} page {page}'] = round(perf_counter() - start, 3)
        text = text_by_paper[paper][page - 1]
        cell = matching_cell(page_results[key]['tables'], caption, model, headings, value)
        rows.append({
            'query': query, 'paper': paper, 'page': page,
            'gold': {'caption_contains': caption, 'row_label': model,
                     'column_headings': list(headings), 'value': value},
            'pypdf_value_on_page': normalize(value) in normalize(text),
            'pypdf_model_and_value_on_same_line': any(
                normalize(model) in normalize(line) and normalize(value) in normalize(line)
                for line in text.splitlines()
            ),
            'docling_exact_cell': cell is not None, 'docling_cell': cell,
        })
    questions = sorted({row['query'] for row in rows})
    return {
        'scope': 'Pinned PDF and correct page supplied. pypdf checks are text availability checks. '
                 'Docling checks an explicit caption, model row, column heading and complete cell value.',
        'parser': next(iter(page_results.values()))['parser'], 'pages': len(page_results),
        'pypdf_value_hits': sum(row['pypdf_value_on_page'] for row in rows),
        'pypdf_same_line_hits': sum(row['pypdf_model_and_value_on_same_line'] for row in rows),
        'docling_exact_cells': sum(row['docling_exact_cell'] for row in rows),
        'docling_complete_questions': sum(
            all(row['docling_exact_cell'] for row in rows if row['query'] == query) for query in questions
        ),
        'question_count': len(questions), 'cell_count': len(rows), 'page_extraction_s': timings, 'targets': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf-dir', required=True, type=Path,
                        help='Directory containing 2602.14071v3.pdf and 2408.16145v2.pdf')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        report = json.dumps(evaluate(args.pdf_dir), ensure_ascii=False, indent=2) + '\n'
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding='utf-8')
        else:
            print(report, end='')
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Table evaluation failed: {exc}\n')


if __name__ == '__main__':
    main()
