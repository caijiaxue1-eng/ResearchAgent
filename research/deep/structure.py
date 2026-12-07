"""Supplement stable text chunks with PDF headings and a searchable visual catalog."""
import re
from io import BytesIO
from itertools import takewhile

from retrieval.lexical import tokenize

from .documents import HEADINGS, retrieve


NUMBERED_HEADING = re.compile(
    r'^\s*(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,5}\.)\s+([^.!?\n]{3,100})\s*$'
)
SECTION_ALIASES = {
    'experimental results': 'results', 'results and discussion': 'results',
    'experimental evaluation': 'experiments', 'experimental settings': 'experiments',
    'evaluation protocol': 'experiments', 'model architecture': 'methods',
    'proposed method': 'methods', 'materials and methods': 'methods',
    'network architecture': 'methods',
}
VISUAL_LABEL = re.compile(
    r'(?<!\w)(fig(?:ure)?\.?|table|图|表)\s*([0-9]+[a-z]?(?:[.\-][0-9]+)*|[ivxlcdm]+)(?!\w)',
    re.IGNORECASE,
)


def label_from(text):
    match = VISUAL_LABEL.search(text)
    if not match:
        return None
    kind = 'table' if match[1].casefold() in {'table', '表'} else 'figure'
    return kind, match[2].casefold()


def _heading_text(text):
    match = NUMBERED_HEADING.fullmatch(text)
    return (match[1] if match else text).strip()


def _section(text):
    text = _heading_text(text).casefold()
    return SECTION_ALIASES.get(text) or HEADINGS.get(text)


def pdf_bookmarks(raw, page_count):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(raw))
        queue = [(title, 1) for title in reversed(reader.outline)]
        marks = []
        while queue and len(marks) < 300:
            entry, level = queue.pop()
            if isinstance(entry, list):
                if level < 12:
                    queue.extend((child, level + 1) for child in reversed(entry))
                continue
            index = reader.get_destination_page_number(entry)
            if index is not None and 0 <= index < page_count and entry.title.strip():
                marks.append((index + 1, entry.title.strip()[:180], level))
        return marks
    except (PyPdfError, ValueError, TypeError, AttributeError, IndexError, KeyError, OSError, RecursionError):
        return []


def outline_marks(pages, bookmarks):
    by_page = {}
    for page, title, level in bookmarks:
        by_page.setdefault(page, []).append((title, level))
    marks = []
    for page, text in enumerate(pages, 1):
        page_marks = {}
        for match in re.finditer(r'[^\r\n]+', text):
            title = match[0].strip()
            numbered = NUMBERED_HEADING.fullmatch(title)
            known = _section(title)
            if known or (numbered and title[0].isdigit() and any(ch.isalpha() for ch in numbered[1])):
                level = title.split()[0].strip('.').count('.') + 1 if numbered else 1
                page_marks[match.start()] = (title, known, level, 'text')
        unmatched = []
        for title, level in by_page.get(page, []):
            header = _heading_text(title)
            pattern = r'^\s*(?:\d+(?:\.\d+)*\.?\s+)?' + re.escape(header) + r'\s*$'
            matches = list(re.finditer(pattern.replace(r'\s', r'[^\S\n]'), text, re.I | re.M))
            if matches:
                page_marks[matches[0].start()] = (title, _section(title), level, 'bookmark')
            else:
                unmatched.append((title, level))
        if len(unmatched) == 1 and 0 not in page_marks:
            title, level = unmatched[0]
            page_marks[0] = (title, _section(title), level, 'bookmark-page')
        marks.extend({'page_number': page, 'offset': offset, 'title': title, 'section': section,
                      'level': level, 'source': source}
                     for offset, (title, section, level, source) in sorted(page_marks.items()))
    return marks


def annotate_chunks(chunks, marks):
    position = 0
    path = []
    for chunk in chunks:
        limit = (chunk['page_number'], chunk['start_offset'])
        while position < len(marks):
            mark = marks[position]
            if (mark['page_number'], mark['offset']) > limit:
                break
            path = [parent for parent in path if parent['level'] < mark['level']]
            path.append(mark)
            position += 1
        boundary = chunk['page_number'], chunk['end_offset']
        inside = list(takewhile(lambda mark: (mark['page_number'], mark['offset']) < boundary,
                               (marks[index] for index in range(position, len(marks)))))
        headings = path + inside
        if headings:
            chunk['section_path'] = [mark['title'] for mark in path]
            chunk['nearby_headings'] = [mark['title'] for mark in inside]
            chunk['section_types'] = list(dict.fromkeys(mark['section'] for mark in headings if mark['section']))
        else:
            chunk.update(section_path=[], nearby_headings=[], section_types=[])
    return chunks


def search_chunks(chunks, query, section, top_k, *, retriever, paper_id):
    hits = retrieve(chunks, query, None, max(5, top_k) if section else top_k,
                    retriever=retriever, paper_id=paper_id)
    if section:
        preferred = _section(section) or section.strip().casefold()
        def priority(index_and_hit):
            index, hit = index_and_hit
            titles = [title.casefold() for title in hit['section_path'] + hit['nearby_headings']]
            matches = preferred in [hit['section'], *hit['section_types'], *titles]
            return index - (1.25 if matches else 0)
        hits = [hit for _, hit in sorted(enumerate(hits), key=priority)]
    indices = {item['chunk_id']: index for index, item in enumerate(chunks)}
    for hit in hits[:top_k]:
        index = indices[hit['chunk_id']]
        hit['neighbors'] = [
            {'chunk_id': chunks[near]['chunk_id'], 'page_number': chunks[near]['page_number']}
            for near in [index - 1, index + 1] if 0 <= near < len(chunks)
        ]
    return hits[:top_k]


def visual_catalog(pages):
    catalog = []
    for page, text in enumerate(pages, 1):
        for line in text.splitlines():
            line = line.strip()
            match = VISUAL_LABEL.match(line)
            if match:
                kind, number = label_from(match[0])
                tail = line[match.end():].strip()
                reference = bool(re.match(r'^(?:shows?|illustrates?|presents?|depicts?|summari[sz]es?|中|所示)', tail, re.I))
                catalog.append({'kind': kind, 'number': number, 'page_number': page, 'text': line[:360],
                                'source': 'text_reference' if reference else 'caption_candidate'})
    return catalog


def find_visuals(catalog, query, kind, limit):
    label = label_from(query)
    terms = set(tokenize(query))
    best = {}
    for entry in catalog:
        if kind and entry['kind'] != kind:
            continue
        if label and label != (entry['kind'], entry['number']):
            continue
        exact = bool(label)
        words = set(tokenize(entry['text']))
        overlap = len(terms & words)
        if not (exact or overlap):
            continue
        score = 2 * overlap + int(entry['source'] == 'caption_candidate')
        key = entry['kind'], entry['number'], entry['page_number']
        if key not in best or score > best[key][0]:
            best[key] = (score, entry)
    return [entry for _, entry in sorted(best.values(), key=lambda hit: -hit[0])[:limit]]
