"""Session-scoped search, document and evidence state shared by authorized agents."""
import json
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from retrieval import Retriever
from tools.registry import ToolExecutionError, ToolRegistry

from .documents import HEADINGS, MIB, digest, make_chunks, parse_pdf, parser_version, retrieve, serialized
from .figures import FigureObservation, checked_image, figure_excerpt, render_figure, save_image
from .providers import ARXIV_MCP_SOURCE, PaperCatalog, archive_id_from_url, arxiv_lookup_id
from .structure import annotate_chunks, find_visuals, label_from, outline_marks, pdf_bookmarks, search_chunks, visual_catalog
from .tables import PAGE_LIMIT, cell_excerpt, cell_source, page_view, read_tables


class ResourceBudget:
    defaults = {'search_requests': 10, 'metadata_requests': 12, 'pdf_downloads': 5, 'download_bytes': 100 * MIB,
                'parsed_pages': 300, 'chunk_reads': 40, 'evidence_records': 30}

    def __init__(self, limits=None, used=None):
        self.limits = self.defaults | (limits or {})
        if any(type(value) is not int or value < 0 for value in self.limits.values()):
            raise ValueError('Research resource limits must be nonnegative integers')
        self.used = Counter(used or {})

    def remaining(self, name):
        return self.limits[name] - self.used[name]

    def use(self, name, amount=1):
        if amount > self.remaining(name):
            raise ToolExecutionError('RESEARCH_BUDGET', f'Exhausted research budget for {name}')
        self.used[name] += amount


PaperID = Annotated[str, StringConstraints(pattern=r'^P[1-9][0-9]{0,5}$')]
ChunkID = Annotated[str, StringConstraints(pattern=r'^C[0-9]{3,7}$')]
EvidenceID = Annotated[str, StringConstraints(pattern=r'^E[0-9]{3,7}$')]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
SearchMode = Literal['keyword', 'semantic', 'exact']
CitationDirection = Literal['citing', 'references', 'related']
Year = Annotated[int, Field(ge=1000, le=2100)]
SearchLimit = Annotated[int, Field(ge=1, le=10)]
FigureID = Annotated[str, StringConstraints(pattern=r'^F[0-9]{3,7}$')]


class ComparisonQuery(BaseModel):
    model_config = ConfigDict(extra='forbid')
    condition: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    query: Query
    section: str | None = None


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')

    evidence_id: EvidenceID
    paper_id: PaperID
    version_id: str
    evidence_type: str
    document_id: str | None = None
    document_hash: str | None = None
    parser: str | None = None
    chunk_id: ChunkID | None = None
    page_number: int | None = None
    section: str | None = None
    quote: str
    start_offset: int
    end_offset: int
    content_hash: str
    extracted_by: str


class TableEvidenceRecord(EvidenceRecord):
    evidence_type: Literal['table'] = 'table'
    start_offset: None = None
    end_offset: None = None
    table_source: dict


class FigureEvidenceRecord(EvidenceRecord):
    evidence_type: Literal['figure'] = 'figure'
    start_offset: None = None
    end_offset: None = None
    figure_source: dict


def evidence_spans(text):
    """Bounded, deterministic source slices. Offsets are Python character positions."""
    spans = []
    cursor = 0
    while cursor < len(text):
        end = min(len(text), cursor + 650)
        if end < len(text):
            matches = list(re.finditer(r"[.!?。！？](?:\s|$)|\n", text[cursor + 150:end]))
            if matches:
                end = cursor + 150 + matches[-1].end()
            else:
                boundary = text.rfind(" ", cursor + 150, end)
                if boundary >= 0:
                    end = boundary + 1
        raw = text[cursor:end]
        quote = raw.strip()
        if len(quote) >= 10:
            start = cursor + len(raw) - len(raw.lstrip())
            spans.append({"span_id": f"S{len(spans)+1:02d}", "start": start, "end": start + len(quote),
                          "preview": quote[:100]})
        cursor = end
    return spans


def _query_key(query):
    return ' '.join(query.split())


class DeepLedger:
    def __init__(self, providers, documents, downloader, budget, saved=None, *, retriever=None, tables_enabled=False,
                 structured_retrieval=False, figures_enabled=False):
        saved = saved or {}
        self.providers, self.documents, self.downloader, self.budget = providers, documents, downloader, budget
        self.catalog = PaperCatalog(saved.get('papers'))
        self.papers = self.catalog.papers
        self.queries = saved.get('queries', [])
        self.refs = saved.get('documents', {})
        self.evidence = saved.get('records', {})
        self.seen = {actor: {tuple(record) for record in records} for actor, records in saved.get('seen', {}).items()}
        self.provenance = saved.get('provenance', [])
        self.indices = {}
        self.retriever = retriever or Retriever()
        self._rank_chunks = lru_cache(maxsize=64)(self._rank_chunks)
        self.tables_enabled = tables_enabled
        self.structured_retrieval = structured_retrieval
        self.figures_enabled = figures_enabled
        self.vision = None
        self.figure_reads = saved.get('figure_reads', {})
        self.structure = {}
        self.page_text = {}
        if figures_enabled:
            self.budget.limits.setdefault('figure_reads', 6)
        self.table_pages = saved.get('table_pages', {})
        if tables_enabled:
            self.budget.limits.setdefault('table_pages', PAGE_LIMIT)
        for ref, metadata in self.refs.items():
            if metadata['version_id'] != self.catalog.require(ref).version_id:
                raise ValueError('Pinned document does not match the saved paper version')
            _, pages = self.documents.load(metadata)
            self.indices[ref] = make_chunks(pages)
            self.page_text[ref] = pages
        for ref, pages in self.table_pages.items():
            for page_key, record in pages.items():
                payload = {key: value for key, value in record.items() if key != 'content_hash'}
                if (ref not in self.refs or not 1 <= int(page_key) <= self.refs[ref]['page_count']
                        or record['paper_id'] != ref or str(record['page_number']) != page_key
                        or record['document_hash'] != self.refs[ref]['pdf_hash']
                        or digest(serialized(payload)) != record['content_hash']):
                    raise ValueError('Pinned table page failed integrity verification')
        for stored in self.evidence.values():
            self.check_record(stored)

    def note(self, actor, action, paper_ids, **details):
        for paper_id in dict.fromkeys(paper_ids):
            self.provenance.append({'agent_id': actor, 'action': action, 'paper_id': paper_id, **details})

    def pin_paper(self, paper, document=None):
        ref = self.catalog.add(paper)
        if document is not None and ref not in self.refs:
            if document['version_id'] != paper.version_id:
                raise ValueError('Pinned document does not match the selected paper version')
            metadata, pages = self.documents.load(document)
            self.refs[ref] = metadata
            self.indices[ref] = make_chunks(pages)
            self.page_text[ref] = pages
            self.note('main', 'paper_attached', [ref], version_id=paper.version_id)
        return ref

    def discovered(self, actor):
        return {ref for kind, ref, _ in self.seen.get(actor, ()) if kind == 'search_hit'}

    @property
    def uses_openalex_mcp(self):
        return set(self.providers) == {'openalex-mcp'}

    @property
    def uses_arxiv_mcp(self):
        return set(self.providers) == {ARXIV_MCP_SOURCE}

    def search(self, query, limit, sources, actor, *, mode='keyword', filters=None):
        if self.uses_arxiv_mcp:
            if sources and not set(sources) <= {ARXIV_MCP_SOURCE, 'arxiv'}:
                raise ToolExecutionError('PAPER_SOURCE', 'This run uses arXiv MCP')
            return self._mcp_search(ARXIV_MCP_SOURCE, query, limit, actor, 'search_papers', {},
                                    lambda: self.providers[ARXIV_MCP_SOURCE].search(query, limit))
        if self.uses_openalex_mcp:
            from .openalex_mcp import VersionUnconfirmed

            provider = self.providers['openalex-mcp']
            options = {'mode': mode, 'filters': filters or {}}

            def search_openalex():
                try:
                    return provider.search(query, limit, **options)
                except VersionUnconfirmed as exc:
                    pinned = exc.candidate.model_copy(update={
                        'version_id': 'arxiv:' + exc.exact, 'arxiv_id': exc.exact, 'abstract': None,
                        'landing_url': 'https://arxiv.org/abs/' + exc.exact,
                        'pdf_url': 'https://arxiv.org/pdf/' + exc.exact, 'cached_version_only': True,
                    })
                    cached = self.documents.cached(pinned, parser_version())
                    if not cached or archive_id_from_url(cached[0]['source_url']) != exc.exact:
                        raise
                    return [pinned]

            return self._mcp_search('openalex-mcp', query, limit, actor, 'search_papers', options, search_openalex)
        names = list(dict.fromkeys(sources or self.providers))
        if not names or not set(names) <= self.providers.keys():
            raise ToolExecutionError('PAPER_SOURCE', 'Choose only currently configured sources: ' + ', '.join(self.providers))
        if arxiv_lookup_id(query) or query.startswith(('arxiv:', 'id:')):
            names = [name for name in names if name in ('arxiv', ARXIV_MCP_SOURCE)]
        elif query.startswith(('doi:', 'openalex:')):
            names = [name for name in names if name == 'openalex']
        if not names:
            raise ToolExecutionError('PAPER_SOURCE', 'The supplied stable ID requires a different configured source')
        found = []
        for name in names:
            previous = next((item for item in self.queries if item['source'] == name
                             and _query_key(item['query']) == _query_key(query)
                             and item['limit'] >= limit and item['status'] == 'ok'), None)
            if previous:
                found.append(previous['paper_ids'][:limit])
                continue
            try:
                self.budget.use('search_requests')
            except ToolExecutionError:
                break
            event = {'source': name, 'query': query, 'limit': limit, 'status': 'error'}
            self.queries.append(event)
            try:
                records = self.providers[name].search(query, limit)
            except Exception:
                continue
            if query.startswith('arxiv:') and re.search(r'v[0-9]+$', query):
                records = [record for record in records if record.version_id == query]
            refs = list(dict.fromkeys(self.catalog.add(record) for record in records))
            found.append(refs)
            event.update(status='ok', paper_ids=refs)
        if not found:
            message = 'Academic search failed or reached its limit; check provider access and the request budget'
            raise ToolExecutionError('ACADEMIC_SEARCH_FAILED', message)
        # Interleave results so early hits from one provider do not dominate.
        combined = dict.fromkeys(seq[index] for index in range(limit) for seq in found if index < len(seq))
        selected = list(combined)[:limit]
        self.note(actor, 'search_papers', selected, sources=names)
        return self._hits(selected)

    def _hits(self, refs):
        return [{'paper_id': ref, **self.papers[ref].model_dump(exclude={'abstract', 'pdf_url', 'metadata_complete'},
                                                               exclude_none=True)} for ref in refs]

    def _mcp_search(self, source, query, limit, actor, tool, options, operation):
        # Whitespace-only variants ("EEG  fatigue " vs "EEG fatigue") return the same hits; a larger
        # earlier limit already contains the first `limit` results of a narrower repeat.
        key = _query_key(query)
        previous = next((row for row in self.queries if row['source'] == source and _query_key(row['query']) == key
                         and row['limit'] >= limit and row.get('tool') == tool and row.get('options') == options
                         and row['status'] == 'ok'), None)
        if previous is None:
            self.budget.use('search_requests')
            previous = {'source': source, 'tool': tool, 'query': query, 'limit': limit, 'options': options,
                        'status': 'error'}
            self.queries.append(previous)
            try:
                records = operation()
            except ToolExecutionError as exc:
                previous['error_code'] = exc.code
                raise
            refs = list(dict.fromkeys(self.catalog.add(record) for record in records))[:limit]
            details = getattr(self.providers[source], 'last_search', {})
            previous.update(status='ok', paper_ids=refs, **details)
        refs = previous['paper_ids'][:limit]
        self.note(actor, tool, refs, sources=[source])
        return self._hits(refs)

    def citations(self, ref, direction, limit, actor):
        item = self.catalog.require(ref)
        provider = self.providers['openalex-mcp']
        return self._mcp_search('openalex-mcp', ref, limit, actor, 'search_citations', {'direction': direction},
                                lambda: provider.citations(item, direction, limit))

    def hydrate(self, ref, actor):
        paper = self.catalog.require(ref)
        if paper.metadata_complete or not self.uses_openalex_mcp:
            return paper
        self.budget.use('metadata_requests')
        detail = self.providers['openalex-mcp'].get_paper('openalex:' + paper.openalex_id)
        if detail is None or detail.openalex_id != paper.openalex_id or detail.version_id != paper.version_id:
            raise ToolExecutionError('PAPER_METADATA_MISMATCH', 'OpenAlex did not confirm the selected paper record')
        self.papers[ref] = detail
        self.note(actor, 'metadata_loaded', [ref], sources=['openalex-mcp'])
        return detail

    def paper(self, ref):
        record = self.catalog.require(ref)
        return {'paper_id': ref, **record.model_dump(exclude={'pdf_url'}),
                'abstract': (record.abstract or '')[:4200]}

    def fetch(self, ref, actor):
        if ref in self.refs:
            return self._document_result(ref, cached=True)
        paper = self.hydrate(ref, actor)
        parser = parser_version()
        version_pinned = not paper.arxiv_id or bool(re.search(r'v[0-9]+$', paper.arxiv_id))
        cached = self.documents.cached(paper, parser) if version_pinned else None
        if paper.cached_version_only and (not cached or archive_id_from_url(cached[0]['source_url']) != paper.arxiv_id):
            raise ToolExecutionError('PAPER_VERSION_UNCONFIRMED', 'The exact archived PDF is unavailable or invalid')
        if cached:
            metadata, pages = cached
        else:
            if not paper.pdf_url:
                raise ToolExecutionError('PDF_UNAVAILABLE', 'This paper has no available PDF for the selected version')
            if self.budget.remaining('parsed_pages') <= 0:
                raise ToolExecutionError('RESEARCH_BUDGET', 'No remaining PDF page budget')
            raw, url = self.downloader.download(paper, self.budget)
            if ((self.uses_openalex_mcp or ARXIV_MCP_SOURCE in paper.sources) and paper.arxiv_id and version_pinned
                    and archive_id_from_url(url) != paper.arxiv_id):
                raise ToolExecutionError('PAPER_VERSION_UNCONFIRMED', 'The PDF redirect did not preserve the requested edition')
            self.note(actor, 'downloaded', [ref])
            pages = parse_pdf(raw, self.budget.remaining('parsed_pages'))
            self.budget.use('parsed_pages', len(pages))
            metadata, pages = self.documents.save(paper, raw, pages, parser, url)
        self.refs[ref] = metadata
        self.indices[ref] = make_chunks(pages)
        self.page_text[ref] = pages
        self.note(actor, 'parsed', [ref], document_id=metadata['document_id'], cached=bool(cached))
        return self._document_result(ref, cached=bool(cached))

    def _document_result(self, ref, cached):
        metadata = self.refs[ref]
        return {'paper_id': ref, 'status': 'parsed', 'cache_hit': cached,
                **{key: metadata[key] for key in ('document_id', 'pdf_hash', 'parser', 'page_count', 'size_bytes', 'license')}}

    def _chunks(self, ref):
        if ref not in self.indices:
            raise ToolExecutionError('PDF_NOT_READY', 'Fetch and parse the PDF first')
        return self.indices[ref]

    def _chunk(self, ref, chunk_id):
        found = next((chunk for chunk in self._chunks(ref) if chunk['chunk_id'] == chunk_id), None)
        if found is None:
            raise ToolExecutionError('CHUNK_UNKNOWN', 'Chunk does not belong to this paper')
        return found

    def outline(self, ref):
        groups = {}
        for chunk in self._chunks(ref):
            section = chunk['section'] or 'unlabeled'
            groups.setdefault(section, set()).add(chunk['page_number'])
        result = {'paper_id': ref, 'sections': [{'section': section, 'pages': sorted(pages)} for section, pages in groups.items()]}
        if self.structured_retrieval:
            marks = self._structure(ref)['headings']
            result['headings'] = [{key: item[key] for key in ('title', 'page_number', 'level', 'section', 'source')}
                                  for item in marks[:60]]
        return result

    def _structure(self, ref):
        self._chunks(ref)
        if ref not in self.structure:
            pages = self.page_text[ref]
            raw = self.documents.read_pdf(self.refs[ref])
            marks = outline_marks(pages, pdf_bookmarks(raw, len(pages)))
            annotate_chunks(self.indices[ref], marks)
            self.structure[ref] = {'headings': marks, 'visuals': visual_catalog(pages)}
        return self.structure[ref]

    def find_chunks(self, ref, query, section, top_k):
        section = section.strip().casefold() if section else None
        # A pinned document is immutable for this run. Copy ranked hits before exposing them.
        return [deepcopy(hit) | {'paper_id': ref} for hit in self._rank_chunks(ref, query, section, top_k)]

    def _rank_chunks(self, ref, query, section, top_k):
        if self.structured_retrieval:
            self._structure(ref)
            return search_chunks(self._chunks(ref), query, section, top_k, retriever=self.retriever, paper_id=ref)
        return retrieve(self._chunks(ref), query, HEADINGS.get(section, section), top_k,
                        retriever=self.retriever, paper_id=ref)

    def read_chunk(self, ref, chunk_id):
        self.budget.use('chunk_reads')
        return self._chunk(ref, chunk_id) | {'paper_id': ref}

    def adjacent_chunks(self, ref, chunk_id, direction):
        self._chunk(ref, chunk_id)
        chunks = self._chunks(ref)
        middle = next(index for index, item in enumerate(chunks) if item['chunk_id'] == chunk_id)
        steps = {'previous': (-1,), 'next': (1,), 'both': (-1, 1)}[direction]
        selected = [chunks[middle + delta] for delta in steps if 0 <= middle + delta < len(chunks)]
        self.budget.use('chunk_reads', len(selected))
        return [item | {'paper_id': ref, 'spans': evidence_spans(item['text'])} for item in selected]

    def search_visuals(self, ref, query, kind, limit):
        catalog = self._structure(ref)['visuals']
        return [item | {'paper_id': ref} for item in find_visuals(catalog, query, kind, limit)]

    def read_figure(self, ref, page_number, figure_label, question):
        self._chunks(ref)
        if self.vision is None:
            raise ToolExecutionError('FIGURE_VISION_CONFIG', 'Configure RESEARCH_VISION_MODEL before reading figures.')
        doc = self.refs[ref]
        if not 1 <= page_number <= doc['page_count']:
            raise ToolExecutionError('FIGURE_PAGE_UNKNOWN', 'Use a physical page of the selected PDF.')
        self.budget.use('figure_reads')
        png, location = render_figure(self.documents.read_pdf(doc), page_number, figure_label,
                                      prefer_layout=self.documents.dataset != 'fixture')
        expected = label_from(figure_label)
        caption = location['caption']
        if not caption and expected:
            caption = next((item['text'] for item in self._structure(ref)['visuals']
                            if item['page_number'] == page_number and item['source'] == 'caption_candidate'
                            and expected == (item['kind'], item['number'])), '')
        analysis = FigureObservation.model_validate(self.vision(png, figure_label, question, caption))
        if not analysis.located or (expected and location['scope'] == 'page'
                                    and expected != label_from(analysis.figure_label or '')):
            raise ToolExecutionError('FIGURE_UNCERTAIN', 'The vision model could not confirm the requested figure on this page.')
        image_hash = save_image(self.documents.root, png)
        identity = f'F{len(self.figure_reads) + 1:03d}'
        source = {'figure_id': identity, 'paper_id': ref, 'page_number': page_number,
                  'document_hash': doc['pdf_hash'], 'image_hash': image_hash, **location, 'caption': caption,
                  'target_label': figure_label,
                  'vision_model': getattr(getattr(self.vision, 'model', None), 'model', None),
                  'observation': analysis.model_dump()}
        self.figure_reads[identity] = source | {'source_hash': digest(serialized(source))}
        self.note('figure-vision', 'figure_interpreted', [ref], figure_id=identity, page_number=page_number)
        return self.figure_reads[identity]

    def figure_image(self, image_hash):
        return checked_image(self.documents.root, image_hash)

    def _figure_record(self, ref, identity):
        item = self.figure_reads.get(identity)
        if not item or item['paper_id'] != ref:
            raise ToolExecutionError('FIGURE_UNKNOWN', 'Read a figure from this paper before registering it.')
        doc = self.refs[ref]
        fields = {key: value for key, value in item.items() if key != 'source_hash'}
        if (item['figure_id'] != identity or doc['pdf_hash'] != item['document_hash']
                or not 1 <= item['page_number'] <= doc['page_count']
                or item['source_hash'] != digest(serialized(fields))):
            raise ValueError('Figure interpretation does not match the pinned PDF')
        self.figure_image(item['image_hash'])
        quote = figure_excerpt(item)
        return {'paper_id': ref, 'version_id': self.catalog.require(ref).version_id, 'evidence_type': 'figure',
                'document_id': doc['document_id'], 'document_hash': doc['pdf_hash'], 'parser': item['renderer'],
                'page_number': item['page_number'], 'quote': quote, 'content_hash': digest(quote), 'figure_source': item}

    def register_figure(self, actor, ref, identity):
        if ('figure', ref, identity) not in self.seen.get(actor, set()):
            raise ToolExecutionError('EVIDENCE_NOT_SEEN', 'Read the figure result in a previous model turn first.')
        source = self._figure_record(ref, identity)
        found = next((eid for eid, item in self.evidence.items()
                      if item.get('figure_source') == source['figure_source']), None)
        if found is None:
            self.budget.use('evidence_records')
            found = f'E{len(self.evidence) + 1:03d}'
            self.evidence[found] = FigureEvidenceRecord(evidence_id=found, extracted_by=actor, **source).model_dump()
        self.note(actor, 'evidence_verified', [ref], evidence_id=found)
        return self.evidence_pointer(self.evidence[found])

    def inspect_figure(self, record, question):
        if self.vision is None or record['evidence_type'] != 'figure':
            raise ToolExecutionError('FIGURE_REVIEW_UNAVAILABLE', 'A visual evidence record and configured vision model are required.')
        source = self.check_record(record).figure_source
        self.budget.use('figure_reads')
        raw = self.figure_image(source['image_hash'])
        return self.vision(raw, source['target_label'], question, source['caption'], role='reviewer')

    def read_table(self, ref, page_number, table_number, row_start, row_count, row_query):
        doc = self.refs.get(ref)
        if doc is None:
            raise ToolExecutionError('PDF_NOT_READY', 'Fetch and parse the PDF first.')
        if not 1 <= page_number <= doc['page_count']:
            raise ToolExecutionError('TABLE_PAGE_UNKNOWN', 'Use a physical PDF page within this paper.')
        self.budget.use('chunk_reads')
        page_key = str(page_number)
        cached = self.table_pages.get(ref, {}).get(page_key)
        if cached is None:
            self.budget.use('table_pages')
            try:
                raw = self.documents.read_pdf(doc)
            except (ValueError, OSError) as exc:
                raise ToolExecutionError('TABLE_PDF_UNAVAILABLE', 'Could not open the pinned PDF.') from exc
            payload = read_tables(raw, page_number) | {
                'paper_id': ref, 'page_number': page_number, 'document_hash': doc['pdf_hash'],
            }
            cached = payload | {'content_hash': digest(serialized(payload))}
            self.table_pages.setdefault(ref, {})[page_key] = cached
        return page_view(cached, table_number, row_start, row_count, row_query)

    def _table_record(self, ref, page_number, table_number, row, column):
        page = self.table_pages.get(ref, {}).get(str(page_number))
        table = next((item for item in page['tables'] if item['table_number'] == table_number), None) if page else None
        if table is None:
            raise ToolExecutionError('TABLE_UNKNOWN', 'Read the requested table page first.')
        source = cell_source(table, row, column)
        quote = cell_excerpt(source)
        return {
            'paper_id': ref, 'version_id': self.catalog.require(ref).version_id, 'evidence_type': 'table',
            'document_id': self.refs[ref]['document_id'], 'document_hash': page['document_hash'],
            'parser': page['parser'], 'page_number': page_number, 'quote': quote,
            'content_hash': digest(quote), 'table_source': source,
        }

    def register_table(self, actor, ref, page_number, table_number, row, column):
        seen_key = ('table_row', ref, f'{page_number}:{table_number}:{row}')
        if seen_key not in self.seen.get(actor, set()):
            raise ToolExecutionError('EVIDENCE_NOT_SEEN', 'Read the table row in a previous model turn first.')
        source = self._table_record(ref, page_number, table_number, row, column)
        found = next((eid for eid, item in self.evidence.items()
                      if all(item.get(key) == value for key, value in source.items())), None)
        if found is None:
            self.budget.use('evidence_records')
            found = f'E{len(self.evidence) + 1:03d}'
            self.evidence[found] = TableEvidenceRecord(evidence_id=found, extracted_by=actor, **source).model_dump()
        self.note(actor, 'evidence_verified', [ref], evidence_id=found)
        return self.evidence_pointer(self.evidence[found])

    def observe_context(self, actor, messages):
        """Record acknowledged tool content present in an actual model request."""
        seen = self.seen.setdefault(actor, set())
        for message in messages:
            if message.get('role') != 'tool':
                continue
            data = json.loads(message['content'])
            result = data.get('result')
            if not data.get('ok'):
                continue
            if isinstance(result, list):
                for item in result:
                    if isinstance(item, dict) and 'work_id' in item and 'version_id' in item and 'paper_id' in item:
                        seen.add(('search_hit', item['paper_id'], ''))
                    elif isinstance(item, dict) and {'text', 'chunk_id', 'paper_id', 'content_hash'} <= item.keys():
                        ref = item['paper_id']
                        chunk = self._chunk(ref, item['chunk_id'])
                        key = ('chunk', ref, item['chunk_id'])
                        if chunk['content_hash'] == item['content_hash'] and chunk['text'] == item['text'] and key not in seen:
                            seen.add(key)
                            self.note(actor, 'delivered_chunk', [ref], item_id=item['chunk_id'])
                continue
            if not isinstance(result, dict) or 'paper_id' not in result:
                continue
            ref = result['paper_id']
            key = None
            if 'evidence_id' in result and 'quote' in result and result == self.evidence.get(result['evidence_id']):
                key = ('evidence', ref, result['evidence_id'])
            elif 'figure_id' in result and result == self.figure_reads.get(result['figure_id']):
                key = ('figure', ref, result['figure_id'])
            elif 'chunk_id' in result and 'text' in result and ref in self.indices:
                chunk = self._chunk(ref, result['chunk_id'])
                if result['content_hash'] == chunk['content_hash'] and result['text'] == chunk['text']:
                    key = ('chunk', ref, result['chunk_id'])
            elif result.get('table') and 'selection' in result:
                page_number = result.get('page_number')
                page = self.table_pages.get(ref, {}).get(str(page_number))
                if page and result == page_view(page, **result['selection']):
                    table_number = result['table']['table_number']
                    for row in result['rows']:
                        identity = f'{page_number}:{table_number}:{row["row"]}'
                        marker = ('table_row', ref, identity)
                        if marker not in seen:
                            seen.add(marker)
                            self.note(actor, 'delivered_table_row', [ref], item_id=identity)
            elif result.get('abstract') and ref in self.papers and result['abstract'] == self.paper(ref)['abstract']:
                key = ('abstract', ref, '')
            if key and key not in seen:
                seen.add(key)
                self.note(actor, 'delivered_' + key[0], [ref], item_id=key[2])

    def register_span(self, actor, ref, chunk_id, span_id):
        text = self._chunk(ref, chunk_id)['text'] if chunk_id else self.paper(ref)['abstract']
        span = next((s for s in evidence_spans(text) if s['span_id'] == span_id), None)
        if span is None:
            raise ToolExecutionError('EVIDENCE_SPAN_UNKNOWN', 'Select a span ID from the exact source you read')
        return self.register(actor, ref, chunk_id, text[span['start']:span['end']], span['start'])

    def register(self, actor, ref, chunk_id, quote, offset=None):
        kind = 'chunk' if chunk_id else 'abstract'
        if (kind, ref, chunk_id or '') not in self.seen.get(actor, set()):
            raise ToolExecutionError('EVIDENCE_NOT_SEEN', 'Read this source and receive it in a model turn before registering a quote')
        paper = self.catalog.require(ref)
        if chunk_id:
            chunk = self._chunk(ref, chunk_id)
            doc = self.refs[ref]
            text = chunk['text']
            origin = chunk['start_offset']
            location = {'chunk_id': chunk_id, 'page_number': chunk['page_number'], 'section': chunk['section'],
                        'document_id': doc['document_id'], 'document_hash': doc['pdf_hash'], 'parser': doc['parser']}
        else:
            text, origin, location = self.paper(ref)['abstract'], 0, {}
        if quote != quote.strip():
            raise ToolExecutionError('EVIDENCE_MISMATCH', 'Select the exact quote without outer whitespace')
        position = text.find(quote) if offset is None else offset
        if position < 0 or text[position:position + len(quote)] != quote:
            raise ToolExecutionError('EVIDENCE_MISMATCH', 'Quote must match the exact text and offset in the source')
        start = origin + position
        for entry in self.evidence.values():
            if (entry['paper_id'], entry['chunk_id'], entry['start_offset'], entry['quote']) == (ref, chunk_id, start, quote):
                self.note(actor, 'evidence_verified', [ref], evidence_id=entry['evidence_id'])
                return self.evidence_pointer(entry)
        self.budget.use('evidence_records')
        identity = f'E{len(self.evidence) + 1:03d}'
        item = EvidenceRecord(evidence_id=identity, paper_id=ref, version_id=paper.version_id,
                              evidence_type='fulltext' if chunk_id else 'abstract', quote=quote,
                              start_offset=start, end_offset=start + len(quote), content_hash=digest(quote),
                              extracted_by=actor, **location).model_dump()
        self.evidence[identity] = item
        self.note(actor, 'evidence_verified', [ref], evidence_id=identity)
        return self.evidence_pointer(item)

    @staticmethod
    def evidence_pointer(item):
        return {key: item[key] for key in ('evidence_id', 'paper_id', 'page_number', 'section', 'evidence_type')}

    def require_evidence(self, identity):
        record = self.evidence.get(identity)
        if record is None:
            raise ToolExecutionError('EVIDENCE_UNKNOWN', 'Use an evidence ID registered in this task')
        return record

    def check_record(self, raw):
        if raw.get('evidence_type') == 'figure':
            record = FigureEvidenceRecord.model_validate(raw)
            expected = self._figure_record(record.paper_id, record.figure_source['figure_id'])
            if (record.chunk_id is not None or record.section is not None
                    or any(raw.get(key) != value for key, value in expected.items())):
                raise ValueError('Figure evidence does not match the pinned visual interpretation')
            return record
        if raw.get('evidence_type') == 'table':
            table_record = TableEvidenceRecord.model_validate(raw)
            source = table_record.table_source
            expected = self._table_record(table_record.paper_id, table_record.page_number,
                                          source['table_number'], source['row'], source['column'])
            if (table_record.chunk_id is not None or table_record.section is not None
                    or any(raw.get(key) != value for key, value in expected.items())):
                raise ValueError('Table evidence does not match the pinned table cell')
            return table_record
        record = EvidenceRecord.model_validate(raw)
        ref = record.paper_id
        if record.version_id != self.catalog.require(ref).version_id:
            raise ValueError('Evidence paper version mismatch')
        if record.evidence_type == 'fulltext' and record.chunk_id:
            chunk, doc = self._chunk(ref, record.chunk_id), self.refs[ref]
            if (record.document_id, record.document_hash, record.parser, record.page_number, record.section) != (
                doc['document_id'], doc['pdf_hash'], doc['parser'], chunk['page_number'], chunk['section']
            ):
                raise ValueError('Evidence source location mismatch')
            text, origin = chunk['text'], chunk['start_offset']
        elif record.evidence_type == 'abstract' and all(v is None for v in (
            record.chunk_id, record.document_id, record.document_hash, record.parser, record.page_number, record.section
        )):
            text, origin = self.paper(ref)['abstract'], 0
        else:
            raise ValueError('Unknown or inconsistent evidence source')
        start, end = record.start_offset - origin, record.end_offset - origin
        if not 0 <= start < end <= len(text) or text[start:end] != record.quote or digest(record.quote) != record.content_hash:
            raise ValueError('Evidence quote or hash does not match the source')
        return record

    def observe_finalizer_evidence(self, records):
        """Call only after a successful model response to the exact supplied records."""
        for eid, record in records.items():
            if record != self.require_evidence(eid):
                raise ValueError('Finalizer evidence differs from ledger')
            self.check_record(record)
            key = ('evidence', record['paper_id'], eid)
            if key not in self.seen.setdefault('main', set()):
                self.seen['main'].add(key)
                self.note('main', 'delivered_evidence', [record['paper_id']], item_id=eid, via='answer-finalize')

    def received_evidence(self, actor, identity):
        item = self.evidence.get(identity)
        return bool(item and ('evidence', item['paper_id'], identity) in self.seen.get(actor, set()))

    def manifest(self):
        result = {'papers': self.catalog.manifest(), 'queries': self.queries, 'documents': self.refs,
                'records': self.evidence, 'provenance': self.provenance,
                'seen': {actor: sorted(values) for actor, values in self.seen.items()}, 'used': dict(self.budget.used)}
        if self.table_pages:
            result['table_pages'] = self.table_pages
        if self.figure_reads:
            result['figure_reads'] = self.figure_reads
        return result


def build_registry(ledger, *, actor='main', allowed=None, paper_scope=None,
                   discovered_only=False, evidence_scope=None):
    registry = ToolRegistry()

    def require(paper_id):
        if ((paper_scope is not None and paper_id not in paper_scope)
                or (discovered_only and paper_id not in ledger.discovered(actor))):
            raise ToolExecutionError('PAPER_SCOPE_DENIED', 'This paper was not assigned to the current agent')
        return ledger.catalog.require(paper_id)

    if ledger.uses_openalex_mcp:
        def search_papers(query: Query, mode: SearchMode = 'keyword', limit: SearchLimit = 5,
                          from_year: Year | None = None, to_year: Year | None = None,
                          open_access_only: bool | None = None) -> list[dict]:
            """Find OpenAlex works by keyword, semantic match or exact terms. Use an arxiv:, doi: or openalex: ID for direct lookup."""
            if from_year is not None and to_year is not None and from_year > to_year:
                raise ToolExecutionError('SEARCH_YEAR_RANGE', 'from_year must be no later than to_year')
            filters = {key: value for key, value in {'from_year': from_year, 'to_year': to_year,
                                                     'open_access_only': open_access_only}.items() if value is not None}
            return ledger.search(query, limit, None, actor, mode=mode, filters=filters)
    else:
        def search_papers(query: Query, sources: Annotated[list[str], Field(max_length=2)] | None = None,
                          limit: SearchLimit = 5) -> list[dict]:
            """Search by 2-4 core concepts or explicit arXiv syntax (e.g. all:EEG AND all:"motor imagery"). Plain words are ANDed; avoid long sentences. Use OR for synonyms and broaden zero-hit queries within budget."""
            return ledger.search(query, limit, sources, actor)

    def search_citations(paper_id: PaperID, direction: CitationDirection = 'citing',
                         limit: SearchLimit = 5) -> list[dict]:
        """Find works citing, referenced by, or related to a known paper. These candidates require independent reading."""
        require(paper_id)
        return ledger.citations(paper_id, direction, limit, actor)

    def read_paper(paper_id: PaperID) -> dict:
        """Read paper metadata and its abstract. Abstract evidence has no physical page."""
        require(paper_id)
        ledger.hydrate(paper_id, actor)
        result = ledger.paper(paper_id)
        return result | {"spans": evidence_spans(result["abstract"])}

    def fetch_paper_pdf(paper_id: PaperID) -> dict:
        """Retrieve and parse the open PDF for this paper, or reuse validated cached bytes."""
        require(paper_id)
        return ledger.fetch(paper_id, actor)

    def get_paper_outline(paper_id: PaperID) -> dict:
        """List recognized sections and their physical PDF pages."""
        require(paper_id)
        return ledger.outline(paper_id)

    def search_paper_chunks(paper_id: PaperID, query: Query, section: str | None = None,
                            top_k: Annotated[int, Field(ge=1, le=5)] = 5) -> list[dict]:
        """Find relevant chunk locations and previews. Use read_paper_chunk before registering spans."""
        require(paper_id)
        return ledger.find_chunks(paper_id, query, section, top_k)

    def search_comparison_evidence(paper_id: PaperID,
                                   queries: Annotated[list[ComparisonQuery], Field(min_length=2, max_length=4)],
                                   top_k: Annotated[int, Field(ge=1, le=5)] = 3) -> list[dict]:
        """Run one search per experimental condition within a paper. Returns independent ranked lists."""
        require(paper_id)
        conditions = {item.condition.casefold() for item in queries}
        texts = {item.query.casefold() for item in queries}
        if len(conditions) != len(queries) or len(texts) != len(queries):
            raise ToolExecutionError('COMPARISON_QUERIES', 'Provide a distinct condition and query for each search.')
        return [{'condition': item.condition, 'query': item.query,
                 'hits': ledger.find_chunks(paper_id, item.query, item.section, top_k)} for item in queries]

    def read_adjacent_chunks(paper_id: PaperID, chunk_id: ChunkID,
                             direction: Literal['previous', 'next', 'both'] = 'both') -> list[dict]:
        """Read neighboring chunks of the same paper with their own physical PDF pages and evidence span IDs."""
        require(paper_id)
        return ledger.adjacent_chunks(paper_id, chunk_id, direction)

    def search_paper_visuals(paper_id: PaperID, query: Query, kind: Literal['figure', 'table'] | None = None,
                             limit: SearchLimit = 5) -> list[dict]:
        """Find caption candidates and visual references by printed figure or table label, or caption terms."""
        require(paper_id)
        return ledger.search_visuals(paper_id, query, kind, limit)

    def read_paper_figure(paper_id: PaperID, page_number: Annotated[int, Field(ge=1, le=100)],
                          question: Query, figure_label: Annotated[str, Field(max_length=80)] = '') -> dict:
        """Read a figure on a physical PDF page. Provide its printed label, such as Figure 2, when available."""
        require(paper_id)
        return ledger.read_figure(paper_id, page_number, figure_label.strip(), question)

    def register_figure_evidence(paper_id: PaperID, figure_id: FigureID) -> dict:
        """Register a previously delivered visual observation with its original page and image region."""
        require(paper_id)
        return ledger.register_figure(actor, paper_id, figure_id)

    def read_paper_chunk(paper_id: PaperID, chunk_id: ChunkID) -> dict:
        """Read one exact parsed span. Chunk IDs are scoped to the selected paper."""
        require(paper_id)
        result = ledger.read_chunk(paper_id, chunk_id)
        return result | {"spans": evidence_spans(result["text"])}

    def register_evidence(paper_id: PaperID, quote: Annotated[str, Field(min_length=10, max_length=900)],
                          chunk_id: ChunkID | None = None, offset: Annotated[int, Field(ge=0)] | None = None) -> dict:
        """Register exact verbatim text already read. Omit chunk_id for abstract evidence; offset is relative to the source text shown."""
        require(paper_id)
        return ledger.register(actor, paper_id, chunk_id, quote, offset)

    def register_evidence_span(paper_id: PaperID, span_id: Annotated[str, StringConstraints(pattern=r'^S[0-9]{2,4}$')],
                               chunk_id: ChunkID | None = None) -> dict:
        """Register a span ID returned by read_paper_chunk (or read_paper for abstracts). Copies exact source text automatically; prefer this over retyping quotes."""
        require(paper_id)
        return ledger.register_span(actor, paper_id, chunk_id, span_id)

    def scoped_evidence(evidence_id):
        if evidence_scope is not None and evidence_id not in evidence_scope:
            raise ToolExecutionError('EVIDENCE_SCOPE_DENIED', 'This evidence was not assigned to the current reviewer')
        record = ledger.require_evidence(evidence_id)
        require(record['paper_id'])
        return record

    def inspect_figure_evidence(evidence_id: EvidenceID, question: Query) -> dict:
        """Ask the vision model to re-check the original image behind an assigned figure evidence record."""
        return ledger.inspect_figure(scoped_evidence(evidence_id), question)

    def read_evidence(evidence_id: EvidenceID) -> dict:
        """Read the verified source or visual observation. The parent must read each cited evidence ID."""
        record = scoped_evidence(evidence_id)
        ledger.budget.use('chunk_reads')
        return record.copy()

    def read_paper_table(paper_id: PaperID, page_number: Annotated[int, Field(ge=1, le=100)],
                         table_number: Annotated[int, Field(ge=1, le=12)] = 1,
                         row_start: Annotated[int, Field(ge=1, le=100)] = 1,
                         row_count: Annotated[int, Field(ge=1, le=12)] = 8,
                         row_query: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] = '') -> dict:
        """Read tables on a physical PDF page. See available_tables, then pick one table. Filter by a model name using row_query. row_start paginates matching data rows. Headers and cell columns are in order, indexed from 1. Use the returned row number to register a cell."""
        require(paper_id)
        return ledger.read_table(paper_id, page_number, table_number, row_start, row_count, row_query)

    def register_table_evidence(paper_id: PaperID, page_number: Annotated[int, Field(ge=1, le=100)],
                                table_number: Annotated[int, Field(ge=1, le=12)],
                                row: Annotated[int, Field(ge=1, le=100)],
                                column: Annotated[int, Field(ge=2, le=25)]) -> dict:
        """Register an already delivered table cell with its model row, column headings, page and original table location. Use the one-based row and column shown by read_paper_table."""
        require(paper_id)
        return ledger.register_table(actor, paper_id, page_number, table_number, row, column)

    functions = (search_papers, read_paper, fetch_paper_pdf, get_paper_outline, search_paper_chunks,
                 read_paper_chunk, register_evidence, register_evidence_span, read_evidence)
    if not ledger.providers:
        functions = functions[1:]
    if ledger.uses_openalex_mcp:
        functions += (search_citations,)
    if ledger.structured_retrieval:
        functions += (search_comparison_evidence, read_adjacent_chunks)
    if ledger.tables_enabled or ledger.figures_enabled:
        functions += (search_paper_visuals,)
    if ledger.tables_enabled:
        functions += (read_paper_table, register_table_evidence)
    if ledger.figures_enabled:
        functions += (read_paper_figure, register_figure_evidence, inspect_figure_evidence)
    for fn in functions:
        if allowed is None or fn.__name__ in allowed:
            registry.tool(fn)
    return registry
