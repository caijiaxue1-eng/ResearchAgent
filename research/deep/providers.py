"""Normalize academic metadata and preserve distinct paper versions."""
import os
import re
from contextlib import ExitStack, contextmanager
from typing import Protocol
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict

from research.arxiv_client import ARXIV_ID, ArxivClient
from research.arxiv_mcp import ARXIV_MCP_SOURCE, open_arxiv_mcp
from tools.registry import ToolExecutionError

ARXIV_HOSTS = {'arxiv.org', 'export.arxiv.org'}


class PaperRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')

    work_id: str
    version_id: str
    title: str
    authors: list[str]
    abstract: str | None = None
    published: str = ''
    arxiv_id: str | None = None
    doi: str | None = None
    openalex_id: str | None = None
    landing_url: str | None = None
    pdf_url: str | None = None
    venue: str | None = None
    license: str | None = None
    sources: list[str]
    abstract_preview: str | None = None
    metadata_complete: bool = True
    cached_version_only: bool = False


class PaperProvider(Protocol):
    source: str

    def search(self, query: str, limit: int) -> list[PaperRecord]: ...
    def get_paper(self, stable_id: str) -> PaperRecord | None: ...


def normalized_doi(value):
    doi = re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', unquote(value or '').strip(), flags=re.I).lower()
    return doi if re.fullmatch(r'10\.\d{4,9}/[^\s<>"?#]+', doi) and len(doi) <= 160 else None


def arxiv_base(ident):
    return re.sub(r'v[0-9]+$', '', ident)


def archive_id_from_url(url):
    try:
        parsed = urlsplit(url or '')
    except ValueError:
        return None
    if parsed.hostname not in ARXIV_HOSTS:
        return None
    ident = re.sub(r'^(?:/abs/|/pdf/)', '', parsed.path).removesuffix('.pdf')
    return ident if ARXIV_ID.fullmatch(ident) else None


def arxiv_lookup_id(query):
    candidate = re.sub(r'^(?:arxiv:|id:)\s*', '', query.strip(), flags=re.I)
    if ARXIV_ID.fullmatch(candidate):
        return candidate
    doi_id = (normalized_doi(candidate) or '').removeprefix('10.48550/arxiv.')
    return doi_id if ARXIV_ID.fullmatch(doi_id) else archive_id_from_url(candidate)


def _arxiv_query(query):
    if ident := arxiv_lookup_id(query):
        return 'id:' + ident
    if re.search(r'\b(?:all|ti|au|abs|id|cat|co|jr|rn):|\b(?:AND|OR|ANDNOT)\b', query):
        return query
    terms = re.findall(r'"([^"]+)"|([^\s"]+)', query)
    return ' AND '.join(f'all:"{phrase or word}"' for phrase, word in terms)


class ArxivProvider:
    def __init__(self, client, *, source='arxiv'):
        self.client, self.source = client, source

    def search(self, query, limit):
        requested_id = arxiv_lookup_id(query)
        if not requested_id and (query.lower().startswith(('doi:', 'openalex:')) or normalized_doi(query)):
            return []
        result = []
        effective = _arxiv_query(query)
        self.last_search = {"effective_query": effective}
        for raw in self.client.search(effective, limit):
            ident = raw['arxiv_id']
            if not ARXIV_ID.fullmatch(ident):
                continue
            if requested_id and requested_id not in (ident, arxiv_base(ident)):
                continue
            doi = normalized_doi(raw.get('doi'))
            base = arxiv_base(ident)
            work_id = 'doi:' + doi if doi and doi != '10.48550/arxiv.' + base.lower() else 'arxiv:' + base
            result.append(PaperRecord(work_id=work_id, version_id='arxiv:' + ident, arxiv_id=ident, doi=doi,
                                      title=raw['title'], authors=raw['authors'], abstract=raw['abstract'],
                                      published=raw['published'], landing_url='https://arxiv.org/abs/' + ident,
                                      pdf_url='https://arxiv.org/pdf/' + ident, sources=[self.source]))
        return result

    def get_paper(self, stable_id):
        return next(iter(self.search(stable_id, 1)), None) if arxiv_lookup_id(stable_id) else None


def _abstract(index):
    if not isinstance(index, dict):
        return None
    terms = [(position, term) for term, positions in index.items() if isinstance(positions, list)
             for position in positions if type(position) is int and 0 <= position < 10000]
    return ' '.join(term for _, term in sorted(terms))[:12000] or None


def openalex_record(raw):
    ident = (raw.get('id') or '').rsplit('/', 1)[-1]
    title = raw.get('title')
    if not re.fullmatch(r'W[0-9]+', ident) or not title:
        return None
    doi = normalized_doi(raw.get('doi'))
    primary = raw.get('primary_location') or {}
    oa = raw.get('best_oa_location') or {}
    sources = ['openalex']
    # A repository copy is a different edition from the publisher version.
    if (oa.get('pdf_url') != primary.get('pdf_url')
            and not (oa.get('version') == primary.get('version') == 'publishedVersion')
            and not (doi or '').startswith('10.48550/arxiv.')):
        oa = primary if primary.get('is_oa') else {}
    arxiv_id = None
    if (doi or '').startswith('10.48550/arxiv.'):
        arxiv_id = archive_id_from_url(oa.get('landing_page_url')) or archive_id_from_url(primary.get('landing_page_url'))
        arxiv_id = arxiv_id or doi.split('arxiv.', 1)[1]
        # An unversioned record cannot be silently collapsed into the latest known preprint.
        if not ARXIV_ID.fullmatch(arxiv_id):
            arxiv_id = None
    version_id = 'arxiv:' + arxiv_id if arxiv_id else ('doi:' + doi if doi else 'openalex:' + ident)
    work_id = 'arxiv:' + arxiv_base(arxiv_id) if arxiv_id else version_id
    return PaperRecord(work_id=work_id, version_id=version_id, doi=doi, arxiv_id=arxiv_id, openalex_id=ident,
                       title=title[:1000], authors=[a['author']['display_name'] for a in raw.get('authorships', [])[:50]
                                                   if (a.get('author') or {}).get('display_name')],
                       abstract=_abstract(raw.get('abstract_inverted_index')), published=raw.get('publication_date') or '',
                       landing_url='https://doi.org/' + doi if doi else 'https://openalex.org/' + ident,
                       pdf_url=oa.get('pdf_url') if oa.get('is_oa') else None,
                       license=oa.get('license'), venue=(primary.get('source') or {}).get('display_name'), sources=sources)


class OpenAlexProvider:
    source = 'openalex'

    def __init__(self, client, api_key=None):
        self.client = client
        self.key = api_key if api_key is not None else os.getenv('OPENALEX_API_KEY')

    def _get(self, route, params):
        headers = {'Authorization': 'Bearer ' + self.key} if self.key else {}
        response = self.client.get('https://api.openalex.org/works' + route, params=params, headers=headers)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def get_paper(self, stable_id):
        if stable_id.startswith('openalex:') and re.fullmatch(r'W[0-9]+', stable_id[9:]):
            value = self._get('/' + stable_id[9:], {})
        elif stable_id.startswith('doi:') and normalized_doi(stable_id):
            value = self._get('', {'filter': 'doi:https://doi.org/' + normalized_doi(stable_id), 'per_page': 1})
            value = (value.get('results') or [None])[0] if value else None
        else:
            return None
        return openalex_record(value) if value else None

    def search(self, query, limit):
        if query.startswith(('openalex:', 'doi:')):
            item = self.get_paper(query)
            return [item] if item else []
        if query.startswith(('arxiv:', 'id:')):
            return []
        plain = re.sub(r'\b(?:all|ti|au|abs|cat):|\b(?:ANDNOT|AND|OR)\b', ' ', query).replace('"', '')
        data = self._get('', {'search': ' '.join(plain.split()) or query, 'per_page': limit})
        return [record for raw in (data or {}).get('results', [])[:limit] if (record := openalex_record(raw))]


class PaperCatalog:
    def __init__(self, saved=None):
        self.papers = {ref: PaperRecord.model_validate(record) for ref, record in (saved or {}).items()}
        self.versions = {record.version_id: ref for ref, record in self.papers.items()}

    def add(self, paper):
        ref = self.versions.get(paper.version_id)
        if ref is None:
            ref = f'P{len(self.papers) + 1}'
            self.versions[paper.version_id] = ref
            self.papers[ref] = paper
        else:
            current = self.papers[ref]
            updates = {key: getattr(paper, key) for key in ('abstract', 'authors', 'pdf_url', 'doi', 'openalex_id',
                                                          'venue', 'license') if not getattr(current, key)}
            if updates.get('pdf_url') and current.pdf_url is None:
                updates['license'] = paper.license
            updates['sources'] = sorted(set(current.sources + paper.sources))
            if not current.metadata_complete and paper.metadata_complete:
                for key in ('metadata_complete', 'abstract_preview', 'abstract', 'authors', 'pdf_url', 'license',
                            'published', 'venue', 'cached_version_only'):
                    updates[key] = getattr(paper, key)
            if paper.work_id.startswith('doi:'):
                updates['work_id'] = paper.work_id
            self.papers[ref] = current.model_copy(update=updates)
        if paper.arxiv_id:
            base = arxiv_base(paper.arxiv_id)
            related = {key: item for key, item in self.papers.items()
                       if item.arxiv_id and arxiv_base(item.arxiv_id) == base}
            linked = {item.work_id for item in related.values() if item.work_id.startswith('doi:')}
            work_id = next(iter(linked)) if len(linked) == 1 else 'arxiv:' + base
            for key, item in related.items():
                self.papers[key] = item.model_copy(update={'work_id': work_id})
        return ref

    def manifest(self):
        return {ref: paper.model_dump() for ref, paper in self.papers.items()}

    def require(self, paper_id):
        paper = self.papers.get(paper_id)
        if paper is None:
            raise ToolExecutionError('PAPER_UNKNOWN', 'Search for this paper in the current session first')
        return paper


@contextmanager
def live_providers(sources, backend):
    with ExitStack() as stack:
        providers = {}
        if ARXIV_MCP_SOURCE in sources:
            providers[ARXIV_MCP_SOURCE] = ArxivProvider(stack.enter_context(open_arxiv_mcp()), source=ARXIV_MCP_SOURCE)
        if 'arxiv' in sources:
            arxiv = stack.enter_context(open_arxiv_mcp()) if backend == 'mcp' else ArxivClient()
            providers['arxiv'] = ArxivProvider(arxiv)
        if 'openalex' in sources:
            http = stack.enter_context(httpx.Client(timeout=20, trust_env=False, follow_redirects=False))
            providers['openalex'] = OpenAlexProvider(http)
        if 'openalex-mcp' in sources:
            from mcp_integration.openalex import open_openalex_mcp
            from .openalex_mcp import OpenAlexMcpProvider

            providers['openalex-mcp'] = OpenAlexMcpProvider(lambda: stack.enter_context(open_openalex_mcp()))
        yield providers
