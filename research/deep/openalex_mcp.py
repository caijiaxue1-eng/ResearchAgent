"""Adapt the official connector's compact MCP results to the research catalog."""
import json
import re
from urllib.parse import urlsplit

from jsonschema.validators import validator_for

from research.arxiv_client import ARXIV_ID
from tools.registry import ToolExecutionError
from .providers import PaperRecord, archive_id_from_url, arxiv_base, normalized_doi


ALLOWED = frozenset({'search_works', 'get_work', 'list_citations'})


class VersionUnconfirmed(ToolExecutionError):
    def __init__(self, exact, candidate):
        super().__init__('PAPER_VERSION_UNCONFIRMED',
                         'OpenAlex could not verify this arXiv edition. Try the base arXiv ID for a fresh search.')
        self.exact = exact
        self.candidate = candidate


def lookup_id(value):
    work = re.fullmatch(r'(?i)(?:openalex:|https://openalex\.org/)?(W[0-9]+)', value)
    if work:
        return work[1].upper()
    arxiv = re.sub(r'(?i)^(?:arxiv:|id:)', '', value)
    if ARXIV_ID.fullmatch(arxiv):
        return 'arxiv:' + arxiv
    archived = archive_id_from_url(value)
    return 'arxiv:' + archived if archived else normalized_doi(value)


def _text(value, limit):
    return value.strip()[:limit] if isinstance(value, str) and value.strip() else None


def _pdf_candidate(raw):
    if raw.get('is_oa') is not True:
        return None
    explicit = _text(raw.get('pdf_url'), 2000)
    if explicit:
        return explicit
    url = _text(raw.get('oa_url'), 2000)
    if url:
        path = urlsplit(url).path.lower().rstrip('/')
        if path.endswith(('.pdf', '/pdf')) or '/pdf/' in path:
            return url
    return None


def mcp_record(raw, *, full=False, exact_version=None):
    ident = _text(raw.get('id'), 100)
    ident = ident.rsplit('/', 1)[-1] if ident else None
    title = _text(raw.get('title'), 1000)
    if not ident or not re.fullmatch(r'W[0-9]+', ident) or not title:
        return None
    if raw.get('is_retracted') or raw.get('is_pulled'):
        return None
    doi = normalized_doi(_text(raw.get('doi'), 240))
    location, oa_url = (_text(raw.get(key), 2000) for key in ('landing_page_url', 'oa_url'))
    try:
        pdf = _pdf_candidate(raw)
    except ValueError:
        pdf = None
    arxiv_doi = (doi or '').removeprefix('10.48550/arxiv.') if (doi or '').startswith('10.48550/arxiv.') else ''
    linked = [archive_id_from_url(url) for url in (location, pdf, oa_url)]
    origin = archive_id_from_url(location) or (next((value for value in linked if value), None) if not doi else None)
    arxiv_id = arxiv_doi if ARXIV_ID.fullmatch(arxiv_doi) else (origin if not doi else None)
    if arxiv_id:
        base = arxiv_base(arxiv_id)
        matched = [item for item in linked if item and arxiv_base(item) == base]
        pinned = {item for item in matched if item != base}
        if exact_version and (arxiv_base(exact_version) != base or pinned != {exact_version}):
            raise ToolExecutionError('PAPER_VERSION_UNCONFIRMED',
                                     'OpenAlex could not verify this exact arXiv version. Try the base arXiv ID for a fresh search.')
        arxiv_id = exact_version or base
        version_id = 'arxiv:' + arxiv_id
        work_id = 'arxiv:' + base
        landing = 'https://arxiv.org/abs/' + arxiv_id
        actual = archive_id_from_url(pdf)
        if exact_version:
            pdf = 'https://arxiv.org/pdf/' + exact_version if raw.get('is_oa') is True else None
        elif not actual or arxiv_base(actual) != base:
            pdf = 'https://arxiv.org/pdf/' + (matched[0] if matched else base) if raw.get('is_oa') is True else None
    else:
        if exact_version:
            raise ToolExecutionError('PAPER_VERSION_UNCONFIRMED', 'OpenAlex did not return the exact arXiv edition')
        # A repository preprint does not document results for a publisher DOI.
        if archive_id_from_url(pdf) or archive_id_from_url(oa_url):
            pdf = None
        work_id = version_id = 'doi:' + doi if doi else 'openalex:' + ident
        landing = 'https://doi.org/' + doi if doi else 'https://openalex.org/' + ident
    raw_authors = raw.get('authors') or []
    authors = [_text(item.get('name') if isinstance(item, dict) else item, 160)
               for item in raw_authors[:50]] if isinstance(raw_authors, list) else []
    abstract = _text(raw.get('abstract'), 12000)
    year = raw.get('year')
    return PaperRecord(
        work_id=work_id, version_id=version_id, title=title,
        authors=[item for item in authors if item and not re.fullmatch(r'\+\d+ more', item)],
        abstract=abstract if full and not exact_version else None,
        abstract_preview=None if full else _text(abstract, 500),
        published=_text(raw.get('publication_date'), 10) or (str(year) if type(year) is int else ''),
        arxiv_id=arxiv_id, doi=doi, openalex_id=ident, landing_url=landing, pdf_url=pdf,
        venue=_text(raw.get('venue'), 200), license=_text(raw.get('license'), 100),
        sources=['openalex-mcp'], metadata_complete=full,
    )


class OpenAlexMcpProvider:
    source = 'openalex-mcp'

    def __init__(self, connect):
        self._connect = connect
        self.client = None
        self.schemas = {}
        self.last_search = {}
        self._connection_failed = False

    def discover(self):
        if self._connection_failed:
            raise ToolExecutionError('OPENALEX_CONNECTION', 'OpenAlex MCP is unavailable. Run --probe-openalex-tools to reconnect.')
        if self.client is None:
            try:
                client = self._connect()
                tools = client.list_tools()
                self.schemas = {name: tools[name].inputSchema for name in sorted(ALLOWED & tools.keys())}
                if not {'search_works', 'get_work'} <= self.schemas.keys():
                    raise ValueError('Search and work lookup must be advertised')
                self.client = client
            except Exception as exc:
                self._connection_failed = True
                raise ToolExecutionError('OPENALEX_CONNECTION',
                                         'OpenAlex MCP discovery failed. Check OAuth consent and network access.') from exc
        return self.schemas

    def _call(self, name, args):
        schema = self.discover().get(name)
        if schema is None:
            raise ToolExecutionError('OPENALEX_TOOL_UNAVAILABLE', f'OpenAlex MCP did not advertise {name}')
        cls = validator_for(schema)
        cls.check_schema(schema)
        from referencing import Registry

        if not cls(schema, registry=Registry()).is_valid(args):
            raise ToolExecutionError('OPENALEX_SCHEMA', f'Arguments do not match the discovered {name} schema')
        reply = self.client.call_tool(name, args)
        if reply.isError:
            details = ' '.join(block.text[:1000] for block in reply.content if block.type == 'text').lower()
            if '404' in details or 'not found' in details:
                raise ToolExecutionError('OPENALEX_WORK_NOT_FOUND', 'OpenAlex did not find that work')
            if any(item in details for item in ('429', 'quota', 'budget exhausted', 'rate limit', 'insufficient credits')):
                raise ToolExecutionError('OPENALEX_QUOTA', 'OpenAlex reported an exhausted budget or rate limit')
            raise ToolExecutionError('OPENALEX_TOOL_ERROR', f'OpenAlex could not complete {name}')
        payload = reply.structuredContent
        if payload is None:
            parts = [block.text for block in reply.content if block.type == 'text']
            try:
                payload = json.loads(parts[0]) if len(parts) == 1 else None
            except ValueError:
                payload = None
        if not isinstance(payload, dict):
            raise ToolExecutionError('OPENALEX_RESULT', 'OpenAlex MCP returned malformed work data')
        return payload

    def get_paper(self, stable_id):
        ident = lookup_id(stable_id)
        if not ident:
            return None
        try:
            raw = self._call('get_work', {'id': ident})
        except ToolExecutionError as exc:
            if exc.code == 'OPENALEX_WORK_NOT_FOUND':
                return None
            raise
        exact = ident[6:] if ident.startswith('arxiv:') and re.search(r'v[0-9]+$', ident) else None
        try:
            item = mcp_record(raw, full=True, exact_version=exact)
        except ToolExecutionError as exc:
            if exact and exc.code == 'PAPER_VERSION_UNCONFIRMED':
                candidate = mcp_record(raw, full=True)
                if candidate and candidate.arxiv_id == arxiv_base(exact):
                    raise VersionUnconfirmed(exact, candidate) from exc
            raise
        if item is None and (raw.get('is_retracted') or raw.get('is_pulled')):
            raise ToolExecutionError('OPENALEX_WORK_WITHDRAWN', 'This work was retracted, withdrawn or removed')
        if item is None:
            raise ToolExecutionError('OPENALEX_RESULT', 'OpenAlex returned an incomplete work record')
        if ident.startswith('arxiv:') and (not item.arxiv_id or arxiv_base(ident[6:]) != arxiv_base(item.arxiv_id)):
            raise ToolExecutionError('PAPER_VERSION_UNCONFIRMED', 'OpenAlex did not confirm the requested arXiv work')
        if normalized_doi(ident) and item.doi != normalized_doi(ident):
            raise ToolExecutionError('OPENALEX_ID_MISMATCH', 'OpenAlex returned a work with a different DOI')
        return item

    def _results(self, payload, limit):
        self.last_search = {key: payload[key][:2000] if isinstance(payload[key], str) else payload[key]
                            for key in ('oql', 'canonical_oql', 'reproduce_url', 'total_results', 'returned')
                            if key in payload and type(payload[key]) in (str, int)}
        rows = payload.get('results', [] if payload.get('returned') == 0 or payload.get('total_results') == 0 else None)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ToolExecutionError('OPENALEX_RESULT', 'OpenAlex MCP did not return a list of works')
        return [item for raw in rows[:limit] if (item := mcp_record(raw))]

    def search(self, query, limit, *, mode='keyword', filters=None):
        self.last_search = {}
        if lookup_id(query) or query.lower().startswith(('arxiv:', 'doi:', 'id:', 'openalex:')):
            if (item := self.get_paper(query)) is not None:
                return [item]
            return []
        return self._results(self._call('search_works', {'query': query, 'mode': mode, 'limit': limit} | (filters or {})), limit)

    def citations(self, paper, direction, limit):
        self.last_search = {}
        ident = paper.openalex_id or paper.doi
        if ident is None:
            raise ToolExecutionError('OPENALEX_ID_REQUIRED', 'Find this paper in OpenAlex before tracing citations')
        return self._results(self._call('list_citations', {'work_id': ident, 'direction': direction, 'limit': limit}), limit)
