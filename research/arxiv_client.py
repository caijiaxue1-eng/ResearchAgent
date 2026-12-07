"""Bounded, synchronous arXiv Atom API client; no LLM dependency."""
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ENDPOINT = 'https://export.arxiv.org/api/query'
NS = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
MAX_BYTES = 2_000_000
ARXIV_ID = re.compile(r'(?:\d{4}\.\d{4,5}|[A-Za-z][A-Za-z.\-]*/\d{7})(?:v\d+)?')


def parse_feed(raw: bytes) -> list[dict]:
    if len(raw) > MAX_BYTES or b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():
        raise ValueError('Unsupported or oversized Atom feed')
    root = ET.fromstring(raw)
    if root.tag != '{http://www.w3.org/2005/Atom}feed':
        raise ValueError('Expected Atom feed')
    papers = []
    for entry in root.findall('a:entry', NS):
        def txt(key):
            return ' '.join((entry.findtext('a:' + key, '', NS)).split())
        link = urlsplit(txt('id'))
        # arXiv error entries use a different path; do not mistake them for papers.
        if link.hostname not in {'arxiv.org', 'www.arxiv.org', 'export.arxiv.org'} or not link.path.startswith('/abs/'):
            raise ValueError('Unexpected arXiv entry or API error')
        identifier = link.path[len('/abs/'):]
        if not ARXIV_ID.fullmatch(identifier):
            raise ValueError('Invalid arXiv identifier')
        title, abstract = txt('title'), txt('summary')
        if not title or not abstract:
            raise ValueError('Paper missing title or abstract')
        doi = entry.findtext('arxiv:doi', '', NS).strip()
        papers.append({'arxiv_id': identifier, 'title': title,
                       'abstract': abstract[:12000], 'abstract_truncated': len(abstract)>12000,
                       'authors': [' '.join((a.findtext('a:name', '', NS)).split()) for a in entry.findall('a:author', NS)][:50],
                       'published': txt('published'), 'url': 'https://arxiv.org/abs/'+identifier})
        if doi:
            papers[-1]['doi'] = doi
    return papers


class ArxivClient:
    source = 'arxiv'

    def __init__(self, timeout=25):
        self.timeout = timeout
        self._last_end = None

    def search(self, query: str, limit: int) -> list[dict]:
        if not query.strip() or not 1 <= limit <= 10:
            raise ValueError('Invalid search query or limit')
        if self._last_end is not None:
            time.sleep(max(0, 3 - (time.monotonic() - self._last_end)))
        url = ENDPOINT + '?' + urlencode({'search_query': query, 'start': 0,
            'max_results': limit, 'sortBy': 'relevance', 'sortOrder': 'descending'})
        request = Request(url, headers={'User-Agent': 'ResearchAgent-Educational/0.1', 'Accept': 'application/atom+xml'})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_BYTES + 1)
            return parse_feed(raw)[:limit]
        finally:
            self._last_end = time.monotonic()
