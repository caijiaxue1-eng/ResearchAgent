"""Acquire text-layer papers, cache verified PDF bytes, and retrieve exact spans."""
import ipaddress
import json
import os
import re
import socket
import ssl
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urljoin, urlsplit

import httpx
from retrieval import RetrievalDocument, Retriever
from retrieval.lexical import tokenize
from tools.registry import ToolExecutionError

MIB = 1024**2
PDF_MAX = 25 * MIB
TRUSTED_HOSTS = frozenset({'arxiv.org', 'export.arxiv.org', 'aclanthology.org', 'openreview.net',
                           'pmc.ncbi.nlm.nih.gov', 'www.ebi.ac.uk', 'europepmc.org',
                           'proceedings.mlr.press', 'papers.nips.cc', 'proceedings.neurips.cc',
                           'www.mdpi.com', 'downloads.hindawi.com', 'www.nature.com'})

HEADINGS = {
    'abstract': 'abstract', 'introduction': 'introduction', 'background': 'background',
    'related work': 'related work', 'method': 'methods', 'methods': 'methods',
    'methodology': 'methods', 'experimental setup': 'experiments', 'experiments': 'experiments',
    'evaluation': 'experiments', 'results': 'results', 'discussion': 'discussion',
    'limitations': 'limitations', 'conclusion': 'conclusion', 'conclusions': 'conclusion',
    'references': 'references', 'appendix': 'appendix',
}


def digest(data):
    return sha256(data if isinstance(data, bytes) else data.encode('utf-8')).hexdigest()


def serialized(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _blocked():
    return ToolExecutionError('PDF_URL_DENIED', 'PDF links must use HTTPS on a supported public academic host')


def validate_pdf_url(url, resolver=socket.getaddrinfo):
    try:
        part = urlsplit(url)
        if (part.scheme != 'https' or part.hostname not in TRUSTED_HOSTS or part.username is not None
                or part.password is not None or part.port not in (None, 443) or '\\' in url
                or any(ord(c) < 33 or ord(c) == 127 for c in url)):
            raise _blocked()
        if resolver is not None:
            addresses = resolver(part.hostname, 443, type=socket.SOCK_STREAM)
            if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global
                                    or ipaddress.ip_address(item[4][0]).is_multicast for item in addresses):
                raise _blocked()
    except ValueError as exc:
        raise _blocked() from exc
    except OSError as exc:
        raise ToolExecutionError('PDF_DNS', 'PDF host could not be resolved. If you use a proxy, set RESEARCH_PDF_PROXY.') from exc


def check_pdf(data):
    if not data.startswith(b'%PDF-'):
        raise ToolExecutionError('PDF_FORMAT', 'Downloaded content does not have a PDF header')
    if len(data) > PDF_MAX:
        raise ToolExecutionError('PDF_SIZE', 'PDF exceeds the 25 MiB file limit')


class PDFDownloader:
    def __init__(self, http, *, resolver=socket.getaddrinfo):
        self.http, self.resolver = http, resolver

    def download(self, paper, budget):
        url = paper.pdf_url
        if not url:
            raise ToolExecutionError('PDF_UNAVAILABLE', 'No supported open-access PDF location for this version')
        deadline = monotonic() + 60
        for attempt in range(2):
            try:
                return self._fetch(url, budget, deadline, first_attempt=attempt == 0)
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                if attempt == 1 or monotonic() >= deadline:
                    raise ToolExecutionError('PDF_NETWORK', 'PDF download timed out or could not connect') from exc
            except httpx.HTTPError as exc:
                raise ToolExecutionError('PDF_NETWORK', 'PDF download returned a transport error') from exc

    def _fetch(self, url, budget, deadline, *, first_attempt):
        for hop in range(4):
            if monotonic() >= deadline:
                raise ToolExecutionError('PDF_NETWORK', 'PDF download reached its time limit')
            validate_pdf_url(url, self.resolver)
            if first_attempt and hop == 0:
                budget.use('pdf_downloads')
            with self.http.stream('GET', url, headers={'Accept': 'application/pdf', 'Accept-Encoding': 'identity'},
                                  follow_redirects=False) as response:
                if response.is_redirect and 'location' in response.headers:
                    url = urljoin(url, response.headers['location'])
                    continue
                if response.status_code != 200:
                    raise ToolExecutionError('PDF_HTTP', f'PDF host returned HTTP {response.status_code}')
                length = response.headers.get('content-length', '')
                if length.isascii() and length.isdecimal() and (
                    len(length) > 10 or int(length) > min(PDF_MAX, budget.remaining('download_bytes'))
                ):
                    raise ToolExecutionError('PDF_SIZE', 'PDF exceeds the file or run byte limit')
                if response.headers.get('content-encoding', 'identity').lower() != 'identity':
                    raise ToolExecutionError('PDF_FORMAT', 'Unsupported PDF response encoding')
                data = bytearray()
                for block in response.iter_raw():
                    budget.use('download_bytes', len(block))
                    if len(data) + len(block) > PDF_MAX:
                        raise ToolExecutionError('PDF_SIZE', 'PDF exceeds the 25 MiB file limit')
                    if monotonic() >= deadline:
                        raise ToolExecutionError('PDF_NETWORK', 'PDF download reached its time limit')
                    data.extend(block)
                raw = bytes(data)
                check_pdf(raw)
                return raw, url
        raise ToolExecutionError('PDF_REDIRECT', 'PDF host exceeded the redirect limit')


@contextmanager
def open_pdf_downloader(proxy_url=None):
    proxy = None
    if proxy_url:
        try:
            proxy = httpx.Proxy(proxy_url)
            if not proxy.url.host or proxy.url.path != '/' or proxy.url.query or proxy.url.fragment:
                raise ValueError('Expected a proxy endpoint URL')
        except (ValueError, httpx.InvalidURL):
            raise ValueError('Set RESEARCH_PDF_PROXY to a valid HTTP, HTTPS, or SOCKS5 proxy URL.') from None
    cafile, capath = os.getenv('SSL_CERT_FILE'), os.getenv('SSL_CERT_DIR')
    verify = ssl.create_default_context(cafile=cafile or None, capath=capath or None) if cafile or capath else True
    with httpx.Client(timeout=httpx.Timeout(60, connect=15), proxy=proxy, verify=verify,
                      trust_env=False, follow_redirects=False) as http:
        # An explicit proxy handles DNS for every hop. Each destination still requires an approved HTTPS origin.
        yield PDFDownloader(http, resolver=None if proxy else socket.getaddrinfo)


def parser_version():
    try:
        return 'pypdf-' + version('pypdf') + '-text-v1'
    except PackageNotFoundError as exc:
        raise ValueError('Install requirements-research.txt to enable PDF parsing') from exc


def parse_pdf(data, page_limit):
    if page_limit < 1:
        raise ToolExecutionError('PDF_PAGES', 'The task has exhausted its PDF page budget')
    with TemporaryDirectory() as folder:
        source, result = Path(folder) / 'source.pdf', Path(folder) / 'pages.json'
        source.write_bytes(data)
        try:
            completed = subprocess.run([sys.executable, '-m', 'research.deep.parse_pdf', str(source), str(result),
                                        str(min(100, page_limit))], cwd=Path(__file__).resolve().parents[2],
                                       timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise ToolExecutionError('PDF_PARSE_TIMEOUT', 'PDF parser reached its time limit') from exc
        if completed.returncode or not result.is_file():
            raise ToolExecutionError('PDF_PARSE_FAILED', 'PDF parser could not finish')
        payload = json.loads(result.read_text(encoding='utf-8'))
        if 'error' in payload:
            raise ToolExecutionError('PDF_PARSE_FAILED', payload['error'])
        return payload['pages']


def make_chunks(pages, *, max_chars=1800, overlap=240):
    chunks, section = [], None
    for page, text in enumerate(pages, 1):
        marks = [(0, section)]
        for line in re.finditer(r'(?m)^\s*(?:\d+(?:\.\d+)*\.?\s+)?([A-Za-z ]{3,32})\s*$', text):
            heading = HEADINGS.get(line[1].strip().casefold())
            if heading:
                marks.append((line.start(), heading))
                section = heading
        for index, (start, heading) in enumerate(marks):
            stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
            while start < stop:
                while start < stop and text[start].isspace():
                    start += 1
                if start == stop:
                    break
                end = min(start + max_chars, stop)
                if end < stop:
                    boundary = max(text.rfind('\n', start + max_chars // 2, end),
                                   text.rfind(' ', start + max_chars // 2, end))
                    if boundary > start:
                        end = boundary
                span = text[start:end].rstrip()
                chunks.append({'chunk_id': f'C{len(chunks) + 1:03d}', 'page_number': page, 'section': heading,
                               'start_offset': start, 'end_offset': start + len(span), 'text': span,
                               'content_hash': digest(span)})
                if end >= stop:
                    break
                start = max(start + 1, end - overlap)
    return chunks


def retrieve(chunks, query, section, top_k, *, retriever=None, paper_id=None):
    engine = retriever or Retriever()
    documents = (
        RetrievalDocument(chunk['chunk_id'], chunk['text'], 'paper_chunks',
                          {key: value for key, value in chunk.items() if key != 'text'} | {'paper_id': paper_id})
        for chunk in chunks
    )
    results = engine.search(query, 'paper_chunks', documents=documents, required_filters={'paper_id': paper_id},
                            top_k=top_k, filters={'section': section} if section else None)
    terms = set(tokenize(query))
    hits = []
    for result in results:
        text = result.document.text
        preview = next((line for line in text.splitlines() if terms.intersection(tokenize(line))), text)
        location = {key: value for key, value in result.document.metadata.items() if key != 'paper_id'}
        hits.append(location | {'preview': preview[:240], 'score': round(result.score, 4)})
    return hits


class DocumentStore:
    def __init__(self, db, root, dataset):
        self.db, self.root, self.dataset = Path(db).resolve(), Path(root).resolve(), dataset

    def _connect(self, write=False):
        if write:
            self.db.parent.mkdir(parents=True, exist_ok=True)
        target = str(self.db) if write else self.db.as_uri() + '?mode=ro'
        connection = sqlite3.connect(target, uri=not write)
        try:
            connection.row_factory = sqlite3.Row
            if write:
                connection.execute('BEGIN IMMEDIATE')
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if write and not tables:
                connection.execute('CREATE TABLE document_meta (dataset TEXT NOT NULL)')
                connection.execute('INSERT INTO document_meta VALUES (?)', (self.dataset,))
                connection.execute('''CREATE TABLE documents (
                    document_id TEXT PRIMARY KEY, pdf_hash TEXT NOT NULL, parser TEXT NOT NULL,
                    pages TEXT NOT NULL, text_hash TEXT NOT NULL, size_bytes INTEGER NOT NULL)''')
                connection.execute('''CREATE TABLE document_versions (
                    version_id TEXT NOT NULL, input_url TEXT NOT NULL, source_url TEXT NOT NULL, license TEXT,
                    document_id TEXT NOT NULL REFERENCES documents(document_id),
                    PRIMARY KEY(version_id, input_url, document_id))''')
            if 'document_meta' not in tables and not (write and not tables):
                raise ValueError('Selected SQLite file is not a document index')
            if connection.execute('SELECT dataset FROM document_meta').fetchone()[0] != self.dataset:
                raise ValueError('Document index dataset mismatch')
            return connection
        except Exception:
            connection.close()
            raise

    def _pdf(self, pdf_hash):
        if not re.fullmatch(r'[0-9a-f]{64}', pdf_hash):
            raise ValueError('Invalid cached PDF hash')
        return self.root / self.dataset / 'pdf' / (pdf_hash + '.pdf')

    def _decode(self, row):
        metadata = {key: row[key] for key in row.keys() if key != 'pages'}
        path = self._pdf(row['pdf_hash'])
        if not path.is_file() or path.stat().st_size != row['size_bytes'] or row['size_bytes'] > PDF_MAX:
            raise ValueError('Cached PDF is missing or has a different size')
        if digest(path.read_bytes()) != row['pdf_hash']:
            raise ValueError('Cached PDF failed hash verification')
        if digest(row['pages']) != row['text_hash'] or row['document_id'] != self._id(row['pdf_hash'], row['parser'], row['text_hash']):
            raise ValueError('Cached parsed text failed integrity verification')
        pages = json.loads(row['pages'])
        return metadata | {'page_count': len(pages)}, pages

    def read_pdf(self, reference):
        if reference['size_bytes'] > PDF_MAX:
            raise ValueError('Cached PDF exceeds the size limit')
        path = self._pdf(reference['pdf_hash'])
        if path.stat().st_size != reference['size_bytes']:
            raise ValueError('Cached PDF has a different size')
        raw = path.read_bytes()
        if digest(raw) != reference['pdf_hash']:
            raise ValueError('Cached PDF failed hash verification')
        return raw

    @staticmethod
    def _id(pdf_hash, parser, text_hash):
        return 'doc-' + digest(serialized([pdf_hash, parser, text_hash]))

    def cached(self, paper, parser):
        if not self.db.is_file():
            return None
        with closing(self._connect()) as db:
            row = db.execute('''SELECT * FROM document_versions JOIN documents USING (document_id)
                WHERE version_id=? AND input_url=? AND parser=? ORDER BY document_versions.rowid DESC LIMIT 1''',
                             (paper.version_id, paper.pdf_url or '', parser)).fetchone()
            if row:
                try:
                    return self._decode(row)
                except ValueError:
                    return None
        return None

    def load(self, reference):
        with closing(self._connect()) as db:
            row = db.execute('''SELECT * FROM document_versions JOIN documents USING (document_id)
                WHERE version_id=? AND input_url=? AND document_id=?''',
                             (reference['version_id'], reference['input_url'], reference['document_id'])).fetchone()
            if row is None:
                raise ValueError('Cannot restore the pinned document version')
            metadata, pages = self._decode(row)
            if metadata != reference:
                raise ValueError('Pinned document metadata changed')
            return metadata, pages

    def save(self, paper, raw, pages, parser, url):
        check_pdf(raw)
        pdf_hash = digest(raw)
        text = serialized(pages)
        text_hash = digest(text)
        doc_id = self._id(pdf_hash, parser, text_hash)
        path = self._pdf(pdf_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.stat().st_size != len(raw) or digest(path.read_bytes()) != pdf_hash:
            with TemporaryDirectory(dir=path.parent) as directory:
                tmp = Path(directory) / 'paper.pdf'
                tmp.write_bytes(raw)
                tmp.replace(path)
        with closing(self._connect(write=True)) as db, db:
            db.execute('INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?)',
                       (doc_id, pdf_hash, parser, text, text_hash, len(raw)))
            db.execute('INSERT OR IGNORE INTO document_versions VALUES (?,?,?,?,?)',
                       (paper.version_id, paper.pdf_url or '', url, paper.license, doc_id))
            row = db.execute('''SELECT * FROM document_versions JOIN documents USING (document_id)
                WHERE version_id=? AND input_url=? AND document_id=?''',
                             (paper.version_id, paper.pdf_url or '', doc_id)).fetchone()
        return self._decode(row)

    def list(self):
        if not self.db.is_file():
            return []
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute('''SELECT version_id, document_id, source_url, license, parser,
                pdf_hash, size_bytes FROM document_versions JOIN documents USING(document_id)
                ORDER BY version_id, document_id''')]
