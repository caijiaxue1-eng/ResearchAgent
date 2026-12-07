"""Call the arXiv MCP search tool through a run-scoped stdio session."""
import json
import os
import sys
from contextlib import contextmanager
from importlib.util import find_spec
from tempfile import TemporaryDirectory

from mcp_integration.config import ServerConfig
from mcp_integration.manager import MCPManager
from tools.registry import ToolExecutionError
from .arxiv_client import ARXIV_ID

SEARCH_TOOL = 'search_papers'
ARXIV_MCP_SOURCE = 'arxiv-mcp'
SEARCH_PARAMETERS = {'query', 'max_results', 'abstract_mode'}
MAX_JSON_CHARS = 500_000
NETWORK_ENV = ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy',
               'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE')


def _decode_search(result):
    if result.isError:
        raise ToolExecutionError('MCP_TOOL_ERROR', 'The arXiv MCP search tool returned an error')
    data = result.structuredContent
    if data is None:
        try:
            block, = result.content
            if block.type != 'text' or len(block.text) > MAX_JSON_CHARS:
                raise ValueError('Expected one bounded JSON text block')
            data = json.loads(block.text)
        except (ValueError, RecursionError) as exc:
            raise ToolExecutionError('MCP_BAD_RESULT', 'The arXiv MCP search response is malformed') from exc
    if isinstance(data, dict) and data.get('status') == 'rate_limited':
        raise ToolExecutionError('MCP_RATE_LIMITED', 'arXiv is rate limiting searches. Wait before retrying.')
    if isinstance(data, dict) and data.get('status') == 'error':
        raise ToolExecutionError('MCP_TOOL_ERROR', 'The arXiv MCP server could not complete the search')
    if not isinstance(data, dict) or not isinstance(data.get('papers'), list):
        raise ToolExecutionError('MCP_BAD_RESULT', 'The arXiv MCP response has no paper list')
    if data.get('abstract_mode', 'full') != 'full':
        raise ToolExecutionError('MCP_BAD_RESULT', 'The arXiv MCP search response does not contain full abstracts')
    return data['papers']


def _paper_record(paper):
    if not isinstance(paper, dict):
        raise ToolExecutionError('MCP_BAD_RESULT', 'An arXiv MCP paper record was malformed')
    ident = paper.get('versioned_id') or paper.get('id')
    title = paper.get('title')
    abstract = paper.get('abstract')
    if (not isinstance(ident, str) or not ARXIV_ID.fullmatch(ident)
            or not isinstance(title, str) or not title.strip()
            or not isinstance(abstract, str) or not abstract.strip()):
        raise ToolExecutionError('MCP_BAD_RESULT', 'An arXiv MCP search result lacked a valid ID, title, or abstract')
    text = ' '.join(abstract.split())
    authors = paper.get('authors')
    published = paper.get('published')
    record = {
        'arxiv_id': ident, 'title': ' '.join(title.split())[:1000],
        'abstract': text[:12000], 'abstract_truncated': len(text) > 12000,
        'authors': [author[:300] for author in authors[:50] if isinstance(author, str)] if isinstance(authors, list) else [],
        'published': published[:40] if isinstance(published, str) else '',
        'url': f'https://arxiv.org/abs/{ident}',
    }
    if isinstance(paper.get('doi'), str):
        record['doi'] = paper['doi']
    return record


class ArxivMcpClient:
    source = ARXIV_MCP_SOURCE

    def __init__(self, manager, search_tool):
        self._manager = manager
        self.search_tool = search_tool

    def search(self, query, limit):
        if not query.strip() or not 1 <= limit <= 10:
            raise ValueError('Invalid search query or limit')
        # Keep the model-facing query/limit contract and fetch full abstracts once.
        arguments = {'query': query, 'max_results': limit, 'abstract_mode': 'full'}
        result = self._manager.call_discovered_tool('arxiv', SEARCH_TOOL, arguments)
        return [_paper_record(paper) for paper in _decode_search(result)[:limit]]


@contextmanager
def open_arxiv_mcp():
    if find_spec('mcp') is None or find_spec('arxiv_mcp_server') is None:
        raise RuntimeError('Install MCP support using python -m pip install -r requirements-mcp.txt (Python 3.11+)')
    with TemporaryDirectory(prefix='researchagent-arxiv-') as directory:
        config = ServerConfig(
            command=sys.executable,
            args=['-m', 'arxiv_mcp_server', '--storage-path', directory],
            cwd=directory,
            env={name: os.environ[name] for name in NETWORK_ENV if name in os.environ},
            tools=[],
        )
        with MCPManager({'arxiv': config}) as manager:
            search = manager.get_tool('arxiv', SEARCH_TOOL)
            if search is None or not SEARCH_PARAMETERS.issubset(search.inputSchema.get('properties', {})):
                raise ValueError('The server did not advertise the expected arXiv search schema')
            yield ArxivMcpClient(manager, search)
