"""Official OpenAlex Streamable HTTP connection with local OAuth consent."""
import json
import os
import sys
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from .client import MCPClient


ORIGIN = 'https://mcp.openalex.org'
ENDPOINT = ORIGIN + '/mcp'
SCOPE = 'openalex:query'


class OAuthCache:
    """SDK token storage in the user's home folder, outside research outputs."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.data = json.loads(self.path.read_text('utf-8')) if self.path.is_file() else {}
        if not isinstance(self.data, dict):
            raise ValueError('Invalid OpenAlex OAuth cache')

    async def get_tokens(self):
        from mcp.shared.auth import OAuthToken

        value = self.data.get('tokens')
        return OAuthToken.model_validate(value) if value is not None else None

    async def set_tokens(self, tokens):
        self._save('tokens', tokens)

    async def get_client_info(self):
        from mcp.shared.auth import OAuthClientInformationFull

        value = self.data.get('client')
        return OAuthClientInformationFull.model_validate(value) if value is not None else None

    async def set_client_info(self, client_info):
        self._save('client', client_info)

    def _save(self, key, value):
        data = self.data | {key: value.model_dump(mode='json', exclude_none=True)}
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        partial = None
        try:
            with NamedTemporaryFile('w', encoding='utf-8', dir=self.path.parent, delete=False) as stream:
                partial = Path(stream.name)
                json.dump(data, stream)
            partial.replace(self.path)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
        self.data = data


class LoopbackConsent:
    def __init__(self, port):
        self.port = port
        self.redirect_uri = f'http://127.0.0.1:{port}/callback'
        self.server = None
        self.result = None

    async def redirect(self, url):
        parsed = urlsplit(url)
        state = parse_qs(parsed.query).get('state', [])
        if f'{parsed.scheme}://{parsed.netloc}' != ORIGIN or len(state) != 1:
            raise ValueError('Unexpected OpenAlex OAuth authorization URL')
        self.close()
        self.result = None
        consent = self

        class Callback(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def setup(self):
                self.request.settimeout(3)
                super().setup()

            def do_GET(self):
                parsed = urlsplit(self.path)
                values = parse_qs(parsed.query)
                actual_state = values.get('state', [''])[0]
                code = values.get('code', [''])[0]
                valid = (parsed.path == '/callback' and actual_state.isascii()
                         and compare_digest(actual_state, state[0])
                         and values.get('iss', [ORIGIN]) == [ORIGIN])
                if valid and (code or 'error' in values):
                    consent.result = (code, actual_state)
                    body = b'Authorization received. Return to ResearchAgent.'
                    status = 200
                else:
                    body, status = b'Invalid callback.', 400
                self.send_response(status)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        try:
            self.server = HTTPServer(('127.0.0.1', self.port), Callback)
        except OSError as exc:
            raise ValueError(f'Cannot open OpenAlex OAuth callback on 127.0.0.1:{self.port}') from exc
        self.server.timeout = 0.3
        print('Open this URL in a browser on this computer to authorize OpenAlex:', file=sys.stderr, flush=True)
        print(url, file=sys.stderr, flush=True)

    async def callback(self):
        from anyio import to_thread

        try:
            return await to_thread.run_sync(self._wait)
        finally:
            self.close()

    def _wait(self):
        end = monotonic() + 240
        while self.result is None and monotonic() < end:
            self.server.handle_request()
        if self.result is None:
            raise TimeoutError('OpenAlex browser authorization timed out')
        if not self.result[0]:
            raise ValueError('OpenAlex authorization was declined')
        return self.result

    def close(self):
        if self.server is not None:
            self.server.server_close()
            self.server = None


@asynccontextmanager
async def remote_session(endpoint, *, auth=None, timeout=30, trust_env=False):
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    # OAuth is performed inside initialize on the first connection.
    async with httpx.AsyncClient(auth=auth, timeout=httpx.Timeout(timeout, connect=10), trust_env=trust_env,
                                 follow_redirects=False) as http:
        async with streamable_http_client(endpoint, http_client=http) as (read, write, _):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=270)) as session:
                await session.initialize()
                yield session


@contextmanager
def open_openalex_mcp():
    try:
        from anyio.from_thread import start_blocking_portal
        from mcp.client.auth import OAuthClientProvider
        from mcp.shared.auth import OAuthClientMetadata
        from pydantic import AnyUrl
    except ImportError as exc:
        raise ValueError('Install requirements-research.txt for OpenAlex MCP') from exc

    path = os.getenv('OPENALEX_MCP_AUTH_FILE') or Path.home() / '.researchagent' / 'openalex-oauth.json'
    cache = OAuthCache(path)
    port = int(os.getenv('OPENALEX_MCP_CALLBACK_PORT', '8769'))
    if not 1024 <= port <= 65535:
        raise ValueError('OPENALEX_MCP_CALLBACK_PORT must be between 1024 and 65535')
    consent = LoopbackConsent(port)
    if cache.data.get('client') and consent.redirect_uri not in (cache.data['client'].get('redirect_uris') or []):
        raise ValueError('OpenAlex OAuth callback port changed. Use its original port or a new OPENALEX_MCP_AUTH_FILE.')
    auth = OAuthClientProvider(
        server_url=ENDPOINT,
        client_metadata=OAuthClientMetadata(client_name='ResearchAgent',
            redirect_uris=[AnyUrl(consent.redirect_uri)], token_endpoint_auth_method='none',
            grant_types=['authorization_code', 'refresh_token'], response_types=['code'], scope=SCOPE),
        storage=cache, redirect_handler=consent.redirect, callback_handler=consent.callback, timeout=260,
    )
    trust_env = os.getenv('OPENALEX_MCP_TRUST_ENV', '').lower() in ('1', 'true', 'yes')
    try:
        with start_blocking_portal() as portal:
            network = remote_session(ENDPOINT, auth=auth, trust_env=trust_env)
            with MCPClient(portal, 'OpenAlex MCP', session_context=network) as client:
                yield client
    finally:
        consent.close()
