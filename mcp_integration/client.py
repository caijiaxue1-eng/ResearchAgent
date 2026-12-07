"""Connect a single subprocess with the MCP Python SDK."""
from contextlib import asynccontextmanager
from datetime import timedelta

from tools.registry import ToolExecutionError


@asynccontextmanager
async def _open_session(config):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=config.command, args=config.args, cwd=config.cwd, env=config.env)
    timeout = timedelta(seconds=config.timeout_seconds)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timeout) as session:
            await session.initialize()
            yield session


async def _discover(session, timeout):
    from anyio import fail_after

    tools = {}
    cursor = None
    seen_cursors = set()
    with fail_after(timeout):
        while True:
            page = await session.list_tools(cursor=cursor)
            for tool in page.tools:
                if tool.name in tools:
                    raise ValueError(f'MCP server advertised duplicate tool: {tool.name}')
                tools[tool.name] = tool
            cursor = page.nextCursor
            if cursor is None:
                return tools
            if cursor in seen_cursors:
                raise ValueError('MCP server repeated a tool discovery cursor')
            seen_cursors.add(cursor)


class MCPClient:
    def __init__(self, portal, server_name, config=None, *, session_context=None, timeout=30):
        self._portal = portal
        self._server_name = server_name
        self._timeout = config.timeout_seconds if config is not None else timeout
        context = _open_session(config) if session_context is None else session_context
        self._context = portal.wrap_async_context_manager(context)
        self._session = None

    def __enter__(self):
        self._session = self._context.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            return self._context.__exit__(*exc)
        finally:
            self._session = None

    def list_tools(self):
        if self._session is None:
            raise ToolExecutionError('MCP_NOT_CONNECTED', f'MCP server {self._server_name} is closed')
        return self._portal.call(_discover, self._session, self._timeout)

    def call_tool(self, name, arguments):
        if self._session is None:
            raise ToolExecutionError('MCP_NOT_CONNECTED', f'MCP server {self._server_name} is closed')
        try:
            return self._portal.call(self._session.call_tool, name, arguments, timedelta(seconds=self._timeout))
        except Exception as exc:
            raise ToolExecutionError('MCP_REQUEST_FAILED', f'MCP request to {self._server_name} failed or timed out') from exc
