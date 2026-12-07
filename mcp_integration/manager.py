"""Own multiple MCP sessions and route tools by their model-facing names."""
from contextlib import ExitStack
from functools import partial
from importlib.util import find_spec

from tools.registry import ToolExecutionError
from .adapter import model_output, to_openai_tool
from .client import MCPClient


class MCPManager:
    def __init__(self, servers):
        self._servers = dict(servers)
        self._stack = None
        self._clients = {}
        self._discovered = {}
        self._routes = {}

    def __enter__(self):
        return self.connect()

    def __exit__(self, *_exc):
        self.close()

    def connect(self):
        if self._stack is not None:
            raise RuntimeError('MCP manager already connected')
        if find_spec('mcp') is None:
            raise RuntimeError('Install MCP support with python -m pip install -r requirements-mcp.txt')
        from anyio.from_thread import start_blocking_portal
        clients = {}
        discovered = {}
        routes = {}
        with ExitStack() as stack:
            portal = stack.enter_context(start_blocking_portal())
            for name, config in self._servers.items():
                try:
                    client = stack.enter_context(MCPClient(portal, name, config))
                    tools = client.list_tools()
                except Exception as exc:
                    raise RuntimeError(f'Could not connect to MCP server {name} or discover its tools') from exc
                clients[name] = client
                discovered[name] = tools
                for tool_name in tools if config.tools is None else config.tools:
                    if tool_name not in tools:
                        raise ValueError(f'MCP server {name} does not advertise configured tool {tool_name}')
                    schema = to_openai_tool(tools[tool_name], name)
                    alias = schema['function']['name']
                    if alias in routes:
                        raise ValueError(f'Duplicate MCP tool name: {alias}')
                    routes[alias] = (name, tool_name, schema)
            self._stack = stack.pop_all()
        self._clients, self._discovered, self._routes = clients, discovered, routes
        return self

    def close(self):
        stack, self._stack = self._stack, None
        self._clients, self._discovered, self._routes = {}, {}, {}
        if stack is not None:
            stack.close()

    def list_tools(self):
        return {name: list(tools) for name, tools in self._discovered.items()}

    def get_tool(self, server, name):
        return self._discovered[server].get(name)

    def call_discovered_tool(self, server, name, arguments):
        """Call an advertised tool for a trusted business adapter."""
        if name not in self._discovered.get(server, {}):
            raise ToolExecutionError('MCP_UNKNOWN_TOOL', f'MCP tool is unavailable: {server}/{name}')
        return self._clients[server].call_tool(name, arguments)

    def call_tool(self, alias, arguments):
        if alias not in self._routes:
            raise ToolExecutionError('MCP_UNKNOWN_TOOL', f'MCP tool is unavailable: {alias}')
        server, name, _ = self._routes[alias]
        return model_output(self.call_discovered_tool(server, name, arguments))

    def register_tools(self, registry):
        for alias, (_, _, schema) in self._routes.items():
            registry.register_external(name=alias, schema=schema, executor=partial(self.call_tool, alias))
