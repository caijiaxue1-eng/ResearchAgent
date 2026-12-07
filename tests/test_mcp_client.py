import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from mcp_integration.client import MCPClient, _discover
from mcp_integration.config import load_mcp_config
from tools.registry import ToolExecutionError


PROJECT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(find_spec('mcp'), 'Install requirements-mcp.txt')
class McpClientTests(unittest.TestCase):
    def test_stdio_discovery_call_and_close(self):
        from anyio.from_thread import start_blocking_portal

        config = load_mcp_config(PROJECT / 'mcp_servers.json')['demo']
        self.assertEqual(config.command, sys.executable)
        self.assertEqual(config.cwd, str(PROJECT))
        with start_blocking_portal() as portal:
            with MCPClient(portal, 'demo', config) as client:
                self.assertIn('search_papers', client.list_tools())
                result = client.call_tool('search_papers', {'query': 'Runtime'})
                self.assertEqual(result.structuredContent, {'titles': ['Agent Runtime (demo)']})
            with self.assertRaises(ToolExecutionError) as failure:
                client.call_tool('search_papers', {'query': 'Runtime'})
            self.assertEqual(failure.exception.code, 'MCP_NOT_CONNECTED')

    def test_discover_follows_all_pages(self):
        from anyio import run

        cursors = []

        async def list_tools(cursor):
            cursors.append(cursor)
            if cursor is None:
                return SimpleNamespace(nextCursor='page-2', tools=[SimpleNamespace(name='first')])
            return SimpleNamespace(nextCursor=None, tools=[SimpleNamespace(name='second')])

        tools = run(_discover, SimpleNamespace(list_tools=list_tools), 2)
        self.assertEqual(list(tools), ['first', 'second'])
        self.assertEqual(cursors, [None, 'page-2'])
