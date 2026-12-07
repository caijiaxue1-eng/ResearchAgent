import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcp_integration.config import load_mcp_config
from mcp_integration.manager import MCPManager


PROJECT = Path(__file__).resolve().parents[1]


class McpConfigTests(unittest.TestCase):
    def test_rejects_duplicate_servers_and_unknown_keys(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / 'servers.json'
            config.write_text('{"mcpServers": {"demo": {"command": "python"}, "demo": {"command": "python"}}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate MCP configuration field'):
                load_mcp_config(config)
            config.write_text('{"mcpServers": {"demo": {"command": "python", "unexpected": true}}}')
            with self.assertRaisesRegex(ValueError, 'Invalid MCP configuration'):
                load_mcp_config(config)


@unittest.skipUnless(find_spec('mcp'), 'Install requirements-mcp.txt')
class McpManagerTests(unittest.TestCase):
    def test_offline_cli_routes_two_servers_and_local_tool(self):
        result = subprocess.run([sys.executable, 'main.py', '--demo-mcp', '--trace'], cwd=PROJECT,
                                capture_output=True, text=True, check=True, timeout=30)
        self.assertIn('search-demo demo__search_papers', result.stdout)
        self.assertIn('search-demo2 demo2__search_papers', result.stdout)
        self.assertIn('count count_items', result.stdout)
        self.assertIn('two servers returned 4 synthetic papers', result.stdout)

    def test_closes_connected_clients_after_later_startup_failure(self):
        servers = load_mcp_config(PROJECT / 'mcp_servers.json')
        closed = []

        class FakeClient:
            def __init__(self, portal, name, config):
                self.name = name

            def __enter__(self):
                if self.name == 'demo2':
                    raise OSError('Server could not start')
                return self

            def __exit__(self, *exc):
                closed.append(self.name)

            def list_tools(self):
                from types import SimpleNamespace
                return {'search_papers': SimpleNamespace(name='search_papers', description='',
                                                         inputSchema={'type': 'object'})}

        manager = MCPManager(servers)
        with patch('mcp_integration.manager.MCPClient', FakeClient):
            with self.assertRaisesRegex(RuntimeError, 'demo2'):
                manager.connect()
        self.assertEqual(closed, ['demo'])
        self.assertEqual(manager.list_tools(), {})
        manager.close()
