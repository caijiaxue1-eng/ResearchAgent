import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from mcp_integration.adapter import MAX_MCP_RESULT_CHARS, model_output, to_openai_tool
from tools.registry import ToolExecutionError, ToolRegistry


@unittest.skipUnless(find_spec('jsonschema') and find_spec('referencing'), 'Install requirements-mcp.txt')
class McpAdapterTests(unittest.TestCase):
    def test_model_schema_and_argument_validation(self):
        parameters = {'type': 'object', 'properties': {'limit': {'$ref': '#/$defs/limit'}},
                      '$defs': {'limit': {'type': 'integer', 'minimum': 1}},
                      'required': ['limit'], 'additionalProperties': False}
        tool = SimpleNamespace(name='search_papers', description='Search a catalog.', inputSchema=parameters)
        schema = to_openai_tool(tool, 'demo')
        name = 'demo__search_papers'
        registry = ToolRegistry()
        calls = []
        registry.register_external(name=name, schema=schema, executor=lambda args: calls.append(args) or args)
        self.assertEqual(registry.schemas()[0]['function']['parameters'], parameters)
        for arguments in ('{}', '{"limit": 0}', '{"limit": 1, "extra": true}', '{"limit": "1"}'):
            self.assertEqual(registry.execute(name, arguments)['error']['code'], 'INVALID_ARGUMENTS')
        self.assertEqual(calls, [])
        self.assertEqual(registry.execute(name, '{"limit": 3}'), {'ok': True, 'result': {'limit': 3}})
        self.assertEqual(calls, [{'limit': 3}])
        with self.assertRaisesRegex(ValueError, 'Duplicate tool'):
            registry.register_external(name=name, schema=schema, executor=lambda args: args)
        with self.assertRaisesRegex(ValueError, 'Invalid tool name'):
            to_openai_tool(tool, 'x' * 64)

    def test_output_types_errors_and_limit(self):
        text = SimpleNamespace(type='text', text='A title')
        result = SimpleNamespace(isError=False, structuredContent=None, content=[text])
        self.assertEqual(model_output(result), {'text': ['A title']})
        result.structuredContent = {'title': 'A title'}
        self.assertEqual(model_output(result), {'title': 'A title'})
        result.structuredContent = {'title': 'A' * MAX_MCP_RESULT_CHARS}
        with self.assertRaises(ToolExecutionError) as failure:
            model_output(result)
        self.assertEqual(failure.exception.code, 'MCP_OUTPUT_TOO_LARGE')
        result.isError = True
        with self.assertRaises(ToolExecutionError) as failure:
            model_output(result)
        self.assertEqual(failure.exception.code, 'MCP_TOOL_ERROR')
