"""Translate an MCP tool definition and normalize its result for the model."""
from copy import deepcopy

from tools.registry import ToolExecutionError, dump, validate_tool_name


# The runtime offloads large observations before sending them to the model.
MAX_MCP_RESULT_CHARS = 2_000_000


def to_openai_tool(tool, server_name):
    name = f'{server_name}__{tool.name}'
    validate_tool_name(name)
    return {'type': 'function', 'function': {
        'name': name,
        'description': tool.description or '',
        'parameters': deepcopy(tool.inputSchema),
    }}


def model_output(result):
    if result.isError:
        raise ToolExecutionError('MCP_TOOL_ERROR', 'The MCP server reported a tool error')
    if result.structuredContent is not None:
        data = result.structuredContent
    elif all(block.type == 'text' for block in result.content):
        data = {'text': [block.text for block in result.content]}
    else:
        raise ToolExecutionError('MCP_UNSUPPORTED_RESULT', 'This MCP tool returned non-text content without structured data')
    if len(dump(data)) > MAX_MCP_RESULT_CHARS:
        raise ToolExecutionError('MCP_OUTPUT_TOO_LARGE', 'MCP tool output exceeded the size limit. Request fewer results.')
    return data
