"""Load launch settings from a local MCP configuration file."""
import json
import re
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    command: NonEmpty
    args: list[str] = Field(default_factory=list)
    cwd: NonEmpty | None = None
    env: dict[str, str] = Field(default_factory=dict)
    tools: list[NonEmpty] | None = None
    timeout_seconds: float = Field(default=35, gt=0, le=600)


class McpConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    mcpServers: dict[str, ServerConfig] = Field(min_length=1)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate MCP configuration field: {key}')
        result[key] = value
    return result


def load_mcp_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_keys)
    try:
        servers = McpConfig.model_validate(data).mcpServers
    except ValueError as exc:
        raise ValueError('Invalid MCP configuration. See mcp_servers.json for an example.') from exc
    for name, server in servers.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', name):
            raise ValueError(f'Invalid MCP server name: {name}')
        directory = (path.parent / (server.cwd or '.')).resolve()
        if not directory.is_dir():
            raise ValueError(f'MCP working directory does not exist for {name}: {directory}')
        server.cwd = str(directory)
        if server.command in ('python', 'python3'):
            server.command = sys.executable
        elif '/' in server.command or '\\' in server.command:
            server.command = str((directory / server.command).resolve())
        if server.tools is not None and len(set(server.tools)) != len(server.tools):
            raise ValueError(f'Duplicate tool name in MCP configuration for {name}')
    return servers
