"""An offline stdio server with a synthetic catalog for protocol tests."""
import sys
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field


catalog = sys.argv[1] if len(sys.argv) > 1 else 'demo'
server = FastMCP(catalog)


@server.tool()
def search_papers(query: Annotated[str, Field(min_length=1)]) -> dict[str, list[str]]:
    """Search titles in a synthetic catalog."""
    titles = (f'Agent Runtime ({catalog})', f'Agent Memory ({catalog})')
    return {'titles': [title for title in titles if query.casefold() in title.casefold()]}


@server.tool()
def large_text() -> dict[str, str]:
    """Return a synthetic document long enough to exercise artifact offloading."""
    return {'document': 'a' * 49_900 + ' END OF MCP FIXTURE ' + '界' * 100}


if __name__ == '__main__':
    server.run(transport='stdio')
