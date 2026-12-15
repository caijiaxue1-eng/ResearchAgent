from typing import Annotated

from pydantic import Field

from tools.registry import ToolRegistry
from .loader import SKILL_NAME


ACTIVATE = 'activate_skill'
READ_RESOURCE = 'read_skill_resource'


def skill_tools(manager, state):
    registry = ToolRegistry()

    @registry.tool
    def activate_skill(name: Annotated[str, Field(max_length=64, pattern=SKILL_NAME)]) -> dict:
        """Activate one catalog skill in a standalone tool call. Its instructions appear next turn."""
        return manager.activate(name, batch=state.completed_batches + 1)

    @registry.tool
    def read_skill_resource(name: Annotated[str, Field(max_length=64, pattern=SKILL_NAME)],
                            path: Annotated[str, Field(min_length=3, max_length=240)],
                            offset: Annotated[int, Field(ge=0)] = 0,
                            limit: Annotated[int, Field(ge=1, le=4000)] = 1200) -> dict:
        """Read a listed reference or template from an active skill, in Unicode character chunks."""
        return manager.read_resource(name, path, offset, limit)

    return registry
