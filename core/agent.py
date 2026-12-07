from dataclasses import dataclass
from typing import Protocol
from tools.registry import ToolRegistry

class ModelClient(Protocol):
    def invoke(self, messages: list[dict], tools: list[dict]) -> dict: ...

@dataclass(frozen=True)
class Agent:
    name: str
    instructions: str
    model: ModelClient
    registry: ToolRegistry
