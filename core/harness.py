from .agent import Agent
from .runtime import AgentRuntime

class AgentHarness:
    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime

    def run(self, agent: Agent, task: str, *, state=None, on_checkpoint=None) -> str:
        return self.runtime.run(agent, task, state=state, on_checkpoint=on_checkpoint)
