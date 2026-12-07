from typing import Annotated

from pydantic import Field

from memory.manager import MemoryID
from tools.registry import dump
from .models import PaperId


AgentType = Annotated[str, Field(min_length=1, max_length=32)]
Objective = Annotated[str, Field(min_length=1, max_length=1600)]
PaperIDs = Annotated[list[PaperId], Field(max_length=10)]


def add_delegation_tools(registry, manager, memory=None):
    def delegate(agent_type, task, paper_ids, memory_ids=()):
        objective = task.strip()
        if not objective:
            raise ValueError('Child task must contain a nonblank objective')
        return manager.run(agent_type, objective, paper_ids, memory_ids)

    if memory is None:
        @registry.tool
        def delegate_task(agent_type: AgentType, task: Objective, paper_ids: PaperIDs) -> dict:
            """Delegate a focused task to one catalog role. Searchers may use an empty paper_ids list."""
            return delegate(agent_type, task, paper_ids)
    else:
        @registry.tool
        def delegate_task(agent_type: AgentType, task: Objective, paper_ids: PaperIDs,
                          memory_ids: Annotated[list[MemoryID], Field(max_length=5)] | None = None) -> dict:
            """Delegate a focused task. Assign optional historical memory IDs for scoped read-only access."""
            memory_ids = memory_ids or []
            memory.validate_grants(memory_ids)
            return delegate(agent_type, task, paper_ids, memory_ids)

    add_result_tool(registry, manager)


def add_result_tool(registry, manager):
    @registry.tool
    def get_subagent_result(task_id: Annotated[str, Field(pattern=r'^task-[0-9]{3,}$', max_length=20)]) -> dict:
        """Retrieve a finished child result without running the task again."""
        return manager.get_result(task_id)


def delegation_instructions(manager):
    return ('\n可用子 Agent：' + dump(manager.registry.catalog()) + '\n'
            '需要时用 delegate_task 委派清晰的科研子任务。Searcher 负责检索，Reader 和 Reviewer 必须分配已有论文编号。'
            '用 get_subagent_result 按任务编号找回已有结果。区分子任务成功、执行失败和证据不足。'
            '只有自己读到的摘要或子任务交付的原文证据可用于引用。为最终综合和报告保留模型调用。')
