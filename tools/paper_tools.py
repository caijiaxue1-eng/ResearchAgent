from typing import Annotated
from pydantic import Field
from .registry import ToolRegistry

PAPERS = ['Agent Runtime (demo)', 'Agent Memory (demo)', 'Agent Skills (demo)']

def build_paper_registry(*, include_count=True):
    registry = ToolRegistry()
    @registry.tool
    def search_papers(query: Annotated[str, Field(min_length=1, description='标题检索关键词')],
                      limit: Annotated[int, Field(ge=1, le=20, description='最多返回多少条')] = 5) -> list[str]:
        """根据关键词检索本地示例论文标题。"""
        if not query.strip():
            raise ValueError('Blank query')
        return [p for p in PAPERS if query.casefold() in p.casefold()][:limit]

    if include_count:
        @registry.tool
        def count_papers(papers: list[str]) -> int:
            """统计实际检索结果中的论文标题数量，允许空列表。"""
            return len(papers)
    return registry
