from subagents.models import AgentSpec
from subagents.registry import AgentRegistry


def research_agents():
    return AgentRegistry((
        AgentSpec('searcher', '检索和筛选候选论文，返回任务账本中的论文编号。',
                  '使用 search_papers 检索。根据标题筛选候选论文。把所得论文编号放入 paper_ids，'
                  'findings 保持为空。摘要和具体结论由后续 Reader 处理。',
                  ('search_papers',), ('literature-review',), ('literature-review',)),
        AgentSpec('reader', '阅读指定论文的摘要，提取带原文证据的发现和局限。',
                  '对分配的论文使用 read_paper。返回摘要级发现；每项 finding 附上直接支持它的摘要原句。',
                  ('read_paper', 'read_artifact'), ('paper-reading',), ('paper-reading',)),
        AgentSpec('reviewer', '核对指定论文的证据支持与实验设计，报告证据缺口。',
                  '只对分配论文的摘要和委派描述开展审查。列出过度推断和待验证问题，把计划与结果区分清楚。',
                  ('read_paper', 'read_artifact'), ('experiment-design',), ('experiment-design',)),
    ))
