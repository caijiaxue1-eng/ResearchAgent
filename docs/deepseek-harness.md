# ResearchAgent on DeepSeek Harness

研究工作台默认使用 DeepSeek 官方 Harness。ResearchAgent 保留导入 PDF、arXiv 搜索、全文检索、图表证据、审查、连续追问和长期记忆。每个科研阶段由一个独立的官方 Harness 会话执行，Python 负责论文工具、结构化交接、证据校验和报告发布。

```mermaid
flowchart TB
    Q["研究问题与论文范围"] --> D{"需要发现论文"}
    D -->|"需要"| S["Searcher"]
    D -->|"已指定论文"| R["Reader"]
    S -->|"候选论文"| R
    R -->|"论述与证据 ID"| V["独立 Reviewer"]
    V -->|"结构化裁决"| P["可追溯报告"]
```

- **Searcher** 在 arXiv MCP 范围内发现候选论文。读取已选 PDF 或明确指代的论文时跳过搜索。
- **Reader** 只读取本轮分配的论文。它使用现有 PDF 解析、BM25 或 BGE 检索及表格和图像工具，登记原文位置并提交结构化草稿。
- **Reviewer** 使用独立会话，只能读取草稿论述及其附带的已登记证据。每条论述都须有审查裁决。程序只发布通过语义审查的事实和推断，证据不足时保留缺口与审查原因。
- **运行时** 使用 Cordis patch 装配研究工具和模型路由。原生 `agent/pre-step` 插件在模型请求前检查步骤预算。SQLite 保存证据与阶段交接。模型请求失败后，续跑从第一个缺少有效交接的阶段开始。 [官方架构](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.2/docs/architecture.zh.md) · [官方 MCP 客户端](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.2/packages/mcp/mcp-client/README.md)

## 启动工作台

需要 Python 3.11+ 和 Node.js 22.19+ 或 24，入口固定使用 `@deepseek-ai/dsh@0.3.0-rc.2`。首次安装依赖需要联网。

```bash
python -m pip install -r requirements-research.txt
python -m research.deep.workbench --open-browser
```

在项目根目录的 `.env` 配置 `DEEPSEEK_API_KEY`，也可沿用 `OPENAI_API_KEY`、`OPENAI_MODEL` 和 `OPENAI_BASE_URL` 接入支持工具调用的兼容模型。两种配置同时存在时优先使用官方 DeepSeek 路由。未设置兼容接口地址时使用 OpenAI 默认地址。研究问题和相关摘录会发送到所选模型服务。读图还需配置 `RESEARCH_VISION_MODEL`，并可单独设置 `RESEARCH_VISION_API_KEY` 和 `RESEARCH_VISION_BASE_URL`。 arXiv 全文需要代理时可配置 `RESEARCH_PDF_PROXY`。

打开工作台后，可以先上传两篇有文字层的 PDF，问“对比这两篇论文的数据划分和被试数量”，再问“第二篇用了目标被试的标签吗？”。展开执行详情可看模型和工具事件。点击报告引用可以打开对应版本的 PDF 原页。 `--engine legacy` 会启动原 Python 工作台，已有报告和断点可以继续查看。独立的 `research.deep.dsh_run` 保留为直接证据工具入口。

## 验收与复现

```bash
python main.py --offline-test
python -m tests.dsh_workbench_replay
```

| 验收 | 实测结果 |
| --- | --- |
| 工作台双论文对比 | 用合成 PDF 发起调研，逐篇核对 P1 第 3 页和 P2 第 4 页 |
| 独立审查 | 回放中的一条与原文矛盾的结论被拦下，保留审查原因 |
| 审查中断 | 故意在 Reviewer 阶段制造模型失败，续跑后沿用已完成的 Reader 草稿 |
| 连续追问 | 同一工作台会话询问“第二篇”时只读 P2，打开的 PDF 与上传文件逐字节一致 |
| 长期记忆 | 围绕完成任务写入可追溯的运行记忆 |
| 真实 arXiv 资料链路 | 三个独立 Harness 会话完成检索、阅读和审查，引用 MemGPT 的固定版本 `2310.08560v2` 第 1 页 |
| 原生步骤预算 | 通过 Harness 生命周期拦截超出预算的请求 |

工作台回放和真实 arXiv 资料链路均使用脚本化模型回复。真实 DeepSeek API 的答案准确性、Token 和端到端时延仍需在固定的论文任务上实测。图表读取继续使用原 PDF 解析和视觉工具，实际读图效果取决于配置的视觉模型。 [固定论文评测方法](usage.md#评测复现)

## 开源项目对照

星标为 2026-12-15 查看 GitHub 仓库时的约数。筛选以现有科研流程、回放和证据质量为主。

| 项目 | 约星标 | 参考实现 | 对 ResearchAgent 的取舍 |
| --- | ---: | --- | --- |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | 295k | Cordis profile、事件化会话、作用域工具、模型适配器 | 直接运行官方 Agent Loop，论文能力通过 MCP 挂载 |
| [PaperQA2](https://github.com/Future-House/paper-qa) | 9.8k | 本地 PDF 索引、片段证据重排、带引用问答 | 用现有 PDF 和检索器做跨论文证据回放 |
| [OpenScholar](https://github.com/AkariAsai/OpenScholar) | 1.7k | 科学文献检索、重排、带引用综合 | 沿用 BM25 与 BGE，对照全文证据命中和结论支持 |
| [STORM](https://github.com/stanford-oval/storm) | 32.1k | 按问题组织检索材料，再用材料写作 | 用同一问的对比维度检查每篇论文是否有证据 |
| [GPT Researcher](https://github.com/assafelovic/gpt-researcher) | 31.2k | 子问题拆解、并行查找、上下文筛选 | 复用已有的按实验条件分别检索，减少重复排名和工具往返 |
| [Open Deep Research](https://github.com/langchain-ai/open_deep_research) | 12.7k | 用固定题目对整份报告做评测 | 保留合成回放，真实论文以报告覆盖和引用支持度做单独验收 |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | 31.3k | 结构化工具、校验、委派和执行追踪 | 利用 Harness 的事件和项目已有的证据校验定位失败环节 |
| [Auto-Deep-Research](https://github.com/HKUDS/Auto-Deep-Research) | 1.8k | 通用工具调用和任务评测 | 验收聚焦论文发现、全文、报告及追问 |
