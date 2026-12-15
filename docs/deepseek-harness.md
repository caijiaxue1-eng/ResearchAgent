# ResearchAgent on DeepSeek Harness

本分支把论文发现、全文检索和页级证据报告接到 DeepSeek 官方 Harness。以两篇已选论文为例，Harness 运行模型和工具调用循环并保存会话事件，ResearchAgent 的 Python MCP 服务执行已有的 PDF 解析、检索、证据登记和报告渲染。证据 SQLite 与模型会话独立保存，跨进程继续时沿用原论文编号。

```mermaid
flowchart LR
  Q["研究问题与论文范围"] --> H["DeepSeek Harness"]
  H --> M["ResearchAgent MCP"]
  M --> P["文献检索与 PDF 证据"]
  M --> R["引用报告"]
  H --> S["会话事件"]
```

配置使用官方 Cordis profile 的 patch 层。模型适配器、会话、Agent Loop 和 MCP 客户端由 Harness 管理。Python 服务只接收结构化工具参数，沿用 Pydantic 校验、论文范围、资源预算和证据完整性校验。模型拿到登记的原文摘录后可以直接引用其证据 ID。报告提交时，程序校验已读证据、来源版本、页码和论文覆盖。缺少指定论文的证据时保存为 `insufficient_evidence`。这个入口的报告包含来源校验，独立 Reviewer 的语义审查仍由原工作台执行。 [官方架构](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.2/docs/architecture.zh.md) · [官方 MCP 客户端](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.2/packages/mcp/mcp-client/README.md)

## 运行

需要 Python 3.11+ 和 Node.js 22.19+ 或 24。入口固定使用 `@deepseek-ai/dsh@0.3.0-rc.2`。首次安装依赖和加载 npm 包需要联网。

```bash
python -m pip install -r requirements-research.txt
python -m tests.dsh_replay
```

回放会调用真实的 DeepSeek Harness、MCP 服务和 PDF 解析器。模型响应由本地脚本提供，使用仓库里的两份合成 PDF。它验证双论文对比、进入同一个 Harness 会话后对“第二篇”的解析、证据 ID 复用、报告和页码。无需模型密钥。

真实运行可在项目根目录的 `.env` 设置 `DEEPSEEK_API_KEY`，或设置原项目的三个 `OPENAI_*` 模型连接参数。两套配置同时存在时优先选择 DeepSeek 官方入口。研究问题和相关论文摘录会发送给所选模型服务。

```bash
python -m research.deep.dsh_run --workspace workspace/harness-study --pdf research/deep/fixtures/demo_cross_subject.pdf --pdf research/deep/fixtures/demo_calibration.pdf --json "对比两篇论文的数据划分和目标被试标签使用情况"
python -m research.deep.dsh_run --workspace workspace/harness-study --session-id <SESSION_ID> --json "第二篇用了目标被试的标签吗？"
```

用第一条命令输出的 `sessionId` 替换第二条命令里的占位符。报告保存在所选工作目录的 `reports`，模型与工具事件由 Harness 保存。启动另一个独立问题时可指定新的工作目录。可使用 `--arxiv` 为新任务启用 arXiv MCP 文献发现，也可与 `--pdf` 一起使用。默认 BM25，准备好 BGE 模型权重后可在新任务加 `--mode hybrid`。两种检索模式使用相同的 PDF 和证据接口。arXiv 全文下载需要代理时，可沿用 `RESEARCH_PDF_PROXY`。下载器使用系统信任根，也支持通过 `SSL_CERT_FILE` 或 `SSL_CERT_DIR` 明确信任组织提供的证书。

原工作台继续提供浏览器界面、独立 Reviewer、PDF 图表和跨任务长期记忆。本分支保留原有入口和测试，逐项验证迁移。 [工作台用法](usage.md)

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

## 可复现结果

| 验收 | 结果 |
| --- | --- |
| 官方 Harness 双论文对比 | 8 次工具调用，9 个模型步骤，报告分别引用 P1 第 3 页与 P2 第 4 页 |
| 停止进程后继续同一会话 | 追问“第二篇”时仅开放 P2，5 次工具调用，6 个模型步骤，复用同一原文证据 ID |
| 真实 arXiv 全文链路 | 通过 Harness 调用 arXiv MCP 搜索 MemGPT，下载并解析固定版本 `2310.08560v2` 的 13 页 PDF，保存第 1 页证据报告。模型响应为本地回放 |
| 伪造证据或缺少应覆盖论文 | 伪造证据不能提交；证据覆盖不全时报告标记 `insufficient_evidence` |
| 重复全文检索 | 对同一合成 PDF 的相同查询，CPU 上 7 组各 1000 次热查询，中位耗时 61.21 ms 到 23.87 ms，结果一致 |

报告评测可再按固定问题统计**问题要点覆盖率、论述与原文的支持关系、模型步骤与输入 token、端到端 P50/P95**。这里的模型步骤来自离线脚本控制的响应，热查询测量也仅覆盖检索函数。真实 DeepSeek 接口的答案质量、时延和 token 应在真实论文上复测。 [现有真实论文评测方法](usage.md#评测复现)
