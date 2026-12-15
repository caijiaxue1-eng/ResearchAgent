# ResearchAgent · 科研调研 Agent

**用中文提问，检索或导入论文，生成能追溯到 PDF 原文的调研报告。**

对 ResearchAgent 说「比较这两篇论文的实验设置，重点看数据划分和被试数量」，再追问「第二篇用了目标被试的标签吗？」。工作台会沿用本轮选中的论文顺序，组织阅读和审查。点击报告中的「P2 第 4 页」可查看原文摘录，并打开该版本的 PDF。

`Python` · `OpenAI Chat Completions` · `MCP` · `Pydantic` · `SQLite` · `BM25 / BGE-M3`

[快速开始](#快速开始) · [演示场景](#演示场景) · [执行架构](#执行架构) · [测试与评测](#测试与评测) · [项目目录](#项目目录)

![ResearchAgent 工作台，左侧为调研设置，右侧展开 Reader 任务和原文读取过程](docs/screenshots/research-workbench.png)

## 快速开始

建议使用 **Python 3.11**。在项目根目录安装依赖，启动原有的离线工作台。首次安装依赖需要联网。

```bash
python -m pip install -r requirements-research.txt
python -m research.deep.workbench_demo --preload --port 8768
```

打开 [离线工作台](http://127.0.0.1:8768)。左侧已预载两篇合成论文，勾选后即可体验比较、追问和逐页引用。离线回放使用固定的模型回复，无需 API 密钥。Windows 安装依赖后也可以双击 [start_demo.bat](start_demo.bat)。

### 启动 DeepSeek Harness 工作台

安装 Node.js 22.19+ 或 24。将 [.env.example](.env.example) 复制为项目根目录的 `.env`，填写官方 `DEEPSEEK_API_KEY`，或配置兼容 Chat Completions 且支持工具调用的模型。

```dotenv
OPENAI_BASE_URL=https://your-model-provider.example/v1
OPENAI_MODEL=your-tool-calling-model
OPENAI_API_KEY=your-private-api-key
```

```bash
python -m research.deep.workbench
```

打开 [研究工作台](http://127.0.0.1:8767)，在「模型设置」中测试连接。Searcher、Reader 和 Reviewer 使用独立的 Harness 会话。可通过 arXiv MCP 查论文，也可导入带文字层的 PDF 后选择「只用勾选的论文」。真实调研会把任务输入和相关论文摘录发送给配置的模型服务。Windows 可双击 [start_workbench.bat](start_workbench.bat)。 [Windows 安装与排错](docs/windows.md)

### 可选能力

| 功能 | 配置 |
| --- | --- |
| **BGE 混合检索** | 安装 `requirements-retrieval.txt`，准备 BGE-M3 和 BGE Reranker 权重，然后选择「BGE 混合检索与重排」。 |
| **PDF 表格** | 安装 `requirements-tables.txt` 并勾选「PDF 表格」。Reader 按页解析候选表格并登记行、列和单元格证据。 |
| **PDF 图片与架构图** | 安装 `requirements-visuals.txt`，在 `.env` 中设置支持图片输入的 `RESEARCH_VISION_MODEL`，再勾选「PDF 图片与架构图」。 |
| **长期记忆** | 勾选「长期记忆」。系统召回过去的文献线索、复用缓存 PDF，并在当前任务重新核对引用。 |

BGE 权重准备、读图测试和 CLI 示例见 [进阶用法](docs/usage.md)。

## DeepSeek Harness 运行

运行 `python -m tests.dsh_workbench_replay` 可离线验证导入、独立审查、断点续跑、连续追问和逐页引用。原 Python 工作台可用 `--engine legacy` 启动。 [启动、架构与开源项目对照](docs/deepseek-harness.md)

## 演示场景

| 想验证什么 | 怎么操作 | 在工作台看什么 |
| --- | --- | --- |
| 两篇论文对比 | 勾选 Study A 和 Study B，问「比较这两篇论文的数据划分和被试数量」 | Reader 为两篇论文分别登记证据，报告逐条引用。 |
| 连续追问 | 在同一会话问「第二篇用了目标被试的标签吗？」 | 本轮集中阅读所指的论文，点击「P2 第 4 页」查看支持结论的摘录。 |
| 查看执行过程 | 点击「展开执行详情」，打开 Reader、Reviewer 或某个工具调用 | 查看任务输入、工具参数、返回结果和错误原因。 |
| 断点继续 | 用 `--fail-once` 启动离线回放，再问两篇论文的比较题 | 第二个 Reader 遇到模拟 HTTP 503。点击「从断点继续」后回到已保存的任务。 |

![ResearchAgent 的引用证据面板，显示第二篇合成论文第 4 页的实验设置和原文打开入口](docs/screenshots/research-evidence.png)

以上截图来自离线回放，论文和模型回复使用合成数据。

## 执行架构

```mermaid
flowchart TB
    Q["研究问题与已选论文"] --> M["主 Agent"]
    M -->|"查找文献"| S["Searcher · arXiv MCP"]
    S -->|"候选文献"| R["Reader · PDF 与 RAG"]
    M -->|"阅读目标"| R
    R -->|"带页码的原文证据"| E["证据记录"]
    E --> V["Reviewer · 核对草稿论述"]
    M -->|"待审论述"| V
    V -->|"审查结果"| M
    M --> O["带引用报告"]
    M -.-> C["SQLite 检查点"]
```

- **角色委派。** 主 Agent 根据研究问题生成子任务。Searcher 获取候选论文，Reader 在分配的论文内抽取证据，Reviewer 核对草稿中的数值、实验条件和结论范围。 [角色与工具权限](research/deep/agents.py)
- **全文检索。** 默认 BM25。可选 BGE-M3 语义召回，通过 RRF 融合，再用 BGE Reranker 重排。Reader 可按不同实验条件拆开检索，或补读相邻片段。 [检索实现](retrieval/) · [证据工具](research/deep/ledger.py)
- **引用核验。** 证据记录 PDF 版本、物理页码、文本偏移和哈希。报告发布前检查引用与论述的对应关系。 [证据记录](research/deep/ledger.py) · [论述审查](research/deep/claims.py)
- **上下文与续跑。** Harness 管理工具调用、上下文预算与长结果。SQLite 检查点保存任务进度，工作台按会话展示每轮报告和执行记录。 [Agent Runtime](core/runtime.py) · [上下文管理](context/) · [检查点](research/checkpoint.py)

默认运行数据保存在 `workspace/`，其中 `reports/` 包含报告、证据、审查结果和执行轨迹。配置模板可随项目提交，项目的 [.gitignore](.gitignore) 已排除私有配置、工作区、数据库与常见权重文件。

## 测试与评测

```bash
python main.py --offline-test
python -m retrieval.evaluate --top-k 3 --workflow
```

本版通过 **172 项离线回归测试**。离线工作流对同一篇合成 PDF 运行两个任务，复现了证据引用和缓存复用。

| 任务 | 全文引用 | 读取长期记忆 | PDF 下载次数 |
| --- | --- | ---: | ---: |
| 首次调研 | 通过 | 0 | 1 |
| 后续任务 | 通过 | 1 | 0 |

[真实论文检索题库](retrieval/fixtures/eeg_fatigue_real.json)包含 3 篇固定版本的 arXiv 论文和 12 个中英文问题。可以对照 BM25、混合检索和混合检索加重排，输出 Recall@5、MRR@5 与延迟。 [评测与复现命令](docs/usage.md#评测复现)

## 项目目录

| 路径 | 内容 |
| --- | --- |
| [core/](core/) · [context/](context/) | Agent Loop、工具批次、上下文压缩和结果外置 |
| [subagents/](subagents/) | 子任务注册、委派、模型预算和执行轨迹 |
| [research/deep/](research/deep/) | 全文调研、图表、报告、工作台与会话 |
| [retrieval/](retrieval/) · [memory/](memory/) | BM25、语义召回、重排和长期记忆 |
| [mcp_integration/](mcp_integration/) | MCP 客户端与工具适配 |
| [tests/](tests/) · [docs/](docs/) | 离线回归、运行说明与工作台截图 |
