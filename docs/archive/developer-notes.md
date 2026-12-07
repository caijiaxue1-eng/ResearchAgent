# ResearchAgent · 结构化检索与图表证据

> 历史开发文档，保留各版本的命令与实验记录。当前入口和工作台用法见 [项目首页](../../README.md)。

真实任务默认通过本地 arXiv MCP 查找预印本，Searcher、Reader 和 Reviewer 按主 Agent 的委派协作。全文、Chunk 检索、证据登记、论述核查、记忆和检查点由本项目管理。Windows 上可使用 `researchagent` Conda 环境和 OpenAI Chat Completions 兼容模型。

## V1.2 工作台（本版）

Windows 启动方式、离线回放和常见问题见 [WINDOWS_START.md](../windows.md)，本版修复与验证情况见 [V1.2 变更](v1.2.md)。

- 双击 `start_workbench.bat` 启动真实调研工作台；双击 `start_demo.bat` 用两篇合成论文离线体验全流程，不调用模型 API。
- 左侧勾选的论文按顺序编号，追问时可说「第 2 篇」，可用 ↑ ↓ 调整顺序。
- 报告中的引用显示为「P2 第4页」，点击后可打开该论文本次使用版本的原文页。
- 模型接口失败时页面给出原因和处理建议；失败或中断的轮次可「从断点继续」。

## V1.1 快速开始

在 Windows 的 PowerShell 中进入解压后的 `ResearchAgent` 目录，沿用原项目的 `.env`，启动工作台：

```powershell
conda activate researchagent
python -m pip install -r .\requirements-research.txt
python -m research.deep.workbench
```

打开 [http://127.0.0.1:8767](http://127.0.0.1:8767)。选择 **导入论文 → 选择 PDF** 可以同时选择多篇。论文按选中顺序编号，上传后按内容去重，并复用全文解析的缓存。范围可选「仅查导入论文」或「导入论文与 arXiv」。仅查导入论文时直接委派 Reader，仍使用 `.env` 配置的模型 API。当前入口适用于带可用文字层、每份最多 25 MiB 和 100 个物理页的 PDF。

报告生成后，留在当前会话输入追问，或从报告页点「继续追问」。比如先上传两篇论文并比较实验，下一轮问「第二篇用了目标被试的标签吗？」，系统沿用会话中的论文顺序，把目标文献交给 Reader，引用仍在新一轮核验。会话和轮次之间的关系保存在 `workspace/workbench.sqlite`，每轮报告和检查点独立保存。工作台仍以新任务处理每个用户回合。

### 探测视觉模型 API

设置 `RESEARCH_VISION_MODEL` 后，可以先用一张本地小图片测试当前 API 是否接受图片输入。开头的 `.` 表示当前项目目录，请替换成实际图片路径：

```powershell
python .\main.py --probe-vision .\test.png
```

使用截图所示的第三方路由时，可将 `RESEARCH_VISION_MODEL` 填为该平台显示的 `deepseek-B-v4.1-flash`，以探测接口返回和实际读到的图片内容核对可用性。视觉接口与文本接口不同的情况下，填写 `RESEARCH_VISION_BASE_URL` 和 `RESEARCH_VISION_API_KEY`。

新建的全文任务使用 PDF 书签、可识别标题和章节编号补充检索元数据。章节参与排序，Reader 可以继续查找本论文的其他段落。正文仍按物理页切块，保持 1,800 字符上限和 240 字符重叠。

| 能力 | 运行方式 |
| --- | --- |
| 相邻块补读 | Reader 通过 `read_adjacent_chunks` 选择前一块、后一块或两边，可跨物理页。显示的原文保留各自的页码、块编号和片段编号。 |
| 比较题拆解 | Reader 通过 `search_comparison_evidence` 提交 2–4 个独立条件。比如分别检索被试内和跨被试验证，各自返回候选，再分别登记证据。 |
| 图表定位 | 开启读图或读表后，Reader 可按图表号和图注关键词查找候选页。正文中的引用只能作为定位线索。 |
| 表格阅读 | `--enable-table-reading` 使用 Docling 按页解析表格，并保留标题、行列、单元格值和坐标。 |
| 架构图阅读 | `--enable-figure-reading` 渲染指定页。可用 Docling 时尝试定位并裁出目标图，否则交给视觉模型核对原页。报告提供视觉证据、原图文件和可编辑的 Mermaid 拓扑源文件。 |

### Windows 离线验收

在解压后的项目目录运行。架构图演示使用合成 PDF 和固定视觉响应，能验证渲染、证据交付和报告发布。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-visuals.txt
python .\main.py --demo-deep-research --enable-figure-reading --enable-claim-review
```

输出目录内有 `report.md`、`evidence.json`、`figure-E001.png` 和 `figure-E001.mmd`。图证据卡片支持查看图片和下载 Mermaid。

### 开启真实读图与读表

把 `.env.example` 复制为 `.env`，填写已有文本模型配置和 `RESEARCH_VISION_MODEL`。需要另一家服务时，分别填写 `RESEARCH_VISION_BASE_URL` 与 `RESEARCH_VISION_API_KEY`。视觉模型须支持 Chat Completions 的图片输入。启用读图时，仅把待核对的裁图或页面交给所配置的视觉模型。报告将视觉解读与论文原文区分标记。示例使用真实论文编号时，请换成目标论文的编号。

```powershell
python -m pip install -r .\requirements-visuals.txt
python -m pip install -r .\requirements-tables.txt
python .\main.py --provider openai --deep-research --enable-figure-reading --enable-table-reading --session .\workspace\visual-research.sqlite "查阅 2310.08560v2，解释网络架构图中的模块、箭头和融合位置，按原图重画拓扑。"
```

读图也可与原有 `--retrieval-mode hybrid --retrieval-rerank` 搭配。表格结构依赖 Docling，裁图失败时视觉流程会尝试源 PDF 原页。全文入口需要 PDF 中存在可用文本层。缺少图号时可先用正文和图注定位，复杂多子图与模糊箭头需要结合正文复核。启用读图会增加模型调用和输入用量，可用 `--max-figure-reads` 调整上限。

### 对照 Chunk 大小和相邻块

```powershell
python -m retrieval.evaluate_chunking --sizes 900 1300 1800 --overlap 240 --top-k 5 --neighbor-seeds 2 --retrieval-mode bm25
```

该命令沿用固定版本的 EEG PDF 和证据题库，分别记录前 K 条结果、补读后的完整命中题数和读取字符数。标签先绑定到 PDF 页内字符区间，多个命中块可以共同覆盖一个证据目标。有原版 PDF 时可用 `--pdf-dir`。使用 BGE 时改用 `--retrieval-mode hybrid`，需要重排时再加 `--retrieval-rerank`。新旧设置对照请启动新任务。恢复旧 SQLite 会话会沿用保存的运行设置。

## 先跑离线验收

在解压后的 `ResearchAgent` 目录打开 PowerShell。离线演示无需模型密钥。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-research.txt
python -m pip check
python .\main.py --offline-test
python .\main.py --demo-deep-research --enable-claim-review --trace
python -m research.deep.evaluate --matrix
```

Searcher 检索并推荐合成论文。Reader 从 PDF 第 2 页登记原文，主 Agent 读取证据后提交待审论述。Reviewer 逐条判定，报告保留带 `[P1][E001]` 的实验结论，移除把合成结果外推到所有任务的论述。对照脚本比较摘要、全文、全文加审查三种模式。离线演示使用固定的合成数据和模型回放。

### 验收断点恢复和跨任务复用

```powershell
$demo = ".\workspace\v09-check-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
$checkpoint = "$demo\task-a.sqlite"
$docs = "$demo\documents"
$memory = "$demo\memory.sqlite"
python .\main.py --demo-deep-research --enable-claim-review --enable-memory --document-root $docs --memory-db $memory --output "$demo\reports" --session $checkpoint --pause-after-batches 3
python .\main.py --resume $checkpoint
python .\main.py --demo-deep-research --enable-memory --memory-read-only --document-root $docs --memory-db $memory --output "$demo\reports" --trace
python .\main.py --list-documents --document-dataset fixture --document-root $docs
python .\main.py --list-memories --memory-dataset fixture --memory-db $memory
```

Task A 在 Reader 完成交付后暂停。恢复会继续使用已保存的论文版本、文本块、证据编号和消耗预算。第二次独立运行会读取召回记忆、按稳定版本检索并验证缓存 PDF，再从当前任务注册证据。终端的 `cache_hit: true` 和 `usage.json` 可用于检查下载行为。

## 运行真实全文调研

将 `.env.example` 复制为 `.env`，填写模型供应商的 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。项目使用当前 Python 环境启动本地 [arXiv MCP 0.8.2](https://pypi.org/project/arxiv-mcp-server/0.8.2/) 子进程，通过 stdio 读取检索结果。

```powershell
python .\main.py --probe-mcp 'id:2310.08560'
python .\main.py --probe-model
python .\main.py --probe-pdf 'arxiv:2310.08560v2'
```

如果 arXiv MCP 能检索，但 `--probe-pdf` 报 `PDF_DNS` 或下载连通性错误，可将 `RESEARCH_PDF_PROXY` 加入 `.env`，填入可信代理的实际地址，例如 `http://127.0.0.1:7890`。支持 HTTP、HTTPS、SOCKS5 代理。PDF 下载与 `--probe-pdf` 都会使用这项配置。配置后重新运行 `--probe-pdf`，检查 `status` 是否为 `parsed`、`page_count` 是否大于 0。代理负责解析目标域名，下载器逐跳检查 HTTPS 来源，并校验 PDF 格式和版本。

```powershell
$id = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
python .\main.py --provider openai --deep-research --enable-skills --enable-memory --min-cited-papers 3 --session ".\workspace\deep-$id.sqlite" "调研 LLM Agent 的长期记忆机制，比较记忆存储、检索、更新和实验条件，给出后续研究方向。"
```

正式 arXiv MCP 深度调研默认开启子 Agent、Claim Review 与研究进度控制。默认全局模型调用上限 80 次、主 Agent 30 次、每个子任务 12 次、最多 10 个子任务，检索 10 次、PDF 下载 8 次、解析 400 页、Chunk/证据读取 80 次。全局上限中预留最多 4 次给报告收尾，非额外额度。可用 CLI 参数覆盖预算。到达收尾阶段，停止扩展检索，尽可能登记和验证现有证据。旧模式及离线演示保留原默认额度。详细变更、验收方式及限制见 `UPGRADE_V1_1.md`。

深度调研主 Agent 的输出为空或被截断时，系统使用剩余预算从已读材料中补充证据，整理结构化报告，再执行已启用的 Claim Review。报告会注明这次收尾。现有证据无法支持发布时，报告状态为 `insufficient_evidence`。`usage.json` 在尝试整理报告时记录 `answer_repair.trigger` 为 `model_output_incomplete`。

默认检索支持英文关键词、arXiv 字段检索式和 arXiv ID。`search_papers` 会通过 MCP 一并获取摘要，`read_paper` 读取本次目录中的摘要，`fetch_paper_pdf` 获取与论文记录对应的 arXiv PDF。检索和 PDF 来源记录可在 `evidence.json` 和 `document_manifest.json` 查看。

建议使用 2–4 个核心概念、双引号短语以及显式 OR 同义词；普通关键词仍按 AND 转换，实际检索式记录为 effective_query，不会暗中扩大检索或增加调用。默认调研覆盖 arXiv 收录的论文与版本。精确版本需要由版本化来源地址确认，或由本地已验证的同版本 PDF 缓存支持。对不可用或无法解析的 PDF，可以在报告中注明摘要证据的范围。

运行旧的 OpenAlex MCP 对照时可显式传 `--paper-sources openalex-mcp`。旧双源使用 `--paper-sources arxiv openalex --search-backend mcp`。恢复任务使用检查点里保存的来源和预算。

### 按 PDF 页码读表

在项目目录安装可选依赖。Docling 在本机用 CPU 识别表格，首次读取会准备布局和表格识别模型。工作台可勾选「按需读 PDF 表格」。命令行使用 `--enable-table-reading`。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-tables.txt
python .\main.py --provider openai --deep-research --enable-table-reading --session .\workspace\table-study.sqlite "在论文 2602.14071v3 中查找 DeltaGateNet 在 SEED-VIG 上的被试内和跨被试准确率，核对列名并引用 PDF 页码。"
```

Reader 先从正文定位 PDF 物理页，再用 `read_paper_table` 读取该页的表格，可用 `row_query` 过滤模型名。`register_table_evidence` 登记已读表格里的单元格。证据记录包含论文版本、PDF 哈希、页码、原表题、行名、各级列头、数值、表注及可得的区域坐标。报告浏览器可打开引用的 PDF 原页。默认每次调研最多解析 6 个新表格页，重复读取同页使用本次任务的缓存，检查点会保存已解析的表格。表格证据随报告存档，跨任务语义记忆收录正文与摘要摘录。

本次支持已有文本层的单页表格。复杂版式可能产生合并错误，包含多组 `±` 数值的单元格需回看原页。表格页的定位沿用全文检索。每个工具输出的表格编号是它在当前页中的序号，原论文表号以表标题为准。

#### 固定页读表评测

把指定版本的 arXiv PDF 保存成 `2602.14071v3.pdf` 和 `2408.16145v2.pdf`。脚本采用检索题库中登记的文件哈希检查版本，对 Q02 和 Q11 的 4 个目标单元格执行对照。

```powershell
python -m research.deep.evaluate_tables --pdf-dir .\papers --output .\workspace\table-reading-results.json
```

随包结果位于 `research/deep/report_eval/eeg_table_reading_results.json`。在给定正确的 3 个 PDF 页时，`pypdf` 的 4 项数值都与模型名出现在同一文本行，Docling 的 4 项都匹配到正确的表标题、模型行、指标列和完整数值。此对照衡量固定页上的文本可见性和结构化定位，完整 Agent 调研与页面召回属于独立评测。

### 报告浏览器与对照评测

```powershell
python -m research.deep.viewer
python -m research.deep.evaluate --matrix
python -m research.deep.evaluate --live-search 'LLM agent long term memory' --limit 5
```

在浏览器打开 `http://127.0.0.1:8768`，可从论述跳到证据原文，查看论文、PDF 页码、字符位置、审查理由和子任务结果。`--reports-root` 可指向自定义报告目录。离线矩阵检查审查拦截、记忆召回、原文引用和执行消耗。在线对照分别调用 OpenAlex MCP 与旧双源，加上一个或多个 `--relevant STABLE_ID` 可按人工标注计算作品召回率。

### 本地调研工作台

完成依赖安装并把模型配置填写进 `.env` 后，在项目目录运行 `python -m research.deep.workbench`，然后打开 [http://127.0.0.1:8767](http://127.0.0.1:8767)。填写研究问题即可提交。选择 BGE 混合检索前，需按下文安装检索依赖并准备模型权重。

「执行流程」实时显示主 Agent 和子 Agent 的委派、工具输入输出、交付和审查，可按角色筛选，勾选「模型轮次」可查看调用和用量。输入输出中的长内容会按长度截取。打开「历史报告 → 查看流程」可以回放已保存的流程，旧报告中缺失的工具输入输出会显示为无独立记录。报告保存在 `workspace/reports`。用 `--port` 调整端口，或用 `--data-root` 指定报告、缓存和检查点的根目录。工作台一次运行一个本机任务。

#### 配置报告的结构化输出

在 `.env` 中设置 `OPENAI_REPORT_FORMAT`，控制报告草稿的独立整理调用和发布前补充审查的 Chat Completions 输出格式。已通过本地校验的草稿可直接用于后续审查。任务委派、检索和阅读使用常规工具调用。

| 值 | 行为 |
| --- | --- |
| `prompt`（默认） | 提示词引导及本地 Pydantic 验证 |
| `json_object` | 发送 JSON 模式参数，本地仍校验报告字段 |
| `json_schema` | 发送 `strict: true` 和应用的 JSON Schema，适用于支持严格模式的模型及服务端 |

DeepSeek 官方接口提供 `json_object`。使用中转服务时，可先运行 `python .\main.py --probe-model`，检查所选模式的一次返回能否通过报告结构校验，整个探测只调用模型。报告中的引用还需通过本轮证据校验和原有的审查流程。 [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat) · [DeepSeek JSON Output](https://api-docs.deepseek.com/guides/json_mode/)

#### 恢复格式错误的报告

有已读证据时，报告结构校验失败会在现有预算内触发一次转换调用。程序把原始草稿和已读摘录交给模型，拿到有效 JSON 后执行证据校验和已启用的论述审查。`usage.json` 中的 `answer_repair` 记录修复状态。

如果旧报告显示「模型输出未通过结构校验」，可以在修复版目录用原任务的检查点继续。以下 PowerShell 命令适用于检查点位于当前项目目录且失败任务是最新的一项。使用新目录时，把 `$sessions` 换成旧项目的绝对检查点目录，并在修复版中使用原来的 `.env` 模型配置。

```powershell
$sessions = ".\workspace\workbench-sessions"
$checkpoint = Get-ChildItem -Path $sessions -Filter "*.sqlite" -File |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python .\main.py --resume "$($checkpoint.FullName)"
```

恢复沿用检查点的证据和报告输出目录。已发布过的任务会把修复结果写入同一输出目录的新报告文件夹，终端会打印其路径。修复仍失败时，报告保持「证据不足」，并记录原因。

正式任务启用 `--enable-memory` 后，已完成报告可保存实际引用的语义证据、任务执行记录，以及找到了最终引用论文的检索策略。历史记忆帮助下一轮定位，本次正式引用需重新读取并登记证据。

## 全文模式的动态委派

新建的全文调研按角色注册工具。主 Agent 规划研究，通过 `delegate_task` 按证据缺口分派任务，读取交付和证据，再综合报告。找新论文或核对用户给的精确论文编号，交给 Searcher。已知论文需要补读方法、结果或表格时，交给 Reader。需要阅读多篇论文时，可以分别委派。每个子任务有独立消息和工具权限。

| 角色 | 输入 | 交付 |
| --- | --- | --- |
| 主 Agent | 用户问题、当前研究进度 | 通过 `delegate_task`、`get_subagent_result` 和 `read_evidence` 协调任务，输出报告。开启记忆时也可查阅历史线索 |
| Searcher | 检索目标，`paper_ids` 传空列表 | 通过 `search_papers` 和可用的引文检索发现论文，交付候选论文、推荐理由和覆盖缺口。可读本任务已发现的论文摘要 |
| Reader | 论文编号和阅读目标 | 在指定论文中下载、查找并读取正文，按配置读取表格，登记和交付原文证据编号 |
| Reviewer | 论文编号和 `claims`。每条包含 `statement`、`claim_type` 和 `evidence_ids` | 用 `read_evidence` 核对指定证据，返回逐条判定、理由和下一步建议 |

Searcher 将覆盖缺口写入 `unresolved_questions`，每篇候选论文附上推荐理由。新建的真实全文任务开启论述审查、子任务额度至少为 3 时，会在首次委派 Reviewer 前为它留出一个子任务名额。Reviewer 按输入顺序检查本轮的 K 编号，主 Agent 可根据建议改写、补读、补搜或移除论述。发布时，程序按论述原文、类型和证据集合匹配判定。缺少匹配判定的事实和推断会在发布前接受补充审查。最终只有获得 `supported` 的事实和推断可进入正文，研究建议单独列出。子任务的审查记录在 `subagent_tasks.json`，最终采用的判定在 `claim_reviews.json`。

如果主 Agent 在形成最终稿后还未完成 Reviewer 委派，默认 arXiv MCP 调研会用总预算内预留的模型调用，尝试启动独立 Reviewer 核查稿件。Reviewer 的证据仍限于主 Agent 已读并分配的证据，其交付记录会进入工作台流程。Reviewer 交付失败时，最终审查仍可通过原有的补充审查处理。

Searcher 的推荐理由超过 320 字符时会缩短。Reader 的论述可达到 640 字符，并逐条校验收到的证据。不合格的发现会记录原因，合格条目随 `partial` 交付继续流转。

运行 `python main.py --demo-deep-research --enable-claim-review --trace` 可验证角色分工。`execution_trace.jsonl` 的 `delegated` 事件关联任务编号和角色，`tool_result` 事件记录实际调用、结果和失败原因。`usage.json` 中的 `scope_tools_by_role` 表示本次任务采用角色工具权限。已有检查点按当时的配置继续，验证新权限时创建新任务。

## Chunk 和长期记忆共用检索

`search_paper_chunks`、`search_memory`、`list_related_runs` 和任务开始时的自动记忆召回都使用 `retrieval.Retriever`。全文任务内，两类数据共用模型实例，分开维护进程内的词项和向量索引。重启后从已有论文缓存和记忆数据库重新建立当前权限范围内的索引。向量排序使用精确余弦相似度，适用于当前任务范围内的小型集合。

| 模式 | 检索过程 |
| --- | --- |
| `bm25`（默认） | 对授权文本做 BM25。支持英文词项和中文相邻字组 |
| `dense` | BGE-M3 生成向量，按余弦相似度排序 |
| `hybrid` | BM25 和 BGE-M3 各自召回，再用 RRF 融合名次 |
| 任一模式加 `--retrieval-rerank` | 先召回候选，再用 BGE Reranker 对查询和文本配对评分 |

Chunk 检索限定在指定论文内，可按章节过滤，返回原有 `C` 编号和页码。记忆检索先检查项目命名空间、状态以及可选类型，真实任务还会检查来源验证状态。记忆同分时，优先考虑 arXiv 论文当前版本、更新时间和观测次数。子 Agent 的工具权限及证据登记方式沿用全文模式。

### 运行和评测

默认 BM25 沿用现有依赖。以下命令输出两种集合各自的 Recall@K、MRR@K、nDCG@K 和查询耗时。加上 `--workflow` 会运行两次离线科研任务，检查正确全文引用、记忆召回、PDF 复用、检索及模型调用次数。

```powershell
python -m retrieval.evaluate --top-k 3 --workflow
```

启用本地 BGE 后，同一命令会把指定配置与 BM25 对照。首次可允许下载模型文件。已下载时可省略下载参数，并通过 `--retrieval-embedding-model` 和 `--retrieval-reranker-model` 指定本地目录。默认设备为 CPU，支持通过 `--retrieval-device cuda` 选择 CUDA。

```powershell
python -m pip install -r .\requirements-retrieval.txt
python -m retrieval.evaluate --top-k 3 --workflow --retrieval-mode hybrid --retrieval-rerank --retrieval-allow-download
python .\main.py --demo-deep-research --enable-claim-review --enable-memory --retrieval-mode hybrid --retrieval-rerank
```

真实全文调研命令可以加同样的检索参数。默认模型分别为 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 与 [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)。模型推理在本地执行。内置评测采用小型中英双语合成样本，结果用于检查检索流程和对照效果。

### 真实 PDF 混合检索评测

在项目目录执行。此评测使用 3 篇固定版本的 arXiv EEG 论文和 12 道人工标注问题（中英文各 6 道），共 14 个证据目标。三种设置使用相同的 PDF、切块方式、题目和标签。评测给定候选论文，在该论文内运行与正式调研相同的 `search_paper_chunks` 排名逻辑。首次获取 PDF 后会校验文件哈希并缓存。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-retrieval.txt
python -m retrieval.evaluate_real --profiles bm25 hybrid hybrid-rerank --top-k 5 --retrieval-allow-download
```

首次可能下载约 4.5 GB 模型权重。可用 `--retrieval-device cuda` 选择已配置的 CUDA，或用 `--retrieval-embedding-model` 和 `--retrieval-reranker-model` 指定已下载的模型目录。PDF 下载失败时，沿用 `.env` 中的 `RESEARCH_PDF_PROXY`。本地已有同版本 PDF 时，也可用 `--pdf-dir`，以 `2602.14071v3.pdf` 这样的 arXiv 版本号命名文件。

结果保存到 `workspace/retrieval-eval/results.json`。每道题会记录金标准证据片段、返回片段及其排名。Recall@5 按题统计前 5 个结果覆盖的证据目标比例，再对所有题求平均。MRR@5 衡量第一个相关片段排得有多靠前。查询耗时以热索引计时，模型加载和索引预热单独记录。中英题的结果分别列出。这个小样本衡量的是全文片段检索。

### 混合检索的端到端报告评测

把本地模型 API 配置填入新版 `.env`，或沿用当前 PowerShell 的环境变量。下面的命令固定使用原 EEG 驾驶疲劳问题，最多检索 6 次，使用 BM25 + BGE-M3 和 RRF，生成真实调研报告，并额外发起一次评审模型调用。加上 `--profile hybrid-rerank` 可以评测重排配置。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-retrieval.txt
python -m research.deep.evaluate_report run --retrieval-allow-download --judge
```

每次运行使用 `workspace/report-eval` 下的独立目录。先打印该目录与 SQLite 检查点路径，随后生成报告、人工标注模板 `review.json`、模型评分明细 `judge-review.json` 和汇总 `score.json`。关键问题覆盖率按三项必答点计算，部分回答单独记录。证据支持率只统计正文事实和推断，要求当前引文支撑整条结论。输入 Token 读取生成报告时 API 返回的用量。额外评测模型的用量单独记录。

若省略 `--judge`，可编辑 `review.json` 里的 `status` 和 `notes`，为完全覆盖的必答点填写对应的 `claim_ids`。以下命令用同一套规则汇总人工评审。评分文件通过摘要绑定到具体报告及评分规则。

```powershell
$run = Get-ChildItem .\workspace\report-eval -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m research.deep.evaluate_report score --run "$($run.FullName)" --review "$($run.FullName)\review.json"
```

如果调研中途暂停，使用运行时打印的 SQLite 路径执行 `python .\main.py --resume "检查点路径" --trace`。报告生成后，可用 `judge` 和 `score` 补做评分。已生成的报告也可用同样的命令重新评审。

```powershell
$run = Get-ChildItem .\workspace\report-eval -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m research.deep.evaluate_report judge --run "$($run.FullName)" --output "$($run.FullName)\judge-review.json"
python -m research.deep.evaluate_report score --run "$($run.FullName)" --review "$($run.FullName)\judge-review.json" --output "$($run.FullName)\score.json"
```

计算 Token 降幅需要同题、同模型、同预算且输入用量完整的两次新运行。续跑前发生的失败调用可能未写入上一个检查点。下面演示配对顺序。第一行用 BM25，第二行默认运行混合检索。两组使用同一个评审模型。也可以对两组都采用人工审阅。

```powershell
python -m research.deep.evaluate_report run --profile bm25 --run-root .\workspace\report-eval-pair\baseline --judge
python -m research.deep.evaluate_report run --run-root .\workspace\report-eval-pair\candidate --retrieval-allow-download --judge
$b = Get-ChildItem .\workspace\report-eval-pair\baseline -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$c = Get-ChildItem .\workspace\report-eval-pair\candidate -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m research.deep.evaluate_report compare --baseline "$($b.FullName)" --baseline-review "$($b.FullName)\judge-review.json" --candidate "$($c.FullName)" --candidate-review "$($c.FullName)\judge-review.json" --output .\workspace\report-eval-pair\comparison.json
```

已审核的历史 BM25 结果在 `research/deep/report_eval/eeg_bm25_historical_score.json`。其 37 次模型调用有 36 次返回用量记录，因此配对时无法确认完整的输入 Token 降幅。简历引用完整报告的质量指标前，可从 `judge-review.json` 对照报告和引文复核评分。

如果要在真实 Agent 中启用同一套混合检索，可运行下面的命令。该调研需要已配置的模型 API，并会消耗模型调用额度。

```powershell
$runId = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
python .\main.py --provider openai --deep-research --enable-claim-review --max-search-requests 6 --retrieval-mode hybrid --retrieval-rerank --retrieval-allow-download --session ".\workspace\eeg-hybrid-$runId.sqlite" "调研基于 EEG 的驾驶疲劳识别，重点比较被试内和跨被试验证。优先引用论文全文的方法和实验结果，注明证据页码。"
```

## 如何看报告

| 文件 | 内容 |
| --- | --- |
| `report.md` | 文献发现、推断、实验建议和来源索引。证据篇数不足时显示 `insufficient_evidence` |
| `evidence.json` | 检索源、原文摘录、物理页码、解析文本字符偏移、哈希和交付记录 |
| `paper_catalog.json` | 跨源版本标识和来源。同一作品的不同论文版本各自保留 |
| `document_manifest.json` | 会话固定的 PDF 哈希、解析器版本、下载地址、许可与页数 |
| `claims.json`、`claim_reviews.json` | 结构化论述与语义审查状态、模型和输入证据 |
| `subagent_tasks.json`、`execution_trace.jsonl` | 子任务、提交结果与运行轨迹 |
| `usage.json`、`memory_usage.json` | 模型和外部工具预算、启用记忆时的召回与读取记录 |

默认报告目录为 `workspace/reports`。恢复使用 `python .\main.py --resume <checkpoint.sqlite>`。如 PDF 或解析缓存完整性检查失败，程序会报告恢复错误。建议先保存原缓存文件再排查。

论文版本、摘录、页码和字符位置由程序检查。建议开启 `--enable-claim-review` 检查论述是否受到摘录支持，模型审查仍需结合原文复核。当前全文能力覆盖文本层 PDF，章节识别依靠标题规则，双栏版面、表格和公式可能出现解析缺失。默认允许最多 10 次外部学术检索、5 篇新 PDF、合计 100 MiB 下载、300 页新解析与 40 次正文或证据读取。多源查询按实际请求的数据源计数。缓存存储在 `workspace/documents`，可通过 `--document-root` 或 `--document-db` 指定位置。模型的实际 Token 统计由供应商返回。`--trace` 会输出工具参数和结果。

启用记忆后，程序只从完成的全文报告保存实际引用且已验证的证据摘录及位置。新任务仍需检索到对应版本、读取当前缓存或下载的正文并重新登记。V0.8 的 SQLite 记忆库可直接读取，使用前可复制备份；首次写入会事务化升级到 Schema 3，保留原有摘要记录。测试与真实科研使用不同数据集标记的文档和记忆库。

开发入口为 `research/deep/session.py`，多源期刊和预印本身份在 `providers.py`，PDF 与全文检索在 `documents.py`，原文证据权限在 `ledger.py`，论述审查在 `claims.py`。依赖与接口参考可查看 [OpenAlex API](https://help.openalex.org/api/llm-quick-reference/) 和 [pypdf 文本提取](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)。

## 既有摘要与记忆工作流

## Windows 离线验收

解压后进入包含 `main.py` 的目录，在 PowerShell 运行以下命令。演示使用合成证据和固定模型行为，无需配置 API 密钥。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python -m pip check
python .\main.py --offline-test

$accept = ".\workspace\memory-acceptance-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
$db = "$accept\memory.sqlite"
python .\main.py --demo-memory-task a --session "$accept\task-a.sqlite" --memory-db $db --output "$accept\reports"
python .\main.py --demo-memory-task b --session "$accept\task-b.sqlite" --memory-db $db --output "$accept\reports" --memory-read-only --trace
python .\main.py --list-memories --memory-dataset fixture --memory-db $db
python .\main.py --resume "$accept\task-b.sqlite"
```

Task A 保存一条论文记忆、一条任务记忆和一条检索策略。Task B 从另一进程启动，通过 `search_memory` 和 `read_memory` 找到该论文，再走本次检索与阅读流程。对比两份 `evidence.json`，同一篇论文在 A 中是 `P1`，在 B 中是 `P2`。B 使用只读模式，记忆库仍有三条记录。恢复 B 应输出相同的报告路径。每任务的 `memory_usage.json` 记录初始候选和工具访问过的 ID，`--trace` 显示每轮实际投影的 `memory_tokens` 估算。

```powershell
python -m research.memory_evaluation
```

离线对照在同一个合成任务和独立记忆库上比较关闭记忆、仅使用自动召回、同时使用记忆工具三种工作流，输出检索式、模型调用次数、估算输入 Token、耗时和引用编号。此对照可验证记忆改变检索式。真实科研效率和报告质量需要用你的模型及任务集评估。

## 真实科研任务

在 `.env` 中设置 `OPENAI_API_KEY`、`OPENAI_MODEL` 和供应商的 `OPENAI_BASE_URL`，可从 `.env.example` 复制。先独立检查模型与 arXiv MCP，再运行两次科研任务。两次任务使用同一记忆库、同一命名空间和不同的 Checkpoint 文件。

```powershell
python .\main.py --probe-model
python .\main.py --probe-mcp 'id:2310.08560'

$run = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
python .\main.py --provider openai --search-backend mcp --enable-skills --enable-subagents --enable-memory --memory-namespace agent-memory --session ".\workspace\research-a-$run.sqlite" --min-cited-papers 3 "调研 LLM Agent 长期记忆的写入与检索机制，生成带引用的中文报告。"
python .\main.py --provider openai --search-backend mcp --enable-memory --memory-namespace agent-memory --session ".\workspace\research-b-$run.sqlite" --memory-read-only --trace "复核 LLM Agent 长期记忆的检索机制，并设计一个消融实验。"
python .\main.py --list-memories --memory-namespace agent-memory
```

如需继续 Task A，用 `python .\main.py --resume ".\workspace\research-a-$run.sqlite"`。Checkpoint 保留原记忆库路径、命名空间和初次召回快照。报告保存成功后才提交长期记忆。若提交失败，恢复已完成的任务可以补交，无需重跑模型。失效或删除的记忆会从后续模型上下文中排除。Checkpoint 和已发布的报告保留各自的历史内容。

## 记忆内容与权限

| 类型 | 来源 | 去重依据 |
| --- | --- | --- |
| 语义 | 当前任务引用且证据已送达的论文摘要摘录，带版本 arXiv ID 和来源任务 | 论文版本、证据类型、摘录哈希 |
| 情景 | 完成任务的简要主题、实际工具与技能、模型和子任务调用统计 | 来源任务 ID |
| 程序性 | 找到本次实际引用论文的检索式与后端，带工具观察记录 | 工具、后端、场景、规范化检索式 |

自动写入由规则完成。主 Agent 可以检索和读取记忆。已委派的子 Agent 只能读取主 Agent 明确传入的 `memory_ids`。新任务默认召回最多五条记录，注入上限为 1500 个估算 Token。普通任务上下文优先使用本轮输入预算，剩余空间用于记忆。记忆内容按外部数据处理。报告引用必须通过本次任务的证据账本校验。摘要来源校验覆盖摘录与执行记录，论文结论仍需对照原文核实。

省略 `--enable-memory` 即按原来的工作流运行。`--memory-read-only` 保留读取能力并跳过提交。`--memory-top-k` 和 `--memory-budget` 控制自动召回，`--memory-budget 0` 仍可手动调用记忆工具。`--memory-db` 支持自定义位置。真实任务的默认文件为 `workspace/memory/research.sqlite`。合成示例默认使用单独的 `workspace/memory/fixture-demo.sqlite`。SQLite 校验数据类型和命名空间。V0.8.1 记忆库可直接查看，首次写入时会自动迁移。真实 Agent 召回要求记录有已校验的来源，只有旧导入标记的条目仍可用 CLI 查看。

## 查看和管理记忆

```powershell
python .\main.py --search-memory 'agent memory 检索' --memory-namespace agent-memory --memory-type semantic
python .\main.py --show-memory '<记录ID>' --memory-namespace agent-memory
python .\main.py --list-memories --include-inactive --memory-namespace agent-memory
```

按需使用 `--invalidate-memory <记录ID>`、`--supersede-memory <记录ID>` 或 `--delete-memory <记录ID> --confirm-delete`，同时指定与写入时相同的库和命名空间。失效与替代保留来源和操作记录。删除会移除该库内的记忆及来源。`--demo-memory` 保留 V0.8.1 的固定样本存储演示。

`research/memory_extractor.py` 负责规则提取与来源标注，`memory/store.py` 管理 SQLite 事务，`memory/manager.py` 管理检索和授权，`research/service.py` 连接报告和会话恢复。记忆检索使用中英文关键词和本地排序。现阶段的观察记录描述实际执行过的流程，策略效果需要对照实验。任务与检索输入请使用可以持久保存的内容，`--trace` 会输出工具入参和结果。

## SubAgent 离线验收

在包含 `main.py` 的项目目录运行。演示使用合成论文、项目内的预设技能和离线模型。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python .\main.py --offline-test
python .\main.py --list-agents
python .\main.py --show-agent reader
python .\main.py --demo-subagents --trace
```

主 Agent 通过 `delegate_task` 串行委派 Searcher、Reader、Reviewer。Searcher 返回共用账本的候选编号，Reader 读取分配的摘要并返回原文摘录，Reviewer 检查摘要与后续实验的边界。主 Agent 仅接收通过结构与来源检查的委派结果，并负责最终报告。每个子任务有独立消息、技能状态、工具权限和 Artifact 目录。

输出目录包含 `report.md`、`evidence.json`、`subagent_tasks.json`、`execution_trace.jsonl` 和 `usage.json`。`evidence.json` 的 `delivered_ids` 表示主 Agent 已接收到摘要或子任务转交的原文摘录。摘录校验检查文本来源和可见性，论述的语义支持仍适合人工复核。`usage.json` 汇总模型调用、服务商返回的 Token、估算峰值与模型响应耗时。离线模型的服务商 Token 字段为 `null`。

### 检查点恢复与结果查找

```powershell
$session = ".\workspace\subagents-$([guid]::NewGuid().ToString('N')).sqlite"
python .\main.py --demo-subagents --session $session --pause-after-batches 1 --context-window 2600 --reserve-output-tokens 300 --keep-recent-batches 1 --trace
python .\main.py --resume $session --trace
```

第一条任务命令提交 Searcher 子任务，第二条从 Reader 继续，并通过 `get_subagent_result` 找回结构化结果。开启历史压缩时，摘要保留子任务 ID。SQLite 在主 Agent 的完整工具批次结束后一起保存父子状态、引用来源与调用预算。如果进程在批次提交前退出，该批次可能从上一个检查点重跑。子任务的完整历史保存在 SQLite，子任务文件的读取权限归创建它的子 Agent。

### 真实调研与预算

沿用之前的 `.env`。只有使用 `--enable-subagents` 才启用委派。

```powershell
python .\main.py --provider openai --search-backend mcp --enable-skills --enable-subagents --trace --min-cited-papers 3 "调研 LLM Agent 长期记忆，比较记忆写入和检索策略，并提出一个对照实验。"
```

默认全局最多 40 次模型请求、6 个子任务、每个子 Agent 最多 6 次请求。可分别用 `--max-total-model-calls`、`--max-subagent-tasks`、`--max-child-steps` 调整。全局预算为主 Agent 保留最后一次调用。父子 Agent 共用最多 6 次未命中缓存的论文检索。`--context-window` 和 `--reserve-output-tokens` 控制每次模型输入，已激活技能也计入估算。

### 离线对照

```powershell
python -m research.compare_subagents
```

该脚本在同一合成语料和任务上运行单 Agent、固定交接和委派后重新读取结果三种回放，输出模型调用次数、主 Agent 与全局峰值估算、引用数和运行时间。回放可以验证指标记录。真实模型的委派准确率和研究质量仍需用实际任务集评估。

主要代码入口为 `research/subagent_profiles.py` 中的角色定义、`subagents/factory.py` 中的隔离实例创建，以及 `subagents/manager.py` 中的预算、执行与证据交付。

## Agent Skills 离线验收

在包含 `main.py` 的目录运行以下 PowerShell 命令。使用 Python 3.11 或更高版本可以同时验收 Skills 和 MCP。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python .\main.py --offline-test
python .\main.py --list-skills
python .\main.py --show-skill literature-review
python .\main.py --demo-skills --trace
```

离线演示使用合成论文与固定 Mock 模型。首轮仅向模型提供技能名称和描述。Mock 随后调用 `activate_skill` 激活文献综述，再通过 `read_skill_resource` 读取检索指南。完成检索和阅读后，激活实验设计技能。日志中的 `skill_tokens` 是估算的技能上下文占用。看到 `Context Compaction` 后，已激活的技能正文仍然出现在发给模型的 System Message 副本里。

### 跨进程恢复

```powershell
$session = ".\workspace\skills-demo-$([guid]::NewGuid().ToString('N')).sqlite"
python .\main.py --demo-skills --session $session --pause-after-batches 3 --trace
python .\main.py --resume $session --trace
```

程序会在激活文献综述、读取指南和完成检索后暂停。恢复后直接阅读论文。SQLite 保存技能目录、已激活正文、版本、哈希和激活历史。恢复使用原正文快照，按需读取资源时核对激活时的文件哈希，避免使用同名的新内容。

### 配合真实模型

沿用原目录的 `.env`。`--enable-skills` 让模型按任务选择技能，`--skill` 预先激活指定技能且可重复传入。默认技能与已有科研任务兼容。自定义技能使用 `--skills-dir` 指向受信任的本地目录。

```powershell
python .\main.py --provider openai --search-backend mcp --enable-skills --trace --min-cited-papers 3 '调研 LLM Agent 的长期记忆技术，比较文献并提出对照实验。'
python .\main.py --provider openai --search-backend mcp --skill paper-reading --trace '结构化分析 arXiv:2310.08560 的摘要，指出需要全文证据的问题。'
```

工具调用中的 `activate_skill` 单独占一批，下一轮模型才会收到对应正文。文本资源可从已激活技能的 `references/` 和 `assets/` 分页读取。技能提供科研工作方法，工具权限仍由 Runtime 和 Tool Registry 控制。核心引用与证据规则来自科研系统提示。

### 代码入口

`skill_system/loader.py` 负责 YAML 元数据解析和资源校验。`skill_system/manager.py` 管理任务级状态。`skill_system/tools.py` 将激活与资源分页接到现有工具注册器。`context/builder.py` 负责把技能内容放进本轮输入副本并计入预算，从原始历史中恢复或压缩时仍可加载活跃技能。

技能目录和 `SKILL.md` 采用开放规范中的元数据、正文与资源布局。详见 [Agent Skills 规范](https://agentskills.io/specification)。

同一份原始任务和历史的离线输入对照中，`skill_tokens` 估算为仅目录 240、目录加文献综述 523、目录加全部正文 904。该对照只量化上下文占用。真实模型的选技准确率、任务质量、激活追加调用及总成本需要用相同任务集对照评估。

## 完整上下文演示

进入包含 `main.py` 的目录。在 PowerShell 中运行以下命令，三次启动使用同一个 SQLite 文件。演示采用本地合成论文与 Mock 模型。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python .\main.py --offline-test
$session = ".\workspace\context-demo-$([guid]::NewGuid().ToString('N')).sqlite"
python .\main.py --provider context-demo --session $session --pause-after-batches 2 --trace --context-window 2500 --reserve-output-tokens 300 --keep-recent-batches 1 --offload-chars 2048 --min-cited-papers 3
python .\main.py --resume $session --pause-after-batches 5 --trace
python .\main.py --resume $session --trace
```

1. 第一条任务命令保存两批工具记录和第一篇摘要的 `artifact_id` 后暂停。
2. 第二条从磁盘读取该摘要片段，继续读论文。日志会显示 `Context Compaction`，压缩记录与完整历史一起进入检查点。
3. 第三条恢复已保存的上下文状态，生成 `report.md` 和 `evidence.json`，引用 `P1`、`P2`、`P3`。

### 工具结果如何卸载

成功的工具结果超过 `--offload-chars` 时，Runtime 会把它保存到 `workspace/.artifacts/<任务 ID>/`，自定义 `--output` 时使用对应输出目录。默认阈值为 12,000 个字符。MCP 适配层接收最多 2,000,000 个字符的结构化或文本结果，便于 Runtime 卸载较大的结果。模型通过 `read_artifact(artifact_id, offset, limit)` 按需读原始 JSON 字符串，用返回的 `next_offset` 继续。每次最多 4,000 个 Unicode 字符，读取范围限于本次会话的引用。需要迁移会话时保留 SQLite 文件和它指向的输出目录。SQLite 也保留完整工具消息，便于回放和审计，因此长结果会同时占用检查点和 Artifact Store 的磁盘空间。

### 压缩如何触发

设置 `--context-window` 即可启用预算与自动压缩。超过输入预算时，Builder 从最早的完整工具调用批次开始提取摘要。系统提示、用户任务和近期完整批次继续送给模型。`--keep-recent-batches` 默认保留至少 2 批，最低可以设为 1。摘要包含已成功和失败的工具调用、论文编号、摘要摘录和 artifact 引用。它基于已记录的执行事实提取，原任务仍负责定义待完成的工作。压缩后仍超预算时，Runtime 会在模型请求前停止。

科研任务使用 `--session` 和 `--resume` 持久化压缩结果。通用 MCP 任务也支持预算、卸载和压缩，最终答案与 Artifact Store 路径输出到终端。

## 上下文估算和预算

进入包含 `main.py` 的项目目录，在 PowerShell 运行以下命令。Mock 路径可以离线演示上下文增长。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python .\main.py --offline-test
python .\main.py --provider mock --trace --context-window 24000 --reserve-output-tokens 4000
```

每次请求前，`Context Budget` 显示系统提示、用户消息、历史 Assistant/Tool 消息和工具 Schema 的估算占用。随后 `API Usage (cumulative)` 汇总服务商实际返回的 usage，`calls_with_total` 表示有总量数据的响应数，`calls_observed` 表示已记录的响应数。Mock 的 `usage=None`，因此累计 Token 显示 `null`。

`--context-window` 启用预算检查，输入预算等于窗口减去输出预留。`--reserve-output-tokens` 默认预留 4096。24,000 和 4,000 是演示值，实际运行请使用模型服务支持的窗口。估算超出输入预算时，程序在调用模型前报出轮次、估算值和上限。输出预留是预算计算项，API 的生成上限由模型服务配置。

默认估算方法是对消息与工具 Schema 的紧凑 JSON 按 UTF-8 字节数除以 3 后向上取整。可安装 [tiktoken](https://github.com/openai/tiktoken) 并传入 `--tokenizer o200k_base` 等指定编码。自定义或兼容模型的 tokenizer 以及服务端 Chat Completions 封装都可能影响差值，真实用量以模型响应为准。

真实调研可沿用 V0.3.1 的 `.env`，在原 `--provider openai --search-backend mcp` 命令中加上 `--trace` 和预算参数。`--demo-mcp` 和 `--mcp-task` 也使用同一个 Context Builder。

使用 `--session` 时，SQLite 随每个完整工具批次或最终答案保存预算选项与逐轮 API Usage。`--resume` 默认沿用已保存的选项，如果预算拦截了运行，可在恢复命令里调整 `--context-window` 或 `--reserve-output-tokens`。V0.4 的检查点可以读取，累计 usage 从新版开始观察到的响应计算。

读源码可从 `context/builder.py` 的 `build()` 开始，再看 `core/runtime.py` 如何准备模型输入。`context/artifacts.py` 保存和分页读取长结果，`context/compaction.py` 只折叠可验证配对的完整工具批次。

## 通用 MCP Manager

在项目目录使用 Python 3.11 或更高版本运行。下面的工具发现和演示使用两个本地 stdio 进程与模拟模型。安装依赖后就能运行，无需 API 密钥。

```powershell
conda activate researchagent
python -m pip install -r .\requirements-mcp.txt
python -m pip check
python .\main.py --offline-test
python .\main.py --list-mcp-tools
python .\main.py --demo-mcp --trace
```

`--list-mcp-tools` 输出模型可见的 OpenAI Function Calling schema。演示会依次调用 `demo__search_papers`、`demo2__search_papers` 和本地 `count_items`，最后显示 `MCP demo passed: two servers returned 4 synthetic papers.`

### 通过配置接入服务

用 `--mcp-config` 指定 JSON 文件。顶层 `mcpServers` 的每个键是服务名，也是工具名前缀。以下为可选配置示例，使用已安装的 arXiv MCP 搜索工具。

```json
{
  "mcpServers": {
    "arxiv": {
      "command": "python",
      "args": ["-m", "arxiv_mcp_server"],
      "tools": ["search_papers"],
      "timeout_seconds": 35
    }
  }
}
```

`command` 和 `args` 用于启动受信任的本地 stdio 程序。`python`、`python3` 使用当前解释器。`cwd` 默认是配置文件所在目录，相对 `cwd` 也按该目录解析。`env` 可给子进程传入额外环境变量。`tools` 可限制模型能调用的工具，省略时注册所有已发现工具，空列表只发现工具。`timeout_seconds` 默认为 35 秒。通用入口支持 stdio 和文本或结构化工具结果。

```powershell
python .\main.py --mcp-config .\my_mcp_servers.json --list-mcp-tools
python .\main.py --mcp-config .\my_mcp_servers.json --provider openai --mcp-task '用已配置的工具查找 MemGPT。'
```

通用任务将工具调用结果交给模型，最终答案输出到终端。需要可追溯的 `report.md` 与 `evidence.json` 时，使用下面的科研入口 `--search-backend mcp`。科研入口把论文搜索结果交给 EvidenceLedger 分配引用编号和核对已读记录。

### 从代码追一次调用

1. `mcp_integration/config.py` 读取 JSON，解析服务命令、工作目录和工具配置。
2. `mcp_integration/client.py` 初始化单个 MCP 会话，读取工具列表并执行请求。
3. `mcp_integration/manager.py` 管理各连接，将模型看到的 `服务名__工具名` 路由到具体会话。
4. `mcp_integration/adapter.py` 转换 schema 和返回值。`tools/registry.py` 用 JSON Schema 验证外部工具参数，再调用对应执行函数。

你之前在 CabinPilot 里把工具挂在 LangGraph 节点上。这里可直接读 `AgentRuntime.run()`，看同步循环如何通过 `registry.schemas()` 和 `registry.execute()` 使用本地与 MCP 工具。

## 模型请求超时排查

沿用原项目的 `.env`。模型探测会对配置的 Chat Completions 地址提交一条短消息，测试模型服务响应。

```powershell
python .\main.py --probe-model
```

出现 `Model probe passed` 后，用正式命令加 `--trace` 验证带工具定义的请求。跟踪会在发起请求前打印模型调用轮次。

`OPENAI_TIMEOUT_SECONDS` 默认为 60，可设为 120 以便测试较慢的模型响应。`OPENAI_TRUST_ENV` 默认沿用系统代理和证书设置。若要对照测试模型的直连路径，可在 PowerShell 当前会话临时设置 `$env:OPENAI_TRUST_ENV = 'false'`，重复运行探测，随后执行 `Remove-Item Env:OPENAI_TRUST_ENV`。此选项只作用于模型 HTTP 客户端，直连测试依赖网络可直接访问模型服务。

## V0.3 接入 arXiv MCP

在 Python 3.11 或更高版本的环境下安装可选依赖，然后探测 MCP 服务。探测会启动 `arxiv-mcp-server` 子进程，完成握手和工具发现，并执行一次真实 arXiv 检索。

```powershell
python -m pip install -r .\requirements-mcp.txt
python .\main.py --probe-mcp 'id:2310.08560'
```

探测返回 MCP 工具名、输入 schema 和论文记录。它只需要 arXiv 网络连接。配置既有 `.env` 后，可以在正式调研中选择 MCP 检索。

```powershell
python .\main.py --provider openai --search-backend mcp --session .\workspace\mcp-review.sqlite --min-cited-papers 3 '调研 LLM Agent 长期记忆方法，比较写入和检索策略，并生成带引用的中文报告。'
python .\main.py --resume .\workspace\mcp-review.sqlite
```

`--search-backend` 的默认值是 `direct`，使用内置 arXiv Atom API 客户端。`--resume` 会按检查点中的证据来源选择检索方式。V0.2 的检查点可继续使用。MCP 进程每次运行建立一个 stdio 会话，退出时关闭。

### 代码路径

1. `tools/registry.py` 向模型提供 OpenAI 格式的 `search_papers(query, limit)` 和 `read_paper(paper_id)`。
2. `research/arxiv_mcp.py` 从 MCP 服务的工具列表查找 `search_papers`，将 `limit` 映射为 `max_results`，向 MCP 请求 `abstract_mode=full`。
3. `research/evidence.py` 保存标准化论文记录和引用 ID。搜索工具只给模型返回标题和编号，模型调用 `read_paper` 时才读取已缓存的摘要。

接入版本使用 [arXiv MCP 0.8.2](https://pypi.org/project/arxiv-mcp-server/0.8.2/) 和 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)。这一版接入搜索和摘要，全文与页码证据属于后续工作。

## V0.2 会话恢复演示

安装下文的依赖后，在 `main.py` 所在目录运行以下两条命令。第一次运行会完成检索和前两篇摘要阅读，提交 SQLite 检查点后暂停。第二次启动一个新进程，恢复已有证据，只请求第三篇论文的摘要，并保存报告。

```powershell
python .\main.py --session .\workspace\resume-demo.sqlite --pause-after-batches 2 --min-cited-papers 3
python .\main.py --resume .\workspace\resume-demo.sqlite --trace
```

第一次看到 `Paused: 2 tool batches saved, 2 papers read`。恢复时第一条工具调用是 `read3 read_paper`，最终 `evidence.json` 中的 `cited_ids` 和 `read_ids` 都是 `P1`、`P2`、`P3`。再次恢复已完成的任务会返回同一报告目录。用新路径可以重跑演示。

真实运行时，为下文的 `--provider openai` 命令加上 `--session .\workspace\live.sqlite`。退出后用 `--resume .\workspace\live.sqlite` 继续。每个 SQLite 文件对应一次任务，保存任务配置、模型消息、已完成工具批数和证据账本。保留原来的 `.env` 以便恢复时连接同一个模型。检查点在整批工具返回后提交，进程若在半批工具执行时退出，恢复可能重跑那一批。当前两个工具都只读。

阅读源码可以从 `core/runtime.py` 的 `RuntimeState` 和批次提交位置开始，再沿 `research/service.py` 看证据账本如何一起保存，最后看 `research/checkpoint.py` 的 SQLite 读写。

## Quick start (PowerShell)

在解压后的项目目录中执行：

```powershell
conda activate researchagent
python -m pip install -r requirements-mcp.txt
python main.py --offline-test
python main.py --provider mock --trace
```

Mock 使用合成论文和固定模型行为，不联网、不消耗 Token、不能作为科研证据。报告与证据写入 `workspace/<run_id>/`。如果已有 `.env`，不要覆盖。

## Live run

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

编辑 `.env`，填入 OpenAI 或兼容服务的 API 密钥、base URL 和可用模型 ID。真实密钥不要提交到 Git。

先单独检测 arXiv 网络（不调用 LLM）：

```powershell
python main.py --probe-arxiv 'all:"agent memory"'
```

然后运行真实任务。此处要求模型自主筛选论文，且至少引用 3 篇不同的已读论文。

```powershell
python main.py --provider openai --legacy-research --min-cited-papers 3 '调研 LLM Agent 长期记忆，比较代表性方法如何写入、检索和更新记忆，生成带论文引用的中文报告，并提出一个对照实验。'
```

成功后终端会给出 `report.md` 和 `evidence.json` 的路径。`evidence.json` 的 `cited_ids` 对应报告里的论文编号，每个编号都应出现在 `read_ids`，并能在 `papers` 查到 arXiv ID、摘要和链接。对照摘要抽查关键结论，并区分论文结果与 Agent 提出的实验设想。

`--min-cited-papers` 默认为 1，同一 arXiv 论文的多个版本仅计一篇。引用数量不足、编号未读或使用 `[P1, P2]` 这类合并引用时，程序会报错并跳过保存正式报告。

也可使用 `--show-tools` 查看工具定义、`--max-steps` 调整模型调用预算、`--output` 指定本地报告根目录、`--trace` 查看模型和工具调用。默认最多16次模型调用、6次未命中缓存的检索尝试，每次最多10条。arXiv 客户端单实例串行请求并在相邻请求间留至少3秒；请勿同时启动多个 live 进程。连接超时和 API 错误可用 `--probe-arxiv` 独立排查。当前工具失败信息为通用错误，尚未加入详细错误分类、重试和失败持久化。

## 新增模块

- `research/arxiv_client.py`: arXiv Atom API 查询、解析、安全上限和请求间隔。
- `research/evidence.py`: 当前任务内的证据账本、缓存、论文编号与真实工具注册。
- `research/service.py`: 研究 Agent 提示词与 Runtime 组装，模型自主选择检索式及论文。
- `research/report.py`: 验证独立 `[P1]` 引用编号属于已读证据，检查引用论文数量，生成来源列表并保存报告及证据。
- `research/fixture.py`: 合成离线测试数据和固定模型行为。
- `tests/test_research.py`、`tests/test_runtime.py` 和 `tests/test_checkpoint.py` 覆盖报告、工具循环和会话恢复。

旧 `tools/paper_tools.py` 和 `models/mock_adapter.py` 保留供基础回归测试；实际科研入口使用 `research/evidence.py`，离线科研演示使用 `research/fixture.py`。

## 范围和限制

证据范围是 arXiv 摘要和元数据。引用检查覆盖编号与已读记录的一致性，报告结论需要对照摘要核实。会话保存完整的消息历史，运行时可根据预算压缩发送给模型的历史。`--trace` 会打印工具输入输出，SQLite 检查点也包含这些数据。真实 LLM API 需要使用可用账号和支持工具调用的模型验收。

arXiv API 参考：https://info.arxiv.org/help/api/user-manual.html
