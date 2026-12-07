# ResearchAgent V1.1 · ArxivMCP Reliability

## 更新与运行（Windows PowerShell）

本包基于用户提供的 `ResearchAgent_V1_0_ArxivMCP(1).zip`，不是旧 OpenAlex 版本的替代。默认真实研究入口仍为本地 arXiv MCP，保持 OpenAI Chat Completions 协议、自研 Harness、动态子 Agent、原有 RAG/Memory/Skills/Checkpoint 和证据审查。建议解压到新的目录，备份旧目录及 workspace，不覆盖旧报告或恢复旧失败任务。包内不含 `.env`、用户缓存、运行记录或 API Key。

```powershell
conda activate researchagent
cd .\ResearchAgent_v1_0
python -m pip install -r .\requirements-research.txt
# 如果未配置：复制 .env.example 到 .env，填写自己的原配置（不要分享密钥）
python .\main.py --offline-test
python .\main.py --demo-deep-research --enable-claim-review
python -m unittest discover -s tests -p test_arxiv_reliability.py -v
python -m research.deep.workbench
```

访问 http://127.0.0.1:8767 ，选择「真实调研」，先用 BM25、关闭长期记忆，输入之前失败的 EEG-BCI 研究问题，避免历史状态影响回归。停止旧工作台进程后再启动新工作台。正式任务使用自己的模型 API 和网络；离线测试不需要密钥。

CLI 也可执行：

```powershell
python .\main.py --provider openai --deep-research --paper-sources arxiv-mcp --enable-claim-review "调研基于 EEG 的 BCI 控制方法，重点比较 MI、SSVEP、P300 的信号预处理、特征提取和解码方法。优先获取代表性论文原文，注明证据边界。"
```

## 已实施的修改

- `research/deep/providers.py`：保留显式 arXiv 语法和 ID 版本校验，记录实际查询 `effective_query`。在角色 Prompt、工具描述和实时进度提示中鼓励短查询、短语和显式 OR，命中不足由 Agent 在预算内调整；未引入额外的自动外部搜索。
- `research/deep/agents.py`：正式可靠性模式的 Reader 一次只能接收一篇论文；明确先 fetch、后查 chunk、及时登记；限制结构化返回范围。失败 Reader 已成功登记的精确证据可作为 `partial` 交付（不接受原失败结论），失败 Searcher 可交付自身已观察的命中 ID。JSON 错误类型/字段及已知业务校验原因写入轨迹。
- `research/deep/ledger.py`：为原文和摘要生成稳定局部 span ID（例如 S01），新增 `register_evidence_span`，由程序复制精确原文字符区间，保留原 `register_evidence`。仍检查论文作用域、实际模型观察记录、版本、哈希、原文偏移、证据资源上限。不是自动认可整篇论文的所有信息。
- `research/deep/progress.py`：研究专用实时预算/进度状态，临近预算上限限制可用工具，并在最后一轮只允许结构化回答；观察到连续阅读未登记证据时提醒及时登记。主 Agent 仍可直接工具调用或动态委派，不是固定 Pipeline。普通 Harness 仅新增可选策略回调。
- `research/deep/claims.py`、`session.py`：保留最多 4 次全局调用用于收尾。空/不可用报告或预算耗尽时，如果尚无登记证据，可用一次受预算限制的模型调用，从已实际阅读的原文选取相关 span，程序登记；如已有共享证据，收尾模型实际接收这些重新校验过的原文，而非直接信任失败子任务。随后生成结构化报告并继续 Claim Review；不通过的事实仍不发布。
- `research/deep/viewer.py`、工作台：分别展示已登记和已引用的证据、未发表引用原文、部分子任务状态、查询转换和校验详情。`usage.json` 记录收尾预留及证据补救结果。

## 默认预算（仅真实 arXiv MCP 深度调研）

| 项目 | V1.0 | V1.1 | CLI 覆盖 |
|---|---:|---:|---|
| 主 Agent 调用 | 24 | 30 | `--max-steps` |
| 全局模型调用 | 40 | 80 | `--max-total-model-calls` |
| 单子任务调用 | 10 | 12 | `--max-child-steps` |
| 子任务数 | 6 | 10 | `--max-subagent-tasks` |
| 外部检索 | 6 | 10 | `--max-search-requests` |
| PDF 下载 | 5 | 8 | `--max-pdfs` |
| 新解析页数 | 300 | 400 | `--max-parsed-pages` |
| Chunk/证据读取 | 40 | 80 | `--max-chunk-reads` |
| 证据登记 | 30 | 30 | 保留原配置 |
| 输入窗口/输出预留 | 32000/4096 | 不变 | 原参数 |
| 全局收尾预留 | 最后一轮仅给主 Agent | 最多 4 | 自动按总额度缩小 |

较高预算可能增加真实 API 费用和运行时间，不保证用满。预算预留仅针对模型调用次数，不是累计 token 或金额硬上限。分阶段工具限制与部分交付不是完整的动态最优预算分配。arXiv 无法覆盖所有 EEG/BCI 期刊，摘要证据不能代替全文方法细节。

## 验收标准

先通过离线测试，然后重新运行真实任务，核查 `evidence.json`、`usage.json`、`subagent_tasks.json`、`claim_reviews.json`。至少一条已发布且审查支持的证据是基本通过标准，并不代表所有三类 BCI 均得到覆盖。重点检查：

1. 已读原文应及时形成已登记证据，编号和精确位置一致。
2. Reader 失败后已登记证据可以作为部分成果恢复，不能将未经验证的失败 JSON 直接发表。
3. 全局模型调用次数不超过设置的硬上限；收尾阶段不再扩展检索。
4. 报告中每个事实或推断均须有证据且通过启用的语义审查，摘要与全文严格区分。
5. 如果原文完全不可用或审查不支持，`insufficient_evidence` 仍是正确状态，不能保证每次都有报告。

本版本新增的回归测试使用确定性模拟模型和合成论文，不代表真实模型、网络、MCP 服务器或 EEG 文献覆盖效果已验收。未实现子 Agent 并行、自动子 Agent JSON 再调用修复或全局金额限制；无有效证据时不会编造结论。请使用真实任务回归确认。
