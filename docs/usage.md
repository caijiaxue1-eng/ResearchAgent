# 进阶用法

所有命令均在项目根目录执行。模型配置项见 [.env.example](../.env.example)，Windows 安装与连接测试见 [Windows 说明](windows.md)。

## 运行与恢复调研

```bash
python main.py --probe-model
python main.py --probe-mcp "id:2310.08560"
python main.py --provider openai --deep-research --session workspace/task.sqlite "比较 EEG 驾驶疲劳识别中的被试内和跨被试验证，列出实验条件及原文页码。"
```

可用 `--max-search-requests`、`--max-pdfs` 和 `--max-child-steps` 调整新任务预算。真实 arXiv MCP 调研默认每个子 Agent 最多 18 次模型调用，整轮最多 80 次。

```bash
python main.py --resume workspace/task.sqlite --trace
```

续跑依赖检查点保存的文档和输出路径。升级程序时可在原项目目录更新代码，继续使用原路径下的 `.env` 和 `workspace/`。未建立检查点的任务需要重新提交。

## 配置混合检索

```bash
python -m pip install -r requirements-retrieval.txt
python -m retrieval.evaluate --top-k 3 --retrieval-mode hybrid --retrieval-rerank --retrieval-allow-download
```

首次运行上面的对照会准备 [BGE-M3](https://huggingface.co/BAAI/bge-m3) 和 [BGE Reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) 权重。之后工作台可以从同一 Python 环境可见的模型缓存加载它们。CLI 可用 `--retrieval-embedding-model` 和 `--retrieval-reranker-model` 指定本地模型目录。

全文默认按物理页和章节线索切块，每块最多 1,800 字符，目标重叠 240 字符。比较题可按实验条件分别查询，再根据需要补读相邻块。

## 读表与读图

```bash
python -m pip install -r requirements-tables.txt
python -m pip install -r requirements-visuals.txt
python main.py --probe-vision path/to/test.png
```

安装 Docling 后可勾选「PDF 表格」。读图还需要在 `.env` 中配置支持图片输入的 `RESEARCH_VISION_MODEL`，探测时把示例路径换成实际图片。也可分别用 `--enable-table-reading` 和 `--enable-figure-reading` 启用。真实读图会把候选图或页面发送给所配置的视觉模型，图解、原图和生成的 Mermaid 拓扑均随报告记录。

## 报告与执行记录

默认报告保存在 `workspace/reports/<run-id>/`。

| 文件 | 用途 |
| --- | --- |
| `report.md` | 论述、局限与引用。 |
| `evidence.json` | 原文摘录、PDF 版本、物理页码、块与字符位置。 |
| `claims.json` · `claim_reviews.json` | 草稿论述与审查结论。 |
| `subagent_tasks.json` · `execution_trace.jsonl` | 子任务结果、工具调用和执行过程。 |
| `usage.json` | 模型调用、用量与资源预算。 |

## 评测复现

**离线回归和全文引用流程**

```bash
python main.py --offline-test
python -m retrieval.evaluate --top-k 3 --workflow
```

**固定版本 arXiv PDF 的检索对照**

```bash
python -m retrieval.evaluate_real --profiles bm25 hybrid hybrid-rerank --top-k 5 --retrieval-allow-download
```

该命令按 [题库](../retrieval/fixtures/eeg_fatigue_real.json) 中的论文版本和哈希核对 PDF，以人工标注的页码和原文锚点计分。可通过 `--pdf-dir` 读取本地 PDF，文件需以版本化的 arXiv ID 命名，例如 `2602.14071v3.pdf`。默认输出 `workspace/retrieval-eval/results.json`。

**切块大小与相邻补读对照**

```bash
python -m retrieval.evaluate_chunking --sizes 900 1300 1800 --overlap 240 --top-k 5 --neighbor-seeds 2 --retrieval-mode bm25
```

这组实验对比证据命中率和读取字符数。报告级评测可运行 `python -m research.deep.evaluate_report --help` 查看入口。更早版本的实验记录见 [开发记录](archive/developer-notes.md) · [V1.2 变更](archive/v1.2.md)。
