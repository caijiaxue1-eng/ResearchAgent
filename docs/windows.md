# Windows 启动说明

## 1. 第一次使用

在 PowerShell 中进入解压后的 `ResearchAgent` 目录：

```powershell
conda create -n researchagent python=3.11 -y   # 已有环境可跳过
conda activate researchagent
python -m pip install -r .\requirements-research.txt
python -m pip check
```

真实调研需要模型配置。在项目根目录将 [.env.example](../.env.example) 复制为 `.env`，填写以下三项。

```ini
OPENAI_API_KEY=你的密钥
OPENAI_BASE_URL=https://你的服务地址/v1
OPENAI_MODEL=模型名称
```

可配置请求超时 `OPENAI_TIMEOUT_SECONDS`、重试次数 `OPENAI_MAX_RETRIES`、视觉模型 `RESEARCH_VISION_MODEL` 及 PDF 代理 `RESEARCH_PDF_PROXY`。

升级时在原项目目录更新代码，可继续使用原路径下的 `.env` 和 `workspace`。已有检查点会按保存的路径读取文档和输出报告。

## 2. 启动工作台

双击 [start_workbench.bat](../start_workbench.bat)，或在 PowerShell 中运行下面的命令。批处理优先使用已激活的环境，未激活时尝试使用 `researchagent` Conda 环境。

```powershell
conda activate researchagent
python -m research.deep.workbench --open-browser
```

浏览器打开 <http://127.0.0.1:8767>。命令行窗口要保持打开，按 `Ctrl+C` 停止。

打开后先点右上角「模型设置 → 测试连接」，确认模型 API 可用。

## 3. 不调用 API 先看一遍流程（离线回放）

双击 [start_demo.bat](../start_demo.bat)，或运行下面的命令。

```powershell
python -m research.deep.workbench_demo --preload --port 8768 --open-browser
```

打开 <http://127.0.0.1:8768>。左侧已导入两篇**合成**论文。依次勾选 Study A、Study B，选「只用勾选的论文」，提问「比较这两篇论文的实验设置」，完成后追问「第二篇用了目标被试的标签吗？」，再点正文里的「P2 第4页」引用。

想试「模型接口失败 → 从断点继续」，加 `--fail-once` 启动：第二个 Reader 会收到一次模拟的 HTTP 503。

回放数据保存在 `workspace\demo-workbench`，与真实调研分开。

## 4. 常用操作

| 想做什么 | 在哪里 |
| --- | --- |
| 导入 PDF | 左侧「导入 PDF」，或把文件拖进左侧面板。内容相同的文件会合并为同一篇并提示 |
| 指定「第几篇」 | 勾选顺序就是编号，可用 ↑ ↓ 调整。提问框上方会显示「第 1 篇 = …」 |
| 只读自己的 PDF | 左侧「检索范围 → 只用勾选的论文」 |
| 读表 / 读图 / 混合检索 / 预算 | 左侧「研究任务」卡片中的「全文与记忆检索」「额外能力」和「调研预算」 |
| 看每个 Agent 做了什么 | 进度卡片「展开执行详情」：任务输入、工具参数、输出、失败原因 |
| 打开引用的原文页 | 点正文里的「P2 第4页」，右侧「打开原文第 4 页」 |
| 失败后继续 | 失败卡片「从断点继续」。已完成的检索、阅读和证据会保留 |
| 旧报告 | 页面底部的「历史报告」，也可从顶部导航跳转 |

新建调研默认每个子 Agent 最多调用模型 18 次，整轮上限为 80 次。临近单个子任务或整轮上限时，Reader 优先登记、核对已读证据，再提交结果。断点续跑沿用保存的预算。

## 5. 常见问题

- **页面显示「尚未配置文本模型」**：检查 `.env` 是否在 `ResearchAgent` 目录下，改完要重启工作台。
- **HTTP 401 / 404**：分别检查 `OPENAI_API_KEY`，以及 `OPENAI_MODEL` 与 `OPENAI_BASE_URL`（兼容接口一般以 `/v1` 结尾）。
- **HTTP 429 / 5xx**：已自动重试。稍后点「从断点继续」。
- **arXiv PDF 下载失败（PDF_DNS）**：在 `.env` 设置 `RESEARCH_PDF_PROXY=http://127.0.0.1:端口`，再运行 `python .\main.py --probe-pdf "arxiv:2310.08560v2"` 检查。
- **端口被占用**：`python -m research.deep.workbench --port 8777`。
- **混合检索报错**：先安装 `requirements-retrieval.txt` 并准备本地 BGE 权重。
- **读表报错 TABLE_DEPENDENCY**：安装 `requirements-tables.txt`。

## 6. 离线测试

```powershell
python .\main.py --offline-test
```

预期 166 个测试全部通过。测试无需模型密钥和网络。
