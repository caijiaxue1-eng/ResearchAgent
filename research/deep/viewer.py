"""Read-only, loopback report explorer for saved research runs."""
import argparse
import json
import re
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urldefrag, urlsplit

from research.report import research_claim_sections
from .workspace import CONVERSATION_ID, LOCAL_ID


RUN_ID = re.compile(r'session-[a-f0-9]{32}')
FIGURE_ASSET = re.compile(r'figure-E[0-9]{3,7}\.(?:png|mmd)')
CSS = """
:root{color-scheme:light;--ink:#1c2533;--muted:#5a6576;--faint:#8691a1;--line:#dce1e8;--accent:#2d4e9e;
--soft:#e8edf8;--page:#f5f6f8;--paper:#fff;
--sans:"Segoe UI Variable Text","Segoe UI","Microsoft YaHei UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",system-ui,sans-serif;
--serif:Cambria,Georgia,"Times New Roman","Songti SC","Noto Serif CJK SC",SimSun,serif;
--mono:"Cascadia Mono",Consolas,Menlo,"Microsoft YaHei UI",monospace}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.6 var(--sans);-webkit-font-smoothing:antialiased}
header{background:var(--paper);border-bottom:1px solid var(--line);padding:.85rem max(1.3rem,calc((100% - 1180px)/2));font-weight:650}
header a{color:var(--accent)!important;font-weight:400}
main{display:grid;grid-template-columns:240px minmax(0,1fr);gap:1.5rem;max-width:1220px;margin:auto;padding:1.5rem}
aside,section{background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:1rem 1.25rem}
aside{align-self:start;position:sticky;top:1rem}section{margin-bottom:1rem}h1,h2,h3,h4,p{margin:.35em 0 .65em}
h1{font-size:1.4rem;line-height:1.4}h2{font-size:1.05rem}h3{font-size:1rem}a{color:var(--accent);text-underline-offset:.18em}
.report-body{font-size:16px;line-height:1.8}.report-topic{margin:1rem 0 .25rem;color:var(--muted);font-size:.92rem}.report-body h3{margin-top:1.2rem}
nav a{display:block;padding:.5rem 0;overflow-wrap:anywhere;border-bottom:1px solid var(--line);font-size:.92rem;text-decoration:none}
nav a[aria-current]{font-weight:650;color:var(--ink)}.muted,small{color:var(--muted)}
.summary{display:flex;flex-wrap:wrap;gap:.5rem;margin:.8rem 0 0}.summary span{background:var(--page);border-radius:4px;padding:.15rem .5rem;font-size:.88rem;color:var(--muted)}
article{padding:.7rem 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
article:last-child{border-bottom:0}article:target{background:#fffbea}
blockquote{margin:.45rem 0;padding:.5rem .8rem;border-left:3px solid #e2c75c;background:#fffbea;font-family:var(--serif);line-height:1.7}
article img{max-width:100%;max-height:28rem;width:auto;height:auto;display:block;margin:.55rem 0;border:1px solid var(--line)}
.source-link{display:inline-block;margin:.2rem .6rem .2rem 0;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:.9rem}td,th{text-align:left;padding:.4rem;vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 var(--mono)}code{font-family:var(--mono)}summary{cursor:pointer;color:var(--accent)}
@media(max-width:760px){main{grid-template-columns:minmax(0,1fr);gap:.8rem;padding:.8rem}aside{position:static}aside,section{padding:.8rem}}
@media print{header a,aside{display:none}main{display:block}section{border:0}}
"""


def _e(value):
    return escape(str(value if value is not None else ''))


def _read(folder, name, default=None):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
        return default
    text = path.read_text(encoding='utf-8')
    if name.endswith('.md'):
        return text
    if name.endswith('.jsonl'):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _table(headers, rows):
    cells = ''.join('<th scope="col">' + _e(header) + '</th>' for header in headers)
    content = ''.join('<tr>' + ''.join('<td>' + _e(value) + '</td>' for value in row) + '</tr>' for row in rows)
    return f'<table><thead><tr>{cells}</tr></thead><tbody>{content}</tbody></table>'


def read_figure_asset(root, run, name):
    if not run or not name or not RUN_ID.fullmatch(run) or not FIGURE_ASSET.fullmatch(name):
        return None
    folder = root / run
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
        return None
    return path.read_bytes(), ('image/png' if name.endswith('.png') else 'text/plain; charset=utf-8')


def _evidence(records, catalog, documents, identities, folder, route):
    cards = []
    for eid in identities:
        item = records[eid]
        pid = item['paper_id']
        paper = catalog.get(pid, {})
        title, url = _e(paper.get('title', pid)), paper.get('landing_url', '')
        try:
            parsed = urlsplit(url or '')
            if parsed.scheme == 'https' and parsed.hostname and parsed.username is None:
                title = f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">{title}</a>'
        except ValueError:
            pass
        source = f"PDF 第 {item['page_number']} 页 · {item.get('section') or '未识别章节'}" if item.get('page_number') else '摘要'
        metadata = [source, item['version_id']]
        if item.get('chunk_id'):
            metadata += [item['chunk_id'], f"字符 {item['start_offset']}–{item['end_offset']}"]
        document = documents.get(pid, {})
        pdf_hash = document.get('pdf_hash')
        extra = f'<details><summary>PDF 校验值</summary><code>{_e(pdf_hash)}</code></details>' if pdf_hash else ''
        if route != '/' and item.get('page_number') and (pdf_hash or LOCAL_ID.fullmatch(item['version_id'])):
            # Both links serve the hash-verified PDF version the evidence was registered against.
            if LOCAL_ID.fullmatch(item['version_id']):
                link = '/api/document?id=' + quote(item['version_id'], safe='') + '#page=' + str(item['page_number'])
            else:
                link = f"/api/source?run={folder.name}&paper={quote(pid, safe='')}#page={item['page_number']}"
            extra += (f'<a class="source-link" href="{_e(link)}" target="_blank" rel="noopener noreferrer">'
                      f"打开原文第 {_e(item['page_number'])} 页 ↗</a>")
        if item['evidence_type'] == 'figure':
            source = item['figure_source']
            label = source['observation']['figure_label'] or source['target_label'] or '未编号图'
            position = '图像裁区' if source['scope'] == 'crop' else '原页截图'
            metadata = [f"PDF 第 {item['page_number']} 页", label, '视觉解读', position]
            base = f'{_e(route)}?run={folder.name}&amp;asset=figure-{_e(eid)}'
            if (folder / f'figure-{eid}.png').is_file():
                extra += f'<a href="{base}.png"><img loading="lazy" src="{base}.png" alt="{_e(label)} · {_e(position)}"></a>'
            if (folder / f'figure-{eid}.mmd').is_file():
                extra += f'<a href="{base}.mmd" download>下载架构图 Mermaid 源文件</a>'
        if item['evidence_type'] == 'table':
            cell = item['table_source']
            metadata = [f"PDF 第 {item['page_number']} 页", item['version_id'],
                        f"本页表格 {cell['table_number']} · 第 {cell['row']} 行第 {cell['column']} 列"]
            raw_url = document.get('source_url', '')
            try:
                parsed = urlsplit(raw_url)
                if parsed.scheme == 'https' and parsed.hostname and parsed.username is None:
                    page_url = f"{urldefrag(raw_url).url}#page={item['page_number']}"
                    extra += f' <a href="{_e(page_url)}" target="_blank" rel="noopener noreferrer">在线 PDF 原页</a>'
            except ValueError:
                pass
        cards.append(f'<article id="{_e(eid)}"><h3>{_e(eid)} · {_e(pid)} · {title}</h3>'
                     f'<p class="muted">{_e(" · ".join(metadata))}</p>'
                     f'<blockquote>{_e(item["quote"])}</blockquote>{extra}</article>')
    return ''.join(cards)


def _claim(claim, reviews, cited_ids):
    links = ' '.join(f'<a href="#{_e(eid)}">{_e(eid)}</a>' for eid in claim.get('evidence_ids', []) if eid in cited_ids)
    review = reviews.get(claim['claim_id'], {})
    verdict = {'supported': '审查支持', 'partially_supported': '部分支持', 'unsupported': '证据不足',
               'contradicted': '与证据冲突', 'uncertain': '待核查'}.get(review.get('verdict'), '未审查')
    prior = ''
    if claim.get('original_statement'):
        prior = (f'<p><strong>改写前</strong> {_e(claim["original_statement"])}</p>'
                 f'<p>{_e(review.get("prior_review", {}).get("reason", ""))}</p>')
    audit = (f'<details><summary>{_e(claim["claim_id"])} · {_e(verdict)}</summary>'
             f'{prior}<small>{_e(review.get("reason", ""))}</small></details>')
    return f'<article><p>{_e(claim["statement"])} {links}</p>{audit}</article>'


def render(root, selected=None, *, route='/'):
    runs = []
    if root.is_dir():
        for folder in root.iterdir():
            if RUN_ID.fullmatch(folder.name) and not folder.is_symlink() and folder.is_dir():
                report = _read(folder, 'report.md')
                if report:
                    runs.append((folder, report))
    runs.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
    if selected and not any(folder.name == selected for folder, _ in runs):
        return None
    current = next(((folder, report) for folder, report in runs if folder.name == selected), runs[0] if runs else None)
    links = []
    for folder, report in runs:
        active = ' aria-current="page"' if current[0] == folder else ''
        links.append(f'<a href="{_e(route)}?run={folder.name}"{active}>{_e(report.splitlines()[0].removeprefix("# "))}</a>')
    menu = ''.join(links)
    content = '<section><h1>还没有科研报告</h1><p>运行一次全文科研任务后刷新此页。</p></section>'
    if current:
        folder, report = current
        data = _read(folder, 'evidence.json', {})
        claims = _read(folder, 'claims.json', [])
        reviews = {row['claim_id']: row for row in _read(folder, 'claim_reviews.json', [])}
        tasks = _read(folder, 'subagent_tasks.json', [])
        usage = _read(folder, 'usage.json', {}).get('total', {})
        records = data.get('records', {})
        ids = [identity for identity in data.get('cited_evidence_ids', []) if identity in records]
        heading = _e(report.splitlines()[0].removeprefix('# '))
        content = f'<section><h1>{heading}</h1><p class="muted">{_e(data.get("task", ""))}</p><div class="summary">'
        status = {'completed': '已完成', 'insufficient_evidence': '证据不足'}.get(data.get('status'), '已保存')
        for label in (status, f'{len(ids)} 条引用证据', f'{len(records)} 条已登记证据', f'{len(tasks)} 个子任务',
                      f'{usage.get("model_calls", 0)} 次模型调用'):
            content += f'<span>{_e(label)}</span>'
        content += '</div></section><section class="report-body"><h2>调研正文</h2>'
        conversation_id = data.get('conversation_id', '')
        if route != '/' and CONVERSATION_ID.fullmatch(conversation_id):
            content += f'<p><a href="/?conversation={conversation_id}#research">继续追问</a></p>'
        published = [claim for claim in claims if claim.get('published')]
        withheld = [claim for claim in claims if not claim.get('published')]
        if not published:
            content += '<p class="muted">本次没有可发布的科研论述。</p>'
        for heading, topics in research_claim_sections(published):
            content += f'<h3>{_e(heading)}</h3>'
            for topic, group in topics.items():
                if topic:
                    content += f'<h4 class="report-topic">{_e(topic)}</h4>'
                content += ''.join(_claim(claim, reviews, ids) for claim in group)
        content += '</section>'
        if withheld:
            content += (f'<section><details><summary>待补证或改写 · {len(withheld)} 条</summary>' +
                        ''.join(_claim(claim, reviews, ids) for claim in withheld) + '</details></section>')
        if ids:
            content += ('<section><h2>原文证据</h2>' +
                        _evidence(records, data.get('papers', {}), data.get('documents', {}), ids, folder, route) + '</section>')
        unreferenced = [eid for eid in records if eid not in ids]
        if unreferenced:
            content += ('<section><details><summary>已登记但未发布引用的证据 · ' + str(len(unreferenced)) + '</summary>'
                        + _evidence(records, data.get('papers', {}), data.get('documents', {}), unreferenced, folder, route)
                        + '</details></section>')
        if tasks:
            rows = [(item['task']['task_id'], item['task']['agent_type'], item['status'],
                     (item['result'].get('summary', '') + (' · ' + json.dumps(item['result']['error']['details'], ensure_ascii=False) if item['result'].get('error', {}).get('details') else '')) if item['result'] else '') for item in tasks]
            content += '<section><h2>子任务执行</h2>' + _table(['编号', '角色', '状态', '结果'], rows) + '</section>'
        queries = data.get('queries', [])
        if queries:
            content += '<section><h2>外部检索</h2>' + _table(
                ['来源', '检索内容', '状态', '命中'], [(item['source'], item['query'] + (' → ' + item['effective_query'] if item.get('effective_query') and item['effective_query'] != item['query'] else ''), item['status'],
                                                      len(item.get('paper_ids', []))) for item in queries]) + '</section>'
        trace = _read(folder, 'execution_trace.jsonl', [])
        if trace:
            rows = [(event['sequence'], event['actor'], event['event'], event.get('tool', ''),
                     event.get('error_code') or ('成功' if event.get('ok') else ''))
                    for event in trace]
            replay = f'<p><a href="/?run={folder.name}#workflow">在工作台查看各步骤输入与输出</a></p>' if route != '/' else ''
            content += ('<section>' + replay + '<details><summary>完整执行轨迹</summary>' +
                        _table(['顺序', '执行者', '事件', '工具', '结果'], rows) + '</details></section>')
        content += f'<section><details><summary>完整报告文本</summary><pre>{_e(report)}</pre></details></section>'
    back = ' <a style="margin-left:1rem;font-size:.9em" href="/">返回工作台</a>' if route != '/' else ''
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>ResearchAgent · 科研报告</title><style>{CSS}</style>'
            f'<header>ResearchAgent · 科研报告{back}</header><main><aside><h2>研究任务</h2><nav aria-label="研究任务">'
            f'{menu}</nav></aside><div>{content}</div></main></html>')


def serve(root, port):
    root = Path(root).resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            selection, asset = (query.get(key, [None])[0] for key in ('run', 'asset'))
            if url.path == '/' and asset:
                figure = read_figure_asset(root, selection, asset)
            else:
                page = render(root, selection) if url.path == '/' else None
                figure = (page.encode('utf-8'), 'text/html; charset=utf-8') if page is not None else None
            if figure is None:
                self.send_error(404)
                return
            payload, content_type = figure
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Security-Policy', "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'ResearchAgent reports: http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports-root', default='workspace/reports')
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    try:
        serve(args.reports_root, args.port)
    except KeyboardInterrupt:
        pass
