"""Render an audited research report independently of the Agent Loop."""
import re

from research.report import research_claim_sections

from .figures import figure_mermaid


def _plain(text):
    return re.sub(r'[\r\n]+', ' ', text).translate(str.maketrans({'<': '‹', '>': '›', '[': '［', ']': '］'}))


def render_report(ledger, prepared, reviews, minimum, dataset, *, require_review=False, detailed=False,
                  required_papers=()):
    title, candidates, limitations = prepared
    limitations = list(limitations)
    decisions = {item['claim_id']: item['verdict'] for item in reviews}
    accepted, audited = [], []
    for claim in candidates:
        verdict = decisions.get(claim['claim_id'])
        published = verdict == 'supported' or (
            verdict is None and (claim['claim_type'] == 'proposal' or not require_review))
        audited.append(claim | {'published': published, 'review_verdict': verdict or 'not_run'})
        if published:
            accepted.append(claim)
        else:
            review_status = f'经语义审查标为 {verdict}' if verdict else '缺少语义审查结论'
            limitations.append(f"{claim['claim_id']} {review_status}，已从正文移除。")
    factual = [item for item in accepted if item['claim_type'] != 'proposal']
    cited = list(dict.fromkeys(eid for item in accepted for eid in item['evidence_ids']))
    papers = list(dict.fromkeys(ledger.evidence[eid]['paper_id'] for eid in cited))
    factual_refs = {ledger.evidence[eid]['paper_id'] for item in factual for eid in item['evidence_ids']}
    factual_papers = {ledger.papers[ref].work_id for ref in factual_refs}
    missing = sorted(set(required_papers) - factual_refs)
    status = 'completed' if len(factual_papers) >= minimum and not missing else 'insufficient_evidence'
    lines = ['# ' + _plain(title), '', '> 状态 ' + status]
    if dataset == 'fixture':
        lines += ['> 离线合成样本，仅用于流程验收。']
    lines += ['> 引用标识与原文位置已检查。语义审查状态见 claims.json 和 claim_reviews.json。']
    if len(factual_papers) < minimum:
        limitations.append(f'具有当前任务证据的研究实际覆盖 {len(factual_papers)} 篇，要求至少 {minimum} 篇。')
    if missing:
        limitations.append('本轮缺少这些论文的事实证据：' + '、'.join(missing) + '。')
    lines += ['', '## 检索与文档范围', '', f'外部学术检索 {ledger.budget.used["search_requests"]} 次，'
              f'本任务打开或复用 {len(ledger.refs)} 份 PDF。全部检索式和来源记录于 evidence.json。']
    if detailed and len(papers) > 1:
        lines += ['', '## 代表文献与证据范围', '', '| 编号 | 论文 | 正文引用的原文位置 |', '| --- | --- | --- |']
        for ref in papers:
            spans = [ledger.evidence[eid] for eid in cited if ledger.evidence[eid]['paper_id'] == ref]
            pages = sorted({span['page_number'] for span in spans if span['page_number'] is not None})
            locations = ['PDF 第 ' + '、'.join(map(str, pages)) + ' 页'] if pages else []
            if any(span['evidence_type'] == 'abstract' for span in spans):
                locations.append('摘要')
            paper_title = _plain(ledger.papers[ref].title).replace('|', '｜')
            lines.append(f"| {ref} | {paper_title} | {'及'.join(locations)} |")
    for name, topics in research_claim_sections(accepted):
        if not detailed and name == '综合分析':
            name = '推断'
        lines += ['', '## ' + name, '']
        for topic, group in topics.items():
            if topic:
                lines += ['### ' + _plain(topic), '']
            for item in group:
                refs = ' '.join(f"[{ledger.evidence[eid]['paper_id']}][{eid}]" for eid in item['evidence_ids'])
                lines.append('- ' + _plain(item['statement']) + (' ' + refs if refs else ''))
            if topic:
                lines.append('')
        if lines[-1] == '':
            lines.pop()
    if limitations:
        lines += ['', '## 局限与待核实事项', '', *('- ' + _plain(note) for note in limitations)]
    if cited:
        lines += ['', '## Evidence Sources', '']
        for eid in cited:
            item = ledger.evidence[eid]
            location = (f"PDF 第 {item['page_number']} 页 · {item['section'] or '未识别章节'}"
                        if item['page_number'] else '摘要')
            if item['evidence_type'] == 'table':
                source = item['table_source']
                location = (f"PDF 第 {item['page_number']} 页 · 本页表格 {source['table_number']} · "
                            f"第 {source['row']} 行第 {source['column']} 列")
            if item['evidence_type'] == 'figure':
                source = item['figure_source']
                label = _plain(source['observation']['figure_label'] or source['target_label'] or '未编号图')
                position = '图像裁区' if source['scope'] == 'crop' else '原页截图'
                location = f"PDF 第 {item['page_number']} 页 · {label} · 视觉解读 · [{position}](figure-{eid}.png)"
                if figure_mermaid(source['observation']):
                    location += f' · [架构图 Mermaid 源文件](figure-{eid}.mmd)'
            lines.append(f"- [{eid}] {item['paper_id']} · {location} · {_plain(item['quote'])}")
        lines += ['', '## References', '']
        for ref in papers:
            p = ledger.papers[ref]
            venue = p.venue or ', '.join(p.sources)
            authors = ', '.join(p.authors[:8])
            lines.append(f'- [{ref}] {_plain(p.title)} · {_plain(authors)} · {_plain(p.published[:10])} · '
                         f'{_plain(venue)} · {p.landing_url or p.version_id}')
    return '\n'.join(lines) + '\n', status, cited, papers, audited
