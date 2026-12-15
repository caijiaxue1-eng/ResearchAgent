"""Extract verified research and workflow memories from published evidence."""
import re

from pydantic import TypeAdapter, ValidationError

from memory.models import (EpisodicPayload, MemoryDraft, MemorySource, ProceduralPayload, SemanticPayload,
                           StablePaperID, evidence_digest)
from research.memory_extractor import _SENSITIVE, _serialized, _task_hint


def fulltext_drafts(ledger, cited, run_id, dataset):
    for eid in cited:
        item = ledger.check_record(ledger.evidence[eid])
        if item.evidence_type in ('table', 'figure'):
            continue
        paper = ledger.papers[item.paper_id]
        quote, title = item.quote, paper.title.strip()[:120]
        if (not title or quote != quote.strip() or _SENSITIVE.search(quote) or _SENSITIVE.search(title)):
            continue
        try:
            version = TypeAdapter(StablePaperID).validate_python(item.version_id)
        except ValidationError:
            if dataset != 'research' or not paper.openalex_id or not re.fullmatch(r'W[0-9]+', paper.openalex_id):
                continue
            # An OpenAlex ID locates the work; a full-text quote remains bound to its PDF hash.
            version = 'openalex:' + paper.openalex_id
        location = {}
        if item.evidence_type == 'fulltext':
            location = dict(document_hash=item.document_hash, parser_version=item.parser, page_number=item.page_number,
                            section=item.section, start_offset=item.start_offset, end_offset=item.end_offset,
                            quote_hash=item.content_hash)
        yield MemoryDraft(title=title, content=quote, tags=[item.section or item.evidence_type, 'research'],
                          payload=SemanticPayload(memory_type='semantic', paper_id=version,
                                                  evidence_type=item.evidence_type, quote=quote, **location),
                          sources=[MemorySource(dataset=dataset, source_run_id=run_id, source_type=item.evidence_type,
                                                stable_source_id=version, evidence_hash=item.content_hash,
                                                provider=paper.sources[0],
                                                original_paper_id=item.paper_id,
                                                verification=item.evidence_type + '_match')])


def workflow_drafts(ledger, refs, run_id, dataset, task, *, tools, skills, model_calls, task_count):
    sources = dict.fromkeys(source for paper in ledger.papers.values() for source in paper.sources)
    backends = ','.join(ledger.providers or sources) or 'local'
    hint = _task_hint(task) or '科研调研'
    episode = EpisodicPayload(memory_type='episodic', source_run_id=run_id, task=hint,
                              outcome='completed', tools_used=sorted(tools)[:64], skills_used=sorted(skills)[:64],
                              model_calls=model_calls, subagent_tasks=task_count,
                              cited_papers=len({ledger.papers[ref].work_id for ref in refs}))
    yield MemoryDraft(title=f'已完成调研 {hint}'[:120], content=hint, tags=['调研', '已完成任务'],
                      payload=episode, sources=[MemorySource(
                          dataset=dataset, source_run_id=run_id, source_type='task_run', stable_source_id='run:' + run_id,
                          evidence_hash=evidence_digest(_serialized(episode.model_dump())), provider=backends,
                          verification='run_record')])
    for index, event in enumerate(ledger.queries, 1):
        query = event['query']
        if (event['status'] != 'ok' or event.get('tool', 'search_papers') != 'search_papers'
                or not set(event['paper_ids']).intersection(refs) or _SENSITIVE.search(query)):
            continue
        mode = event.get('options', {}).get('mode', 'keyword')
        strategy = ' '.join(query.split())
        payload = ProceduralPayload(memory_type='procedural', tool_name='search_papers', backend=event['source'],
                                    applicable_when=f'学术文献检索 {mode}', strategy=strategy)
        yield MemoryDraft(title=f'已执行检索式 {strategy}'[:120], content=strategy, tags=['检索', mode],
                          payload=payload, sources=[MemorySource(
                              dataset=dataset, source_run_id=run_id, source_type='tool_observation',
                              stable_source_id=f'search:{index}', evidence_hash=evidence_digest(_serialized(event)),
                              provider=event['source'], verification='observed_search')])
