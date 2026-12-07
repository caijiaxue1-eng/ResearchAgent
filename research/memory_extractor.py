"""Extract memories from validated evidence and executed actions after report publication."""
import json
import re

from pydantic import TypeAdapter, ValidationError

from memory.models import (EpisodicPayload, MemoryDraft, MemorySource, ProceduralPayload,
                           SemanticPayload, StablePaperID, evidence_digest)


VERSION = 'research-rules-v1'
_SENSITIVE = re.compile(
    r'(?i)(?:\b(?:authorization|api[-_ ]?key|password|(?:access[-_ ]?)?token|secret)\s*[:=]\s*\S+'
    r'|\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{10,}|https?://[^/\s]+:[^@/\s]+@)'
)


def _task_hint(task):
    return ' '.join(_SENSITIVE.sub('[redacted]', task).split())[:240].strip()


def _serialized(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _tool_names(runtime):
    names, batch = set(), {}
    for message in runtime['messages']:
        if message['role'] == 'assistant':
            batch = {call['id']: call['function']['name'] for call in message.get('tool_calls', [])}
        elif message['role'] == 'tool' and json.loads(message['content'])['ok']:
            name = batch.get(message['tool_call_id'])
            if name:
                names.add(name)
    return names


def extract_memories(*, run_id, task, ledger, cited_refs, runtime, children, dataset):
    provider = ledger.client.source
    hints = _task_hint(task) or '科研调研'

    def source(kind, ident, text, verification, ref=None):
        return MemorySource(dataset=dataset, source_run_id=run_id, source_type=kind, stable_source_id=ident,
                            evidence_hash=evidence_digest(text), provider=provider, original_paper_id=ref,
                            verification=verification)

    for ref in cited_refs:
        if ref not in ledger.citeable_ids():
            raise ValueError('Memory evidence was not delivered in the completed run')
        paper = ledger.papers[ref]
        ident = ('fixture:' + paper['arxiv_id'].removeprefix('fixture-')
                 if dataset == 'fixture' else 'arxiv:' + paper['arxiv_id'])
        try:
            TypeAdapter(StablePaperID).validate_python(ident)
        except ValidationError:
            continue
        abstract = (paper.get('abstract') or '').strip()
        title = paper['title'].strip()[:120]
        quote = abstract[:1000].strip()
        if not quote or not title or _SENSITIVE.search(abstract) or _SENSITIVE.search(title):
            continue
        yield MemoryDraft(
            title=title, content=quote, tags=['arXiv abstract' if dataset == 'research' else 'synthetic abstract'],
            payload=SemanticPayload(memory_type='semantic', paper_id=ident, quote=quote),
            sources=[source('abstract', ident, quote, 'abstract_match', ref)])

    tool_names = _tool_names(runtime)
    skill_names = set(runtime.get('skill_state', {}).get('active_skills', {}))
    model_calls = len(runtime['usage'])
    for entry in children.values():
        child = entry['runtime']
        if child is not None:
            tool_names.update(_tool_names(child))
            skill_names.update(child.get('skill_state', {}).get('active_skills', {}))
            model_calls += len(child['usage'])

    cited_count = len({re.sub(r'v[0-9]+$', '', ledger.papers[ref]['arxiv_id']) for ref in cited_refs})
    episode = EpisodicPayload(memory_type='episodic', source_run_id=run_id, task=hints,
                              outcome='completed', tools_used=sorted(tool_names)[:64],
                              skills_used=sorted(skill_names)[:64], model_calls=model_calls,
                              subagent_tasks=len(children), cited_papers=cited_count)
    yield MemoryDraft(title=f'已完成调研 {hints}'[:120], content=hints, tags=['research run', '调研'],
                      payload=episode,
                      sources=[source('task_run', 'run:' + run_id, _serialized(episode.model_dump()), 'run_record')])

    for index, event in enumerate(ledger.queries, start=1):
        query = event['query']
        if (event['status'] != 'ok' or not set(event['paper_ids']).intersection(cited_refs)
                or _SENSITIVE.search(query)):
            continue
        strategy = ' '.join(query.split())
        yield MemoryDraft(
            title=f'已执行检索式 {strategy}'[:120], content=strategy, tags=['arXiv search', '检索'],
            payload=ProceduralPayload(memory_type='procedural', tool_name='search_papers',
                                      backend=provider, applicable_when='arXiv literature search', strategy=strategy),
            sources=[source('tool_observation', f'search:{index}', _serialized(event), 'observed_search')])
