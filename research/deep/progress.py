"""Research-only turn policy; retain deterministic core and shared hard budgets."""
import json

from .ledger import evidence_spans


def turn_policy(manager, actor, *, scoped=False):
    ledger = manager.ledger

    def policy(state, step, max_steps):
        role = 'main' if actor == 'main' else manager.tasks[actor]['task']['agent_type']
        protected = manager.reserve_for(role)
        remaining = min(max_steps - step + 1, max(0, manager.budget.remaining - protected))
        resources = {key: max(0, ledger.budget.remaining(key)) for key in ledger.budget.limits}
        seen = ledger.seen.get(actor, set())
        registered = [eid for eid, item in ledger.evidence.items()
                      if actor == 'main' or item['extracted_by'] == actor or
                      ('evidence', item['paper_id'], eid) in seen]
        unread = [eid for eid in registered if not ledger.received_evidence(actor, eid)]
        recent = [event for event in manager.events if event['actor'] == actor and event['event'] == 'tool_result']
        last_registered = max((i for i, event in enumerate(recent)
                               if event.get('ok') and event.get('tool') in
                               ('register_evidence', 'register_evidence_span', 'register_table_evidence',
                                'register_figure_evidence')), default=-1)
        reads = sum(event.get('ok') and event.get('tool') in ('read_paper_chunk', 'read_paper', 'read_paper_table',
                                                            'read_paper_figure', 'read_adjacent_chunks')
                    for event in recent[last_registered+1:])
        note = {'role': role, 'local_calls_including_this': max_steps-step+1,
                'research_calls_including_this': remaining, 'global_calls_remaining': manager.budget.remaining,
                'finalization_reserved_calls': manager.reserve, 'reviewer_reserved_calls': protected - manager.reserve,
                'resources_remaining': resources,
                'registered_evidence_ids': registered[:40], 'unread_evidence_ids': unread[:40],
                'successful_source_reads_since_registration': reads,
                'paper_ids': list(ledger.papers)[:40] if actor == 'main' else manager.tasks[actor]['task']['paper_ids']}
        guidance = ('Use the live budget below. Use empty arrays and limitations when evidence is missing. '
                    'Do not retry an exhausted resource. ')
        allowed = None
        # Stop expanding research close to the local/global exploration limit.
        if remaining <= 1:
            guidance += 'FINAL TURN: no tools. Return the required JSON now using only evidence you have actually read. '
            allowed = set()
        elif remaining <= 3 and role == 'main' and scoped:
            guidance += 'Closing stage: read completed handoffs and their evidence, then return the report JSON. '
            allowed = {'get_subagent_result', 'read_evidence'}
        elif remaining <= 3 and role in ('main', 'reader'):
            guidance += ('Closing stage: tools for searching, fetching and reading new source passages are closed. '
                         'Register relevant already-read spans, read the registered evidence, then return JSON. '
                         'List unanswered details as limitations. ')
            allowed = {'register_evidence', 'register_evidence_span', 'register_table_evidence',
                       'register_figure_evidence', 'read_evidence'}
        elif remaining <= 2 and role == 'searcher':
            guidance += 'Finish with a valid candidate list from observed search hits; no new search. '
            allowed = {'read_paper'}
        else:
            if role == 'searcher' or (role == 'main' and not scoped):
                guidance += 'Use short arXiv queries (2-4 concepts, field syntax or an exact ID). '
            if role == 'reader' or (role == 'main' and not scoped):
                guidance += ('Use search_paper_chunks (plural). Register a relevant displayed span with register_evidence_span, '
                             'then use read_evidence. If a PDF cannot be fetched, try the assigned abstract or report the gap. ')
                if reads >= 2:
                    guidance += ('You have read sources without registering evidence. Prioritize registering relevant source spans now; '
                                 'if irrelevant, narrow the query rather than accumulating more irrelevant text. ')
            if role == 'main' and scoped:
                guidance += ('Delegate external searches and exact paper lookups to searcher. ' if ledger.providers else
                             'Use the pinned imported papers only. ')
                guidance += ('Delegate in-paper reading to reader. '
                             'Read returned evidence IDs, then assign draft claims to reviewer or synthesize within the remaining budget. ')
            elif role == 'main':
                guidance += ('For complex literature discovery delegate a focused searcher early; delegate one paper per reader. '
                             'Read returned partial evidence IDs, then synthesize. Do not consume the finalization reserve. ')
        if remaining > 1 and role in ('main', 'reader') and unread:
            guidance += 'Read every evidence ID you intend to cite using read_evidence. Batch independent reads. '
        return '[Live research progress: trusted runtime state]\n' + json.dumps(note, ensure_ascii=False) + '\n' + guidance, allowed
    return policy


def recovery_sources(ledger, limit=8, *, actors=None):
    """Return exact texts already observed in real model requests, with diverse papers first."""
    sources = {}
    for actor, seen in ledger.seen.items():
        if actors is not None and actor not in actors:
            continue
        for kind, paper, chunk in sorted(seen):
            if kind not in ('abstract', 'chunk'):
                continue
            key = (paper, chunk if kind == 'chunk' else None)
            if key in sources:
                continue
            text = ledger._chunk(paper, chunk)['text'] if chunk else ledger.paper(paper)['abstract']
            spans = evidence_spans(text)
            if spans:
                sources[key] = {'paper_id': paper, 'chunk_id': key[1], 'text': text, 'spans': spans,
                                'source_type': 'fulltext' if chunk else 'abstract'}
    ranked = sorted(sources.values(), key=lambda item: (item['source_type'] != 'fulltext', item['paper_id'], item['chunk_id'] or ''))
    # One source per paper before additional chunks, but never prefer an abstract to an available fulltext for that paper.
    first, rest, papers = [], [], set()
    for item in ranked:
        (rest if item['paper_id'] in papers else first).append(item)
        papers.add(item['paper_id'])
    return {f'R{i:03d}': item for i, item in enumerate((first + rest)[:limit], 1)}
