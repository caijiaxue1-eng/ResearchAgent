"""Seed a clearly labeled fixture memory database for cross-process inspection."""
from memory.models import EpisodicPayload, MemoryDraft, MemorySource, ProceduralPayload, SemanticPayload, evidence_digest


DEMO_RUN = 'fixture-memory-run-a'


def demo_drafts():
    abstract = 'This synthetic example compares a retrieval-based memory method with an abstract summary.'
    return [
        MemoryDraft(title='合成论文：Agent memory retrieval', content='用于演示的检索式记忆证据。', tags=['agent', 'memory', '检索'],
                    payload=SemanticPayload(memory_type='semantic', paper_id='fixture:agent-memory-a', quote=abstract),
                    sources=[MemorySource(dataset='fixture', source_run_id=DEMO_RUN, source_type='abstract',
                                          stable_source_id='fixture:agent-memory-a', evidence_hash=evidence_digest(abstract))]),
        MemoryDraft(title='合成任务：Agent memory 调研', content='合成任务完成并保存引用。', tags=['memory', '任务'],
                    payload=EpisodicPayload(memory_type='episodic', source_run_id=DEMO_RUN, task='Agent memory 调研',
                                            outcome='completed', tools_used=['search_papers', 'read_paper'],
                                            skills_used=['literature-review'], model_calls=4, cited_papers=2),
                    sources=[MemorySource(dataset='fixture', source_run_id=DEMO_RUN, source_type='task_run',
                                          stable_source_id='run:' + DEMO_RUN,
                                          evidence_hash=evidence_digest('fixture task summary'))]),
        MemoryDraft(title='合成策略：Agent memory 检索式', content='一次合成检索中观察到的查询方法。', tags=['memory', '检索'],
                    payload=ProceduralPayload(memory_type='procedural', tool_name='search_papers', backend='fixture',
                                              applicable_when='Agent memory 调研', strategy='all:"agent memory"'),
                    sources=[MemorySource(dataset='fixture', source_run_id=DEMO_RUN, source_type='tool_observation',
                                          stable_source_id='fixture:search-step-1',
                                          evidence_hash=evidence_digest('all:"agent memory"'))]),
    ]


def run_demo(store):
    return store.commit_run(DEMO_RUN, demo_drafts(), extractor_version='fixture-v1')
