from hashlib import sha256
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Dataset = Literal['research', 'fixture']
MemoryType = Literal['semantic', 'episodic', 'procedural']
Status = Literal['active', 'superseded', 'invalidated']
Namespace = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$')]
RunID = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$')]
StablePaperID = Annotated[str, StringConstraints(pattern=(
    r'^(arxiv:(\d{4}\.\d{4,5}|[A-Za-z][A-Za-z.\-]*/\d{7})v[1-9][0-9]*|fixture:[a-z0-9][a-z0-9.-]{0,79}|doi:10\.\d{4,9}/[^\s<>?#]+|openalex:W[0-9]+)$'))]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Digest = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]


class _TypedModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class MemorySource(_TypedModel):
    dataset: Dataset
    source_run_id: RunID
    source_type: Literal['abstract', 'fulltext', 'task_run', 'tool_observation']
    stable_source_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]
    evidence_hash: Digest
    provider: Label | None = None
    original_paper_id: Annotated[str, StringConstraints(pattern=r'^P[1-9][0-9]*$')] | None = None
    verification: Literal['recorded', 'abstract_match', 'fulltext_match', 'run_record', 'observed_search'] = 'recorded'


VERIFICATION_BY_TYPE = {'abstract': 'abstract_match', 'fulltext': 'fulltext_match', 'task_run': 'run_record',
                        'tool_observation': 'observed_search'}


class SemanticPayload(_TypedModel):
    memory_type: Literal['semantic']
    paper_id: StablePaperID
    evidence_type: Literal['abstract', 'fulltext'] = 'abstract'
    quote: Text
    document_hash: Digest | None = None
    parser_version: Label | None = None
    page_number: int | None = Field(default=None, ge=1)
    section: Label | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=1)
    quote_hash: Digest | None = None

    @model_validator(mode='after')
    def check_location(self):
        fields = (self.document_hash, self.parser_version, self.page_number, self.start_offset, self.end_offset, self.quote_hash)
        if self.evidence_type == 'abstract':
            if any(value is not None for value in (*fields, self.section)):
                raise ValueError('Abstract evidence has no PDF location')
        elif (any(value is None for value in fields) or self.end_offset - self.start_offset != len(self.quote)
              or self.quote_hash != evidence_digest(self.quote)):
            raise ValueError('Fulltext evidence requires a matching quote hash and physical page span')
        return self


class EpisodicPayload(_TypedModel):
    memory_type: Literal['episodic']
    source_run_id: RunID
    task: Text
    outcome: Literal['completed', 'failed']
    tools_used: list[Label] = Field(default_factory=list, max_length=64)
    skills_used: list[Label] = Field(default_factory=list, max_length=64)
    model_calls: int | None = Field(default=None, ge=0)
    subagent_tasks: int | None = Field(default=None, ge=0)
    cited_papers: int | None = Field(default=None, ge=0)


class ProceduralPayload(_TypedModel):
    memory_type: Literal['procedural']
    tool_name: Label
    backend: Label
    applicable_when: Label
    strategy: Text
    outcome: Literal['observed'] = 'observed'


MemoryPayload = Annotated[SemanticPayload | EpisodicPayload | ProceduralPayload, Field(discriminator='memory_type')]


def evidence_digest(text: str):
    return sha256(text.encode('utf-8')).hexdigest()


class MemoryDraft(_TypedModel):
    title: Label
    content: Text
    tags: list[Label] = Field(default_factory=list, max_length=16)
    payload: MemoryPayload
    sources: list[MemorySource] = Field(min_length=1, max_length=64)

    @model_validator(mode='after')
    def check_provenance_fields(self):
        payload = self.payload
        for source in self.sources:
            if source.verification != 'recorded' and (
                source.provider is None or VERIFICATION_BY_TYPE[source.source_type] != source.verification
            ):
                raise ValueError('The source verification and provider must match the source type')
        if isinstance(payload, SemanticPayload):
            dataset = 'fixture' if payload.paper_id.startswith('fixture:') else 'research'
            for source in self.sources:
                if (source.dataset != dataset or source.source_type != payload.evidence_type
                        or source.stable_source_id != payload.paper_id
                        or source.evidence_hash != evidence_digest(payload.quote)):
                    raise ValueError('Semantic sources must match the paper ID, dataset and quote digest')
        elif isinstance(payload, EpisodicPayload):
            for source in self.sources:
                if (source.source_type != 'task_run' or source.source_run_id != payload.source_run_id
                        or source.stable_source_id != 'run:' + payload.source_run_id):
                    raise ValueError('Episodic sources must match the recorded run')
        elif any(source.source_type != 'tool_observation' for source in self.sources):
            raise ValueError('Procedural memories require tool observations')
        return self


class MemoryRecord(MemoryDraft):
    sources: list[MemorySource] = Field(min_length=1)
    memory_id: str
    namespace: Namespace
    status: Status
    created_at: str
    updated_at: str
    observation_count: int = Field(ge=1)
