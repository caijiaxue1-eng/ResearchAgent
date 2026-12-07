from dataclasses import dataclass, field
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


PaperId = Annotated[str, StringConstraints(pattern=r'^P[1-9][0-9]*$', max_length=12)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=320)]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str
    instructions: str
    allowed_tools: tuple[str, ...]
    allowed_skills: tuple[str, ...]
    initial_skills: tuple[str, ...]
    max_steps: int = 6


@dataclass(frozen=True)
class SubAgentTask:
    task_id: str
    parent_id: str
    agent_type: str
    objective: str
    paper_ids: list[str]
    memory_ids: list[str] = field(default_factory=list)
    inputs: dict = field(default_factory=dict)


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    paper_id: PaperId
    quote: ShortText


class Finding(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    claim: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=640)]
    evidence: list[EvidenceQuote] = Field(default_factory=list, max_length=2)
    evidence_ids: list[Annotated[str, StringConstraints(pattern=r'^E[0-9]{3,7}$')]] = Field(default_factory=list, max_length=5)


class ChildAnswer(BaseModel):
    """Fields supplied by the model. IDs, status and usage come from Python."""

    model_config = ConfigDict(extra='forbid', strict=True)

    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    paper_ids: list[PaperId] = Field(max_length=10)
    findings: list[Finding] = Field(default_factory=list, max_length=8)
    limitations: list[ShortText] = Field(default_factory=list, max_length=4)
    unresolved_questions: list[ShortText] = Field(default_factory=list, max_length=4)


class SubAgentResult(ChildAnswer):
    task_id: str
    agent_type: str
    status: str
    artifact_ids: list[str] = Field(default_factory=list)
    usage: dict
