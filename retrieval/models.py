"""Text and metadata shared by retrieval collections."""
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetrievalDocument:
    id: str
    text: str
    collection: str
    metadata: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class SearchResult:
    document: RetrievalDocument
    score: float
