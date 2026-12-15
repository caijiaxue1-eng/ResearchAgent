"""Rank an authorized slice of one collection through a common search interface."""
from math import isfinite

from .fusion import reciprocal_rank_fusion
from .lexical import BM25
from .models import SearchResult
from .vector_store import VectorIndex


class Retriever:
    def __init__(self, *, mode='bm25', embedder=None, reranker=None):
        if mode not in ('bm25', 'dense', 'hybrid'):
            raise ValueError(f'Unknown retrieval mode: {mode}')
        if mode != 'bm25' and embedder is None:
            raise ValueError('Dense and hybrid retrieval require an embedder')
        self.mode = mode
        self.embedder = embedder
        self.reranker = reranker
        self.lexical_indexes = {}
        self.vector_indexes = {}

    def search(self, query, collection, *, documents, required_filters, top_k=5, filters=None):
        """Apply trusted scope and optional user filters before any indexing or model scoring."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError('Retrieval top_k must be a positive integer')
        if not query.strip():
            return []
        scope = [*required_filters.items(), *(filters or {}).items()]
        eligible = [doc for doc in documents if doc.collection == collection and all(
            key in doc.metadata and doc.metadata[key] == value for key, value in scope)]
        if not eligible:
            return []
        by_id = {doc.id: doc for doc in eligible}
        if len(eligible) != len(by_id):
            raise ValueError('Retrieval document IDs must be distinct within the eligible slice')
        rankings = []
        candidate_count = max(20, 4 * top_k)
        if self.mode in ('bm25', 'hybrid'):
            if collection not in self.lexical_indexes:
                self.lexical_indexes[collection] = BM25()
            rankings.append(self.lexical_indexes[collection].rank(query, eligible)[:candidate_count])
        if self.mode in ('dense', 'hybrid'):
            if collection not in self.vector_indexes:
                self.vector_indexes[collection] = VectorIndex(self.embedder)
            rankings.append(self.vector_indexes[collection].rank(query, eligible)[:candidate_count])
        ranked = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else rankings[0]
        if self.reranker is not None and ranked:
            shortlisted = [identity for identity, _ in ranked[:candidate_count]]
            scores = self.reranker.score(query, [by_id[identity].text for identity in shortlisted])
            if not all(isfinite(score) for score in scores):
                raise ValueError('Reranker scores must be finite')
            ranked = sorted(zip(shortlisted, scores, strict=True), key=lambda row: row[1], reverse=True)
        return [SearchResult(by_id[identity], score) for identity, score in ranked[:top_k]]
