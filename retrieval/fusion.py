"""Reciprocal rank fusion across heterogeneous scoring systems."""
from collections import defaultdict


def reciprocal_rank_fusion(rankings, *, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for position, (identity, _) in enumerate(ranking, 1):
            scores[identity] += 1 / (k + position)
    return sorted(scores.items(), key=lambda row: row[1], reverse=True)
