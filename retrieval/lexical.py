"""Unicode-aware tokenization and BM25 ranking."""
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from math import log1p


LATIN = re.compile(r'[a-z0-9]+(?:[_.-][a-z0-9]+)*')
CJK = re.compile(r'[\u3400-\u9fff]+')
STOP_WORDS = frozenset({'a', 'an', 'the', 'and', 'with', 'for', 'from', 'of', 'to', 'in', 'is'})


def tokenize(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    tokens = [match for match in LATIN.findall(normalized) if match not in STOP_WORDS]
    for segment in CJK.findall(normalized):
        tokens.extend(segment[i:i + 2] for i in range(max(1, len(segment) - 1)))
    return tokens


def _counts(text):
    frequencies = Counter(tokenize(text))
    return frequencies, sum(frequencies.values())


class BM25:
    def __init__(self):
        self.counts = lru_cache(maxsize=2048)(_counts)

    def rank(self, query, documents):
        terms = sorted(set(tokenize(query)))
        if not documents or not terms:
            return []
        rows = [self.counts(document.text) for document in documents]
        total = len(rows)
        average_length = sum(length for _, length in rows) / total or 1
        df = Counter(term for frequencies, _ in rows for term in terms if term in frequencies)
        weights = {term: log1p((total - n + 0.5) / (n + 0.5)) for term, n in df.items()}
        ranked = []
        for document, (frequencies, length) in zip(documents, rows, strict=True):
            norm = 1.2 * (0.25 + 0.75 * length / average_length)
            score = sum(weights[term] * 2.2 * frequencies[term] / (frequencies[term] + norm)
                        for term in terms if frequencies[term])
            if score:
                ranked.append((document.id, score))
        return sorted(ranked, key=lambda row: row[1], reverse=True)
