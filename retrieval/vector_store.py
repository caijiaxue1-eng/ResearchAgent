"""Bounded embedding cache and exact cosine ranking for small research collections."""
from array import array
from collections import OrderedDict
from hashlib import sha256
from math import hypot, isfinite
from typing import Protocol


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


def _unit(values):
    norm = hypot(*values)
    if not norm or not isfinite(norm):
        raise ValueError('Embedding must be finite and nonzero')
    return array('f', (value / norm for value in values))


class VectorIndex:
    def __init__(self, embedder: Embedder, *, cache_size=2048, batch_size=4):
        self.embedder = embedder
        self.cache_size = cache_size
        self.batch_size = batch_size
        self.cache = OrderedDict()

    def rank(self, query, documents):
        query_vector, = self.embedder.encode([query])
        direction = _unit(query_vector)
        keys = {doc.id: sha256(doc.text.encode('utf-8')).digest() for doc in documents}
        texts = {keys[doc.id]: doc.text for doc in documents}
        vectors = {}
        for key in texts:
            if key in self.cache:
                self.cache.move_to_end(key)
                vectors[key] = self.cache[key]
        missing = [key for key in texts if key not in vectors]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            output = self.embedder.encode([texts[key] for key in batch])
            for key, values in zip(batch, output, strict=True):
                vector = _unit(values)
                if len(vector) != len(direction):
                    raise ValueError('Query and document embedding dimensions differ')
                vectors[key] = self.cache[key] = vector
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        ranked = [(doc.id, sum(q * d for q, d in zip(direction, vectors[keys[doc.id]], strict=True)))
                  for doc in documents]
        return sorted(ranked, key=lambda row: row[1], reverse=True)
