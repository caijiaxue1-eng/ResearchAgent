"""Pluggable estimators for serialized Chat Completions input."""
from typing import Protocol


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


class Utf8TokenCounter:
    """A portable heuristic for compatible models with unknown tokenizers."""

    name = 'utf8-bytes/3'

    def count(self, text: str) -> int:
        return (len(text.encode('utf-8')) + 2) // 3


class TiktokenCounter:
    def __init__(self, encoding):
        try:
            import tiktoken
        except ImportError as exc:
            raise ValueError('Install tiktoken before using --tokenizer') from exc
        self._encoding = tiktoken.get_encoding(encoding)
        self.name = f'tiktoken:{encoding}'

    def count(self, text: str) -> int:
        return len(self._encoding.encode_ordinary(text))
