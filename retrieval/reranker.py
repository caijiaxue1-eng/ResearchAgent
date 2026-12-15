"""Reranker protocol and BGE cross-encoder for query/passage pairs."""
from typing import Protocol

from .embedding import load_model


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class BGEReranker:
    def __init__(self, model, *, device, allow_download):
        self.torch, self.tokenizer, self.model = load_model(
            model, device=device, allow_download=allow_download, classifier=True)
        self.device = device

    def score(self, query, texts):
        scores = []
        for start in range(0, len(texts), 4):
            passages = texts[start:start + 4]
            inputs = self.tokenizer([query] * len(passages), passages, padding=True, truncation=True,
                                    max_length=1024, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs, return_dict=True).logits
            if logits.shape != (len(passages), 1):
                raise ValueError('BGE reranker requires one relevance logit per query/passage pair')
            scores.extend(logits[:, 0].float().cpu().tolist())
        return scores
