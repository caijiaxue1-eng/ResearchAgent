import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.models import MemoryDraft
from memory.store import MemoryStore
from retrieval import RetrievalDocument, Retriever
from retrieval.evaluate import _metrics
from retrieval.fusion import reciprocal_rank_fusion
from test_memory_store import arxiv_record


class SpyEncoder:
    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return [[0.1, 1.0] if 'unrelated' in text else [1.0, 0.1] for text in texts]


class SpyReranker:
    def __init__(self):
        self.texts = []

    def score(self, query, texts):
        self.texts.extend(texts)
        return [1.0 if 'preferred' in text else 0.0 for text in texts]


class RetrievalTests(unittest.TestCase):
    def test_collection_scope_filter_and_rerank_before_top_k(self):
        encoder, scorer = SpyEncoder(), SpyReranker()
        engine = Retriever(mode='hybrid', embedder=encoder, reranker=scorer)
        documents = [
            RetrievalDocument('C001', 'retrieval', 'paper_chunks', {'paper_id': 'P1', 'section': 'methods'}),
            RetrievalDocument('C002', 'preferred approach', 'paper_chunks', {'paper_id': 'P1', 'section': 'methods'}),
            RetrievalDocument('C001', 'outside paper', 'paper_chunks', {'paper_id': 'P2', 'section': 'methods'}),
            RetrievalDocument('C003', 'outside section', 'paper_chunks', {'paper_id': 'P1', 'section': 'results'}),
            RetrievalDocument('M001', 'outside collection', 'memories', {'paper_id': 'P1', 'section': 'methods'}),
        ]
        hits = engine.search('retrieval', 'paper_chunks', documents=documents, required_filters={'paper_id': 'P1'},
                             top_k=1, filters={'section': 'methods'})
        self.assertEqual([hit.document.id for hit in hits], ['C002'])
        self.assertEqual(set(encoder.texts), {'retrieval', 'preferred approach'})
        self.assertEqual(set(scorer.texts), {'retrieval', 'preferred approach'})
        self.assertEqual(engine.search('retrieval', 'paper_chunks', documents=documents,
                                       required_filters={'paper_id': 'P1'}, filters={'paper_id': 'P2'}), [])

    def test_vector_cache_distinguishes_identical_chunk_ids_and_collections(self):
        encoder = SpyEncoder()
        engine = Retriever(mode='dense', embedder=encoder)
        for collection, identity, text in [('paper_chunks', 'C001', 'first context'),
                                           ('paper_chunks', 'C001', 'second context'),
                                           ('memories', 'M001', 'first context'),
                                           ('paper_chunks', 'C001', 'first context')]:
            docs = [RetrievalDocument(identity, text, collection, {'view': 'allowed'})]
            hit, = engine.search('question', collection, documents=docs, required_filters={'view': 'allowed'})
            self.assertEqual(hit.document.text, text)
        self.assertEqual(encoder.texts.count('first context'), 2)
        self.assertEqual(encoder.texts.count('second context'), 1)

    def test_rrf_uses_rank_and_metrics_use_graded_labels(self):
        ranked = reciprocal_rank_fusion([[('first', 999), ('shared', 2)], [('second', 20), ('shared', 10)]])
        self.assertEqual(ranked[0][0], 'shared')
        metrics = _metrics(['irrelevant', 'low'], {'low': 1, 'high': 2}, 2)
        self.assertEqual(metrics['recall_at_k'], 0.5)
        self.assertEqual(metrics['mrr_at_k'], 0.5)
        self.assertLess(metrics['ndcg_at_k'], 0.2)

    def test_memory_permissions_apply_before_encoding_and_after_invalidation(self):
        encoder = SpyEncoder()
        engine = Retriever(mode='dense', embedder=encoder)

        def record(label, verified=True):
            data = arxiv_record('run-' + label.replace(' ', '-'), quote=label).model_dump()
            if verified:
                data['sources'][0].update(provider='arxiv', verification='abstract_match', original_paper_id='P1')
            return MemoryDraft.model_validate(data)

        with TemporaryDirectory() as location:
            path = Path(location) / 'memory.sqlite'
            store = MemoryStore(path, namespace='authorized', retriever=engine)
            verified = store.upsert(record('allowed passage'))
            store.upsert(record('unverified passage', verified=False))
            revoked = store.upsert(record('withdrawn passage'))
            store.set_status(revoked, 'invalidated')
            MemoryStore(path, namespace='outside').upsert(record('outside namespace'))
            hits = store.ranked('question', verified_only=True, memory_type='semantic')
            self.assertEqual([hit.memory_id for hit in hits], [verified])
            encoder_inputs = '\n'.join(encoder.texts)
            for absent in ('unverified passage', 'withdrawn passage', 'outside namespace'):
                self.assertNotIn(absent, encoder_inputs)

            original_search = engine.search

            def invalidate_during_search(*args, **kwargs):
                hits = original_search(*args, **kwargs)
                store.set_status(verified, 'invalidated')
                return hits

            engine.search = invalidate_during_search
            self.assertEqual(store.ranked('question', verified_only=True), [])
