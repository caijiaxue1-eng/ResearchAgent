"""Configure retrieval independently of the chat model."""
from pathlib import Path

from .embedding import BGEEmbedding
from .hybrid import Retriever
from .reranker import BGEReranker


def add_arguments(parser):
    group = parser.add_argument_group('Chunk and memory retrieval')
    group.add_argument('--retrieval-mode', choices=('bm25', 'dense', 'hybrid'), help='Ranking mode (default: bm25)')
    group.add_argument('--retrieval-rerank', action='store_true', help='Rerank candidates with BGE')
    group.add_argument('--retrieval-embedding-model', metavar='MODEL', help='BGE-M3 model ID or local directory')
    group.add_argument('--retrieval-reranker-model', metavar='MODEL', help='BGE reranker model ID or local directory')
    group.add_argument('--retrieval-device', choices=('cpu', 'cuda', 'mps'), help='Model device (default: cpu)')
    group.add_argument('--retrieval-allow-download', action='store_true', help='Let Transformers download model files')


def options_for(args):
    options = {key: getattr(args, 'retrieval_' + key) for key in (
        'mode', 'rerank', 'embedding_model', 'reranker_model', 'device', 'allow_download'
    ) if getattr(args, 'retrieval_' + key)}
    for key in ('embedding_model', 'reranker_model'):
        if key in options:
            local = Path(options[key]).expanduser()
            if local.is_dir():
                options[key] = str(local.resolve())
    return options


def build_retriever(*, mode='bm25', rerank=False, embedding_model='BAAI/bge-m3',
                    reranker_model='BAAI/bge-reranker-v2-m3', device='cpu', allow_download=False):
    if mode not in ('bm25', 'dense', 'hybrid'):
        raise ValueError(f'Unknown retrieval mode: {mode}')
    model_options = {'device': device, 'allow_download': allow_download}
    embedder = BGEEmbedding(embedding_model, **model_options) if mode != 'bm25' else None
    reranker = BGEReranker(reranker_model, **model_options) if rerank else None
    return Retriever(mode=mode, embedder=embedder, reranker=reranker)
