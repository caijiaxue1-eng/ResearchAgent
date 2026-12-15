"""Load BGE-M3 locally and compute its normalized dense CLS embeddings."""


def load_model(name, *, device, allow_download, classifier=False):
    try:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ValueError('Install requirements-retrieval.txt to use BGE retrieval or reranking') from exc
    try:
        options = {'local_files_only': not allow_download, 'trust_remote_code': False}
        tokenizer = AutoTokenizer.from_pretrained(name, **options)
        model_class = AutoModelForSequenceClassification if classifier else AutoModel
        model = model_class.from_pretrained(name, **options).to(device).eval()
    except (ValueError, OSError, RuntimeError, AssertionError, ImportError) as exc:
        raise ValueError(f'Unable to load {name} on {device}. Check the model path, device, and installed dependencies. '
                         'To download model files, add --retrieval-allow-download.') from exc
    return torch, tokenizer, model


class BGEEmbedding:
    def __init__(self, model, *, device, allow_download):
        self.torch, self.tokenizer, self.model = load_model(model, device=device, allow_download=allow_download)
        self.device = device

    def encode(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=1024,
                                return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            hidden = self.model(**inputs, return_dict=True).last_hidden_state[:, 0]
            dense = self.torch.nn.functional.normalize(hidden.float(), p=2, dim=1)
        return dense.cpu().tolist()
