"""Dense embedding encoder E(.) – all-MiniLM-L6-v2 (Sentence-Transformers) run with ONNX Runtime.

Same model and weights as sentence-transformers/all-MiniLM-L6-v2 (384-dimensional, mean pooling,
L2-normalised), but executed with ONNX Runtime instead of PyTorch so the application stays small
enough for free cloud hosting."""
import os
import threading

import numpy as np

from . import config

MAX_SEQ_LEN = 256  # the model's maximum input length in word-piece tokens
_lock = threading.Lock()
_instance = None


class MiniLMEmbedder:
    def __init__(self, model_dir=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = model_dir or config.MODEL_DIR
        model_path = os.path.join(model_dir, "model.onnx")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Embedding model not found in {model_dir}. Run: python scripts/download_model.py")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        opts.enable_cpu_mem_arena = False      # keeps memory low enough for 512 MB hosting
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.counter = Tokenizer.from_file(tok_path)   # untruncated copy for counting tokens
        self.counter.no_truncation()
        self.counter.no_padding()
        self.tokenizer.enable_truncation(MAX_SEQ_LEN)
        self.tokenizer.enable_padding()

    def count_tokens(self, text):
        return len(self.counter.encode(text, add_special_tokens=False).ids)

    def encode(self, texts, batch_size=32):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(list(texts[i:i + batch_size]))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            summed = (hidden * mask[..., None]).sum(axis=1)
            emb = summed / np.clip(mask.sum(axis=1, keepdims=True), 1, None)
            emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
            out.append(emb.astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def get_embedder():
    global _instance
    with _lock:
        if _instance is None:
            _instance = MiniLMEmbedder()
        return _instance


class ChromaEmbeddingFunction:
    """Adapter so ChromaDB can call the encoder directly."""

    def __init__(self):
        self._emb = get_embedder()

    def __call__(self, input):  # noqa: A002 - name required by Chroma
        return [v.tolist() for v in self._emb.encode(list(input))]

    @staticmethod
    def name():
        return "all-MiniLM-L6-v2-onnx"

    def is_legacy(self):
        return False

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):  # noqa: ARG004
        return ChromaEmbeddingFunction()

    def embed_query(self, input):  # noqa: A002
        return self(input)

    def embed_documents(self, input):  # noqa: A002
        return self(input)
