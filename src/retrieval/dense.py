"""Dense retrieval: sentence-transformer embeddings with a FAISS index (flat or HNSW)."""
from functools import lru_cache

import faiss
import numpy as np

import config


@lru_cache(maxsize=4)
def get_encoder(name=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name or config.EMBEDDING_MODEL, device="cpu")


def _prefix(model_name, texts, is_query):
    if "bge" in model_name and is_query:   # BGE models expect an instruction prefix for queries
        return ["Represent this sentence for searching relevant passages: " + t for t in texts]
    return texts


class DenseIndex:
    def __init__(self, model_name=None, index_type=None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.index_type = index_type or config.DENSE_INDEX
        self.encoder = get_encoder(self.model_name)
        self.dim = self.encoder.get_sentence_embedding_dimension()
        self.index = self._new_index()
        self.ids = []
        self.vectors = np.zeros((0, self.dim), dtype="float32")   # kept for exact re-scoring / rebuilding

    def _new_index(self):
        if self.index_type == "hnsw":
            idx = faiss.IndexHNSWFlat(self.dim, config.HNSW_M, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efSearch = config.HNSW_EF_SEARCH
            return idx
        return faiss.IndexFlatIP(self.dim)

    def encode(self, texts, is_query=False, batch_size=32):
        texts = _prefix(self.model_name, list(texts), is_query)
        v = self.encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return v.astype("float32")

    def add(self, ids, texts, vectors=None):
        v = self.encode(texts) if vectors is None else vectors
        self.index.add(v)
        self.ids.extend(ids)
        self.vectors = np.vstack([self.vectors, v])

    def search(self, query, k=10, allowed=None):
        q = self.encode([query], is_query=True)
        kk = len(self.ids) if allowed is not None else min(k, len(self.ids))
        scores, idx = self.index.search(q, max(1, kk))
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            cid = self.ids[i]
            if allowed is None or cid in allowed:
                out.append((cid, float(s)))
            if len(out) >= k:
                break
        return out
