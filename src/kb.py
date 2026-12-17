"""Knowledge base: document ingestion, indexes and search strategies."""
import pickle
import re
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import joblib

import config
from src.classifier import doc_text_for_classification
from src.dedup import DuplicateDetector
from src.extract import extract_dates, extract_relations, named_entities, years_in, companies_in
from src.loaders import load_document
from src.preprocess import chunk_text
from src.retrieval.bm25 import BM25
from src.retrieval.dense import DenseIndex
from src.retrieval.graph import RelationGraph
from src.retrieval.lexical import TfidfIndex
from src.router import RuleRouter, plan_for


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANKER_MODEL, device="cpu")


def rrf(ranked_lists, weights=None, k=None):
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    k = config.RRF_K if k is None else k
    weights = weights or [1.0] * len(ranked_lists)
    fused = defaultdict(float)
    for lst, w in zip(ranked_lists, weights):
        for rank, (cid, _) in enumerate(lst, start=1):
            fused[cid] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


class KnowledgeBase:
    def __init__(self, embedding_model=None, index_type=None, chunk_size=None):
        self.chunk_size = chunk_size or config.CHUNK_SIZE_WORDS
        self.docs = {}            # doc_id -> metadata
        self.chunks = {}          # chunk_id -> {text, doc_id, dates, years, entities, ...}
        self.bm25 = BM25()
        self.tfidf = TfidfIndex()
        self.dense = DenseIndex(embedding_model, index_type)
        self.graph = RelationGraph()
        self.dedup = DuplicateDetector()
        self.router = RuleRouter()
        self.learned_router = None
        clf_path = config.MODELS_DIR / "doc_classifier.joblib"
        self.doc_classifier = joblib.load(clf_path) if clf_path.exists() else None
        self.ingest_log = []

    # ------------------------------------------------------------------ ingestion
    def ingest(self, path, meta=None, skip_duplicates=True, run_ner=True):
        t0 = time.time()
        path = Path(path)
        meta = dict(meta or {})
        doc = load_document(path)
        doc_id = meta.get("doc_id") or path.stem
        text = doc["text"]
        doc_companies = companies_in(text[:3000])
        dup = self.dedup.check(doc_id, text, companies=doc_companies)
        if dup["status"] == "exact_duplicate" and skip_duplicates:
            r = {"doc_id": doc_id, "status": "skipped (exact duplicate)", "duplicate_of": dup["of"]}
            self.ingest_log.append(r)
            return r
        self.dedup.add(doc_id, text, dup, companies=doc_companies)

        date = meta.get("date") or doc.get("date") or ""
        dates = extract_dates(text[:3000])
        if not date and dates:
            date = dates[0]
        source = meta.get("source") or self._guess_source(text, path)
        event = None
        if self.doc_classifier is not None:
            event = self.doc_classifier.predict([doc_text_for_classification((meta.get("title") or doc["title"]) + ". " + text)])[0]
        regulator = "European Commission" if "Commission" in source else ("UK CMA" if "CMA" in source else source)
        companies = companies_in(text[:5000])
        self.docs[doc_id] = {
            "doc_id": doc_id, "title": meta.get("title") or doc["title"], "date": date, "source": source,
            "format": doc["format"], "path": str(path), "deal_id": meta.get("deal_id", ""),
            "url": meta.get("url") or doc.get("url", ""), "predicted_event": event, "gold_event": meta.get("event_label"),
            "duplicate_status": dup["status"], "duplicate_of": dup["of"], "duplicate_similarity": dup["similarity"],
            "companies": companies, "n_words": len(text.split()), "synthetic": str(meta.get("synthetic", "False")) == "True",
        }
        new_ids, new_texts = [], []
        for i, ch in enumerate(chunk_text(text, size=self.chunk_size)):
            cid = f"{doc_id}#{i}"
            ch_dates = extract_dates(ch)
            rels = extract_relations(ch, source_regulator=regulator)
            self.chunks[cid] = {
                "chunk_id": cid, "doc_id": doc_id, "text": ch, "doc_date": date, "dates": ch_dates,
                "years": sorted(set(years_in(ch)) | ({int(date[:4])} if date[:4].isdigit() else set())),
                "entities": named_entities(ch) if run_ner else [], "relations": rels,
                "source": source, "deal_id": meta.get("deal_id", ""),
            }
            self.graph.add(cid, ch, rels)
            new_ids.append(cid); new_texts.append(ch)
        # incremental index updates
        self.bm25.add(new_ids, new_texts)
        self.tfidf.add(new_ids, new_texts)
        self.dense.add(new_ids, new_texts)
        r = {"doc_id": doc_id, "status": "added", "chunks": len(new_ids), "event": event,
             "duplicate": dup["status"], "duplicate_of": dup["of"], "similarity": dup["similarity"],
             "seconds": round(time.time() - t0, 2)}
        self.ingest_log.append(r)
        return r

    @staticmethod
    def _guess_source(text, path):
        t = text[:2000]
        if "European Commission" in t or "Commission" in t[:400]:
            return "European Commission"
        if "CMA" in t or "Competition and Markets Authority" in t:
            return "UK CMA"
        return "uploaded document"

    # ------------------------------------------------------------------ search
    def _single(self, name, query, k, allowed=None):
        if name == "bm25":
            return self.bm25.search(query, k, allowed)
        if name == "tfidf":
            return self.tfidf.search(query, k, allowed)
        if name == "dense":
            return self.dense.search(query, k, allowed)
        if name == "graph":
            return self.graph.search(query, k, allowed)
        raise ValueError(name)

    def allowed_chunks(self, include_synthetic=False):
        return {cid for cid, c in self.chunks.items() if include_synthetic or not self.docs[c["doc_id"]]["synthetic"]}

    def temporal_rerank(self, query, ranked):
        """Boost chunks whose dates match years/months in the query; keep the rest as fallback."""
        q_years = set(years_in(query))
        if not q_years:
            return ranked
        boosted = []
        for cid, s in ranked:
            c_years = set(self.chunks[cid]["years"])
            boosted.append((cid, s * (2.0 if c_years & q_years else 1.0)))
        return sorted(boosted, key=lambda x: -x[1])

    def rerank(self, query, ranked, k):
        if not ranked:
            return ranked
        model = get_reranker()
        cands = ranked[: max(k * 3, 10)]
        scores = model.predict([(query, self.chunks[c]["text"]) for c, _ in cands], show_progress_bar=False)
        return sorted(zip([c for c, _ in cands], [float(s) for s in scores]), key=lambda x: -x[1])

    def search(self, query, strategy=None, k=None, include_synthetic=False, rerank=None, return_trace=False,
               restrict=None):
        """restrict = optional set of chunk ids (metadata filter, e.g. only CMA chunks in a multi-hop sub-query)."""
        strategy = strategy or config.DEFAULT_STRATEGY
        k = k or config.TOP_K
        rerank = config.USE_RERANKER if rerank is None else rerank
        allowed = None if include_synthetic else self.allowed_chunks(False)
        if restrict is not None:
            allowed = set(restrict) if allowed is None else allowed & set(restrict)
        trace = {"strategy": strategy}
        if strategy in ("bm25", "tfidf", "dense", "graph"):
            res = self._single(strategy, query, k, allowed)
        elif strategy == "hybrid":
            lists = [self._single(n, query, config.CANDIDATE_K, allowed) for n in ("bm25", "dense")]
            res = rrf(lists)
            if rerank:
                res = self.rerank(query, res, k)
            res = res[:k]
        elif strategy in ("adaptive", "adaptive_bert"):
            router = self.learned_router if (strategy == "adaptive_bert" and self.learned_router) else self.router
            intent = router.predict(query)
            plan = plan_for(intent)
            depth = int(config.CANDIDATE_K * plan["depth"])
            lists = [self._single(n, query, depth, allowed) for n in plan["retrievers"]]
            res = rrf(lists, plan["weights"])
            if plan["date_filter"]:
                res = self.temporal_rerank(query, res)
            if rerank and intent != "exact":            # exact matches should not be re-ordered by meaning
                res = self.rerank(query, res, k)
            kk = int(k * plan["depth"]) if intent == "contradiction" else k
            res = res[:kk]
            trace.update({"intent": intent, "router": router.name, "plan": plan})
        else:
            raise ValueError(strategy)
        return (res, trace) if return_trace else res

    def hits(self, ranked):
        out = []
        for cid, score in ranked:
            c = self.chunks[cid]; d = self.docs[c["doc_id"]]
            out.append({"chunk_id": cid, "doc_id": c["doc_id"], "score": round(score, 4), "text": c["text"],
                        "date": d["date"], "source": d["source"], "title": d["title"], "url": d["url"],
                        "synthetic": d["synthetic"]})
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, path=None):
        path = Path(path or config.INDEX_DIR / "kb.pkl")
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if k not in ("dense", "doc_classifier", "learned_router")}
        state["dense_state"] = {"model_name": self.dense.model_name, "index_type": self.dense.index_type,
                                "ids": self.dense.ids, "vectors": self.dense.vectors}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path=None):
        path = Path(path or config.INDEX_DIR / "kb.pkl")
        with open(path, "rb") as f:
            state = pickle.load(f)
        ds = state.pop("dense_state")
        kb = cls.__new__(cls)
        kb.__dict__.update(state)
        kb.dense = DenseIndex(ds["model_name"], ds["index_type"])
        if len(ds["ids"]):
            kb.dense.add(ds["ids"], None, vectors=ds["vectors"])
        clf_path = config.MODELS_DIR / "doc_classifier.joblib"
        kb.doc_classifier = joblib.load(clf_path) if clf_path.exists() else None
        kb.learned_router = None
        kb.load_learned_router()
        return kb

    def load_learned_router(self):
        """Attach the fine-tuned BERT router (strategy 'adaptive_bert') if it has been trained."""
        if (config.MODELS_DIR / "intent_bert").exists():
            from src.intent_model import BertRouter
            self.learned_router = BertRouter()
        return self.learned_router

    def chunks_where(self, source=None, deal_id=None):
        """Metadata filter -> chunk ids."""
        return {cid for cid, c in self.chunks.items()
                if (source is None or source.lower() in self.docs[c["doc_id"]]["source"].lower())
                and (deal_id is None or c["deal_id"] == deal_id)}

    def set_index_type(self, index_type):
        """Switch exact <-> approximate FAISS index without re-encoding (uses the stored vectors)."""
        ids, vecs = self.dense.ids, self.dense.vectors
        self.dense.index_type = index_type
        self.dense.index = self.dense._new_index()
        self.dense.ids, self.dense.vectors = [], self.dense.vectors[:0]
        self.dense.add(ids, None, vectors=vecs)
