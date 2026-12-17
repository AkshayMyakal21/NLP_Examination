"""Retrieval experiments: chunk size, embedding model, index type, top-k and ablations.

  python scripts/run_experiments.py --exp chunk embedding index topk ablation
"""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from scripts.eval_retrieval import evaluate, load_queries  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402

OUT = config.RESULTS_DIR / "experiments.json"


def summary(res):
    return {s: {"recall@5": round(r["recall@k"], 3), "mrr": round(r["mrr"], 3), "latency_ms": round(r["latency_ms"], 1)}
            for s, r in res.items()}


def build_kb(chunk=None, embedding=None, index_type=None):
    kb = KnowledgeBase(embedding_model=embedding, index_type=index_type, chunk_size=chunk)
    rows = [r for r in csv.DictReader(open(config.DATA / "documents.csv", encoding="utf-8")) if r["split"] == "corpus"]
    t0 = time.time()
    for r in rows:
        kb.ingest(config.ROOT / r["path"], meta=r, run_ner=False)
    return kb, time.time() - t0


def exp_chunk():
    out = []
    for size in (60, 120, 200, 300):
        kb, secs = build_kb(chunk=size)
        res = summary(evaluate(kb, ["bm25", "dense", "hybrid", "adaptive"]))
        words = sum(len(c["text"].split()) for c in kb.chunks.values()) / len(kb.chunks)
        out.append({"chunk_words": size, "n_chunks": len(kb.chunks), "avg_chunk_words": round(words, 1),
                    "build_s": round(secs, 1), **{f"{s}_{m}": v for s, d in res.items() for m, v in d.items()}})
        print(out[-1])
    return out


def exp_embedding():
    out = []
    for model in config.EMBEDDING_CANDIDATES:
        kb, secs = build_kb(embedding=model)
        res = summary(evaluate(kb, ["dense", "hybrid"], rerank=False))
        out.append({"model": model, "dims": int(kb.dense.vectors.shape[1]), "build_s": round(secs, 1),
                    "index_mb": round(kb.dense.vectors.nbytes / 1e6, 2), **{f"{s}_{m}": v for s, d in res.items() for m, v in d.items()}})
        print(out[-1])
    return out


def exp_index():
    kb = KnowledgeBase.load()
    out = []
    for itype, ef in (("flat", None), ("hnsw", 16), ("hnsw", 64), ("hnsw", 256)):
        if ef:
            config.HNSW_EF_SEARCH = ef
        t0 = time.time()
        kb.set_index_type(itype)
        build = time.time() - t0
        # exact top-10 neighbours from the flat index are the reference for "ANN recall"
        res = summary(evaluate(kb, ["dense"]))
        out.append({"index": itype, "ef_search": ef, "index_build_s": round(build, 3), **res["dense"]})
        print(out[-1])
    # agreement of approximate vs exact neighbours (ANN recall@10)
    qs = [q["query"] for q in load_queries()]
    kb.set_index_type("flat")
    exact = [{c for c, _ in kb.dense.search(q, 10)} for q in qs]
    config.HNSW_EF_SEARCH = 16
    kb.set_index_type("hnsw")
    approx = [{c for c, _ in kb.dense.search(q, 10)} for q in qs]
    out.append({"ann_recall@10_vs_exact_ef16": round(sum(len(a & e) / 10 for a, e in zip(approx, exact)) / len(qs), 3),
                "n_vectors": len(kb.dense.ids),
                "note": "with ~1.3k vectors exact search is already fast; HNSW pays off for 100k+ vectors"})
    print(out[-1])
    config.HNSW_EF_SEARCH = 64
    return out


def exp_topk():
    kb = KnowledgeBase.load()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.LLM_MODEL)
    out = []
    for k in (1, 3, 5, 10):
        res = evaluate(kb, ["adaptive"], k=k)
        # context size the LLM would have to read
        ctx = [sum(len(tok.encode(kb.chunks[c]["text"])) for c, _ in kb.search(q["query"], "adaptive", k=k, rerank=False))
               for q in load_queries()[:20]]
        out.append({"k": k, **summary(res)["adaptive"], "hit@k": round(res["adaptive"]["hit@k"], 3),
                    "avg_context_tokens": round(sum(ctx) / len(ctx))})
        print(out[-1])
    return out


def exp_ablation():
    kb = KnowledgeBase.load()
    out = {}
    full = evaluate(kb, ["adaptive"])
    out["full (rule router + reranker)"] = summary(full)["adaptive"]
    out["no reranker"] = summary(evaluate(kb, ["adaptive"], rerank=False))["adaptive"]
    out["no router (hybrid + reranker)"] = summary(evaluate(kb, ["hybrid"]))["hybrid"]
    if kb.learned_router is not None:
        r = evaluate(kb, ["adaptive_bert"])
        out["BERT router instead of rules"] = {**summary(r)["adaptive_bert"],
                                               "router_accuracy": round(r["adaptive_bert"]["router_accuracy"], 3)}
    out["full (rule router + reranker)"]["router_accuracy"] = round(full["adaptive"]["router_accuracy"], 3)
    # stemming for BM25 (lexical only)
    from src.preprocess import lexical_tokens
    from src.retrieval.bm25 import BM25
    plain, stemmed = BM25(), BM25(tokenizer=lambda t: lexical_tokens(t, stem=True))
    ids = [c for c in kb.chunks if not kb.docs[kb.chunks[c]["doc_id"]]["synthetic"]]
    texts = [kb.chunks[c]["text"] for c in ids]
    plain.add(ids, texts); stemmed.add(ids, texts)
    for name, idx in (("bm25 without stemming", plain), ("bm25 with Porter stemming", stemmed)):
        kb_bm25 = kb.bm25
        kb.bm25 = idx
        out[name] = summary(evaluate(kb, ["bm25"]))["bm25"]
        kb.bm25 = kb_bm25
    for k, v in out.items():
        print(f"{k:35s} {v}")
    return out


def exp_lexical():
    """BM25 with no word normalisation vs Porter stemming vs spaCy lemmatisation."""
    from src.preprocess import lexical_tokens
    from src.retrieval.bm25 import BM25
    kb = KnowledgeBase.load()
    ids = [c for c in kb.chunks if not kb.docs[kb.chunks[c]["doc_id"]]["synthetic"]]
    texts = [kb.chunks[c]["text"] for c in ids]
    variants = {"bm25 plain": dict(stem=False, lemma=False), "bm25 + Porter stemming": dict(stem=True, lemma=False),
                "bm25 + spaCy lemmatisation": dict(stem=False, lemma=True)}
    out, original = {}, kb.bm25
    for name, opts in variants.items():
        t0 = time.time()
        idx = BM25(tokenizer=lambda t, o=opts: lexical_tokens(t, **o))
        idx.add(ids, texts)
        kb.bm25 = idx
        out[name] = {**summary(evaluate(kb, ["bm25"]))["bm25"], "build_s": round(time.time() - t0, 1)}
        print(f"{name:30s} {out[name]}")
    kb.bm25 = original
    return out


EXPS = {"chunk": exp_chunk, "embedding": exp_embedding, "index": exp_index, "topk": exp_topk, "ablation": exp_ablation,
        "lexical": exp_lexical}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=list(EXPS))
    a = ap.parse_args()
    results = json.load(open(OUT)) if OUT.exists() else {}
    for e in a.exp:
        print(f"\n===== experiment: {e}")
        t0 = time.time()
        results[e] = EXPS[e]()
        results[e + "_seconds"] = round(time.time() - t0)
        config.RESULTS_DIR.mkdir(exist_ok=True)
        json.dump(results, open(OUT, "w"), indent=1)
    print("saved", OUT)
