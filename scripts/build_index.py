"""Build the knowledge base (index/kb.pkl) from the corpus and synthetic documents.

  python scripts/build_index.py
  python scripts/build_index.py --chunk 200
"""
import argparse, csv, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.classifier import train_and_save  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402


def build(chunk=None, embedding=None, index_type=None, out=None, include_synthetic=True, verbose=True):
    train_and_save()
    kb = KnowledgeBase(embedding_model=embedding, index_type=index_type, chunk_size=chunk)
    rows = [r for r in csv.DictReader(open(config.DATA / "documents.csv", encoding="utf-8"))
            if r["split"] == "corpus" or (include_synthetic and r["split"] == "synthetic")]
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        res = kb.ingest(config.ROOT / r["path"], meta=r)
        if verbose and (i % 20 == 0 or res["status"] != "added" or res.get("duplicate") != "new"):
            print(f"[{i:3d}/{len(rows)}] {r['doc_id'][:45]:45s} {res['status']:8s} "
                  f"dup={res.get('duplicate')}({res.get('similarity')}) of={res.get('duplicate_of')}")
    kb.save(out)
    print(f"Indexed {len(kb.docs)} docs, {len(kb.chunks)} chunks, {len(kb.graph.edges)} relation edges "
          f"in {time.time() - t0:.0f}s")
    return kb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--embedding", default=None)
    ap.add_argument("--index", default=None, choices=[None, "flat", "hnsw"])
    a = ap.parse_args()
    build(a.chunk, a.embedding, a.index)
