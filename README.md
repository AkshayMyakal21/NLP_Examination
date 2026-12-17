# Intelligent Multi-Document Investigation System: tech merger reviews

An NLP system that investigates official EU and UK regulator documents on big tech mergers. It connects evidence across documents, separates genuine contradictions from differences in period, entity, scope or terminology, and gives traceable answers with sources.

The dataset is described in [DATASET.md](DATASET.md). All tunable values are in [config.py](config.py).

## Setup (Windows, CPU only, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m spacy download en_core_web_sm
```

Python 3.11 is used because `faiss-cpu` has no wheels for newer versions.

For the exam demo, start offline so no model tries to contact the internet (all models are cached after the first run):

```powershell
$env:HF_HUB_OFFLINE = "1"; .\.venv\Scripts\streamlit run streamlit_app.py
```

## Rebuild everything from scratch

```powershell
.\.venv\Scripts\python scripts\collect_data.py        # download raw documents + manifest (EC API, GOV.UK API)
.\.venv\Scripts\python scripts\prepare_dataset.py     # curation, hold-out, labels, synthetic contradictions
.\.venv\Scripts\python scripts\build_fact_table.py    # ground-truth facts (quotes verified automatically)
.\.venv\Scripts\python scripts\build_eval_sets.py     # 58 queries, contradiction pairs, 60 claims
.\.venv\Scripts\python scripts\build_intent_data.py   # router training data (+ leakage check)
.\.venv\Scripts\python scripts\build_index.py         # classifier + ingestion + all indexes
.\.venv\Scripts\python scripts\train_intent.py        # fine-tune BERT router + baselines
.\.venv\Scripts\python scripts\plot_training.py       # router training curve -> results/router_training_curve.png
.\.venv\Scripts\python scripts\eval_retrieval.py      # retrieval metrics per strategy
.\.venv\Scripts\python scripts\eval_dedup.py          # near-duplicate detection (Jaccard vs containment)
.\.venv\Scripts\python scripts\eval_classifier.py     # document event classifier (GroupKFold by deal)
.\.venv\Scripts\python scripts\eval_contradiction.py  # contradiction checker vs NLI-only baseline
.\.venv\Scripts\python scripts\eval_verifier.py       # verifier on 60 claims
.\.venv\Scripts\python scripts\eval_multihop.py       # single-step vs bigger top-k vs iterative retrieval
.\.venv\Scripts\python scripts\eval_answers.py        # end-to-end answers vs closed-book baseline
.\.venv\Scripts\python scripts\run_experiments.py     # G: chunk size, embeddings, flat/HNSW, top-k, ablations
.\.venv\Scripts\streamlit run streamlit_app.py         # user interface on http://localhost:8501
```



## Project layout

```
config.py                all hyper-parameters (one place)
data/deals.json          the deals and search queries used for collection
data/raw/                downloaded documents (ec/ json, cma_news/ html, cma_case/ html, cma_pdf/ pdf)
data/synthetic/          14 declared synthetic contradiction documents (txt)
data/manifest.csv        raw provenance: URL, licence, date, SHA-256
data/documents.csv       curated manifest: split (corpus/holdout/synthetic), event labels
data/fact_table.csv      79 verified facts (ground truth)
data/intent/             router training/validation questions
eval/                    test queries, contradiction pairs, claims (never used for training)
src/loaders.py           JSON / HTML / PDF / TXT loaders
src/preprocess.py        lexical tokens (stop words removed, negations kept), chunking
src/dedup.py             SHA-256 + MinHash (from scratch) near-duplicate detection
src/classifier.py        document event-type classifier (TF-IDF + Logistic Regression)
src/extract.py           dates, spaCy NER, entity normalisation, relation patterns
src/retrieval/bm25.py    BM25 from scratch (maths in docstring)
src/retrieval/lexical.py TF-IDF retrieval
src/retrieval/dense.py   MiniLM embeddings + FAISS (flat = exact, HNSW = approximate)
src/retrieval/graph.py   relation-graph retrieval
src/router.py            rule router + retrieval plans
src/intent_model.py      fine-tuned BERT intent router
src/kb.py                knowledge base: incremental ingestion + search strategies
src/multihop.py          multi-step retrieval: gap check -> sub-queries (course notebook 07)
src/nli.py               NLI cross-encoder (3rd transformer task)
src/contradiction.py     genuine contradiction vs entity / period / scope / terminology differences
src/generate.py          Qwen2.5-1.5B answers (0.5B selectable) with citations + closed-book baseline
src/verifier.py          check_support (course) + evidence selection + NLI + re-retrieval + abstention
src/investigate.py       full pipeline + evidence report (facts / conflicts / inferences / missing / uncertainty)
src/answer_metrics.py    key-fact recall, semantic similarity, abstention
streamlit_app.py         Streamlit user interface
scripts/                 reproducible pipeline steps and experiments
```

## Status and main results

All numbers and their sources are in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

- [x] **Dataset:** collection, curation, provenance, fact table, evaluation sets.
  - Held-out verifier claims: `eval/claims_test.csv`.
  - All 58 reference answers verified by hand, 10 corrected (`eval/verification_log.md`); 45 facts checked.
- [x] **A (document processing):**
  - 4 formats, classifier (accuracy 0.72 vs 0.19 for the majority baseline)
  - duplicate detection (F1 0.875 vs 0.364 for Jaccard)
  - NER, relations, incremental ingestion (tested live with the hold-out documents)
- [x] **B (retrieval):**
  - BM25 from scratch, TF-IDF, dense, graph, hybrid, adaptive
  - adaptive Recall@5 0.669 with the BERT router (default) and 0.653 with the rules, against 0.464 for BM25
  - ablation: router, reranker, stemming; lexical: plain vs stemming vs lemmatisation
- [x] **C (transformer tasks):**
  - BERT router fine-tuned: on a classmate's independent questions 0.82 vs 0.61 for the rules (on the author's own questions the rules lead, 0.76 vs 0.67)
  - NLI cross-encoder, MiniLM similarity
- [x] **D (multi-step retrieval):**
  - iterative recall 0.488 vs 0.478 for a bigger top-k with the same budget, and 0.277 for a single step
  - evidence hop-removal 0.698 → 0.509
- [x] **E (contradictions):** genuine-vs-explained F1 1.00 vs 0.74 for NLI alone; 6-class accuracy 0.97.
  - Evidence report with 5 sections and sources.
- [x] **F (verifier):**
  - held-out test accuracy 0.767 vs 0.400 for the lexical detector
  - system abstention on unanswerable questions 0.67, against 0.17 for the LLM alone
- [x] **G (resources):** chunk size, embeddings, flat vs HNSW, top-k, LLM 0.5B vs 1.5B, context length, NLI size, latency.
- [x] **Deliverables:** Streamlit UI (`streamlit_app.py`), technical report, AI usage declaration draft.
- [x] **Classmate router test** (28 questions) and manual verification of the ground truth.
- [ ] **Still open (student):** sign the AI declaration.
