# Technical report: Multi-Document Investigation System for EU and UK merger reviews

Every number in this report comes from a file in `results/` and can be regenerated with the scripts listed in the README. The hardware is a CPU-only laptop with 8 logical cores and no GPU.

## 1. Problem and domain

- **Domain:** legal and regulatory intelligence.
- **Question type:** investigating how the European Commission (EC) and the UK Competition and Markets Authority (CMA) reviewed 15 big-tech mergers.
- **Why this domain suits the task:**
  - the same deal is reported by two regulators, in several formats and at several stages
  - the documents contain real contradictions and also differences that only look like contradictions (different regulator, date, scope or name)
  - the documents are openly licensed: CC BY 4.0 and the Open Government Licence v3.0

### Dataset

[DATASET.md](DATASET.md) has the provenance, licences, scope, limitations and personal-data statement.

| Item | Size |
|---|---|
| Corpus | 104 documents: 39 JSON, 33 HTML, 40 PDF; 15 deals plus one older deal |
| Synthetic contradiction documents | 14, declared as synthetic and excluded from retrieval by default |
| Hold-out documents for the live upload demo | 8 |
| Ground truth | 79 facts, each with a verbatim quote checked automatically against its document; 60 are confirmed by a second document |
| Evaluation queries | 58, across 7 types (55 usable without uploading the hold-out documents). **All 58 reference answers were verified by hand against the source documents**; 10 were corrected ([eval/verification_log.md](eval/verification_log.md)) |
| Claims for the verifier | 60 development claims and 30 held-out test claims |
| Contradiction pairs | 30 |

## 2. Architecture

```
upload / corpus ─► A  load (JSON/HTML/PDF/TXT) ─► SHA-256 + MinHash duplicate check ─► event classifier
                      ─► chunking (120 words, 1-sentence overlap) ─► dates, spaCy NER, alias normalisation, relation patterns
                      ─► incremental BM25 / TF-IDF / FAISS / relation-graph indexes   (no rebuild needed)

question ─► B/C router (fine-tuned BERT by default; rules as alternative) ─► retrieval plan (which retrievers, weights, date filter, depth)
         ─► RRF fusion ─► cross-encoder reranker ─► D gap check ─► sub-queries (missing company / regulator / bridge entity)
         ─► E sentence-level conflict analysis (structured facts + metadata + NLI)
         ─► Qwen2.5-1.5B answer (context-only prompt with citations; 0.5B selectable as the fast option)
         ─► F verifier: evidence selection ─► NLI per answer sentence ─► re-retrieval ─► accept / mark / abstain
         ─► report: supported facts | conflicts | inferences | missing information | uncertainty (each with sources)
```

The user interface is `streamlit_app.py` (Streamlit). It has six pages:
1. investigate a question
2. compare retrieval strategies
3. upload a document
4. contradiction check
5. verify a claim
6. knowledge base

## 3. Design rationale (the main decisions)

| Decision | Reason | Evidence |
|---|---|---|
| Two text views | BM25 and TF-IDF get lower-case tokens with stop words removed and negations kept. Neural models get the original text. Removing "not" flips meaning (course challenge 03), and transformers need full sentences. | §5.1 ablation: stemming |
| Chunks of 120 words with a 1-sentence overlap | About one paragraph, well within MiniLM's 256-token limit. The overlap keeps facts that cross a chunk boundary. | §6: 120 words is best for adaptive retrieval |
| BM25 from scratch | Exact terms matter here: case numbers such as ME/7011/22, amounts, "Statement of Objections". | Mathematics in `src/retrieval/bm25.py`; exact-query recall 0.72 |
| MiniLM embeddings + FAISS | The course model: 22M parameters, fast on CPU. FAISS gives exact (flat) and approximate (HNSW) search. | §6 compares embeddings and indexes |
| Reciprocal Rank Fusion | Fuses ranks, not raw scores, so BM25 scores (0–30) and cosines (0–1) need no calibration. | The hybrid strategy beats every single retriever |
| A dense + BM25 fallback in every route | Course notebook 09: a wrong route must not lose results. | Ablation: the router adds +1.4 recall points over hybrid |
| BERT fine-tuned for intent | The required fine-tuned transformer. An encoder reads the question in both directions. The course training loop is used. | §5.2 |
| NLI cross-encoder (DeBERTa-v3-xsmall) | Contradiction needs both sentences read together. Bi-encoder similarity is high for "cleared" vs "blocked". | §5.4 and §5.5 |
| Qwen2.5-1.5B-Instruct (0.5B selectable) | The same family as the course model (0.5B); runs on CPU. 1.5B gives better answers and says "I don't know" by itself; 0.5B is 3× faster. | §5.7 and §6: the 0.5B vs 1.5B comparison |

## 4. Transformer tasks (requirement C)

| Task | Model | Trained? | Baseline |
|---|---|---|---|
| Intent classification (router) | bert-base-uncased plus a classification head | **fine-tuned** on 269 questions, 67 for validation | rules; TF-IDF + logistic regression |
| Semantic similarity (retrieval, reranking, answer similarity) | all-MiniLM-L6-v2; ms-marco-MiniLM cross-encoder | pretrained | BM25, TF-IDF |
| Natural language inference / contradiction | nli-deberta-v3-xsmall | pretrained | lexical `check_support` (course); NLI alone without metadata |
| Named entity recognition (supporting) | spaCy en_core_web_sm | pretrained | — |

**Why the number of attention heads cannot be changed live.** The pretrained BERT weights have a fixed shape: 12 heads × 64 dimensions = 768 hidden units. Changing the number of heads would mean training from scratch. Epochs, learning rate, batch size, maximum length and layer freezing can all be changed live (README table).

## 5. Results

### 5.1 Retrieval (requirement B)

Measured on 49 answerable queries, at document level, with k = 5, against the verified reference evidence. Source: `results/retrieval_eval.json`.

| Strategy | Recall@5 | Hit@5 | MRR | Latency |
|---|---|---|---|---|
| TF-IDF | 0.461 | 0.816 | 0.603 | 1 ms |
| BM25 (from scratch) | 0.464 | 0.816 | 0.561 | 1 ms |
| Dense (MiniLM, FAISS flat) | 0.512 | 0.816 | 0.660 | 22 ms |
| Relation graph | 0.289 | 0.490 | 0.326 | 2 ms |
| Hybrid (BM25 + dense, RRF, reranker) | 0.639 | 0.939 | **0.786** | 1,162 ms |
| Adaptive (rule router) | 0.653 | **0.959** | 0.743 | 1,363 ms |
| **Adaptive (BERT router), the system default** | **0.669** | 0.939 | 0.759 | 2,126 ms |

Recall@5 by query type:

| Strategy | exact | semantic | temporal | relationship | multi-hop | contradiction |
|---|---|---|---|---|---|---|
| BM25 | 0.72 | 0.31 | 0.42 | 0.42 | 0.35 | 0.60 |
| Dense | 0.50 | 0.50 | 0.56 | 0.51 | 0.28 | 0.79 |
| Adaptive (rules) | 0.92 | 0.47 | 0.71 | 0.59 | 0.42 | 0.84 |
| **Adaptive (BERT)** | 0.92 | 0.50 | **0.80** | 0.59 | 0.39 | 0.84 |

The BERT router gains most on temporal questions (0.80 vs 0.71). It often mislabels exact questions as unanswerable, but exact recall stays at 0.92, because every plan keeps the BM25 + dense fallback.

Latencies depend on how busy the CPU is. The reranker's cost ranges from about 1.2 to 2 seconds per query across runs.

- Lexical retrieval wins on exact terms, and dense retrieval wins on paraphrased (semantic) questions. This is the reason for having a router.
- The graph retriever is weak on its own (0.29) but only ever adds candidates in relationship plans.

**Ablation study** (`run_experiments.py --exp ablation`, `results/experiments.json`):

| Configuration | Recall@5 | MRR | Latency | Router accuracy |
|---|---|---|---|---|
| Full: rule router + reranker | 0.653 | 0.743 | 1,979 ms | 0.80 |
| Without the reranker | 0.590 | 0.697 | **31 ms** | 0.80 |
| Without the router (hybrid + reranker) | 0.639 | **0.786** | 2,149 ms | — |
| BERT router instead of rules | **0.669** | 0.759 | 2,379 ms | 0.65 |
| BM25 without stemming | 0.464 | 0.565 | 1.4 ms | — |
| BM25 with Porter stemming | 0.494 | 0.639 | 1.7 ms | — |
| BM25 with spaCy lemmatisation (`--exp lexical`) | **0.568** | **0.668** | 3.9 ms (index build 12 s) | — |

- **The reranker is the largest single contribution** (+6.3 recall points), and it costs about 2 seconds per query, 60 times the latency without it.
- **The rule router adds little on average** (+1.4 recall points, and lower MRR than hybrid). It does help on specific types: exact 0.92 and temporal 0.71.
- **The BERT router gives the best recall** (0.669), even though its routing accuracy on these queries is lower (0.65 vs 0.80). Many of its "errors" are between neighbouring intents, such as semantic vs multi-hop, whose plans retrieve similar passages. So routing accuracy is not the same thing as retrieval quality. On independent questions BERT is also the more accurate router (§5.2).
- **Word normalisation helps BM25, and lemmatisation clearly more than stemming:** +10 recall points (0.568) against +3 (0.494). The Porter stemmer damages company names ("Activision" → "activis"), while the lemmatiser keeps names and still merges word forms ("acquired" → "acquire", "acquisitions" → "acquisition"). It costs 12 s more index build time and about 3 ms per query. Both are candidates for the final configuration, see §7.

### 5.2 Fine-tuned intent router (requirement C)

Training data is 269 template-generated questions. A leakage check confirms that no training question has a token Jaccard ≥ 0.6 with any test question. Source: `results/intent_eval.json`.

There are **two test sets**:
1. the 58 evaluation queries, written by the same author as the rules and the training templates
2. **28 questions written independently by a classmate** (4 per type) who had not seen the system, the rules or the training data (`eval/router_test_classmate.csv`). Their highest word overlap with any training question is 0.38.

| Model | 58 evaluation queries: accuracy / macro-F1 | **28 classmate questions: accuracy / macro-F1** |
|---|---|---|
| Rule router (no training) | **0.759** / **0.761** | 0.607 / 0.602 |
| TF-IDF + logistic regression | 0.655 / 0.648 | 0.571 / 0.550 |
| BERT, 3 epochs (course default) | 0.448 / — | — |
| **BERT, 10 epochs** (best epoch by validation) | 0.672 / 0.642 | **0.821 / 0.805** |

**Training curve.** Validation accuracy rises from 0.37 at epoch 1 to 1.00 at epoch 7. At 3 epochs (0.81 validation) the model is under-fitted. Training takes about 13–15 minutes on the CPU.

**Interpretation, the main finding:**
- **On the author's own questions the rules win (0.76 vs 0.67); on the classmate's questions BERT wins clearly (0.82 vs 0.61).** The rules were written by the same author as the 58 test queries, so they matched that author's phrasing. On someone else's phrasing they lose 15 points, while BERT gains 15. The suspected author bias was real, and the classmate test set is what revealed it.
- BERT's remaining weakness is **exact** questions (recall 0.22 on the evaluation queries, 1 of 4 on the classmate's). It often labels them **unanswerable**, because "what is the case number…" resembles the unanswerable templates.
- Validation accuracy of 1.00 still overstates real-world accuracy (0.67–0.82). Validation questions come from the same templates as the training questions, which is a **distribution shift**.
- **Caveats:** 28 questions is small (one question = 3.6 points), and two classmate questions were adapted from examples given in the instructions. The evaluation-query numbers differ slightly from earlier versions because Q01 was rewritten during verification and BERT was retrained with the same settings.

### 5.3 Document processing (requirement A)

**Near-duplicate detection.** There are 5,356 document pairs and 17 gold near-duplicate pairs (`eval_dedup.py`).

| Method | Precision | Recall | F1 |
|---|---|---|---|
| MinHash Jaccard, best threshold | 0.80 | 0.24 | 0.364 |
| MinHash containment + company guard (threshold 0.5) | 0.93 | 0.82 | **0.875** |

- Jaccard fails because a short Daily News copy contained inside a long press release has a low Jaccard score.
- CMA template notices for *different* deals share about 60% of their 5-grams, so without the company guard they look like duplicates.
- The threshold was chosen on this same gold set, so this F1 is optimistic.

**Event-type classifier** (TF-IDF + logistic regression, 5-fold cross-validation grouped by deal):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Classifier | **0.721** | **0.505** |
| Majority-class baseline | 0.192 | 0.053 |

- Common classes work well: opened 0.92 F1, timeline 1.00, conditional clearance 0.89.
- The rare classes (blocked, 5 documents; abandoned, 3; other, 7) score 0. Their top features are deal names such as "giphy" and "gifs". The model learned *which deal* instead of *which decision*.
- Grouping the folds by deal is what exposes this. A random split would have hidden it.

### 5.4 Contradiction and evidence intelligence (requirement E)

Thirty labelled pairs (`eval_contradiction.py`):
- 14 synthetic genuine contradictions
- 16 real pairs, each labelled entity, period, scope, terminology or consistent

Genuine vs not genuine:

| Method | Precision | Recall | F1 |
|---|---|---|---|
| NLI alone, P(contradiction) ≥ 0.5 | 0.62 | 0.93 | 0.74 |
| NLI alone, best threshold (0.99) | 0.79 | 0.79 | 0.79 |
| **Checker: structured facts + metadata + NLI** | **1.00** | **1.00** | **1.00** |

Six-class accuracy of the checker: **0.967** (29/30).

- **NLI alone fails in both directions.**
  - It flags real differences as contradictions, for example "blocked in April" vs "cleared in October" (NLI 1.00).
  - It misses "cancelled the inquiry" vs "cleared" (NLI 0.00). The structured decision comparison catches this one.
- **Remaining error, R09:** "concerns" followed by "provisionally alleviates concerns" is classified as a normal procedural step, while the gold label is a period difference.
- **Caveat:** the rules were written while looking at the real pairs. One fix ("approved unconditionally" = "cleared") came from error analysis. The real-pair accuracy is therefore optimistic. The synthetic pairs were made independently of the rules.

### 5.5 Verifier (requirement F), evaluated independently of the generator

**Design history.** The first design took the maximum NLI score over all evidence sentences and reached 0.57 accuracy. Almost every claim found *some* related sentence that the small NLI model called a contradiction.

The redesign follows the FEVER fact-checking pipeline:
1. **Topic guard:** an evidence sentence must mention both parties of the deal.
2. **Relevance ranking:** the cross-encoder ranks the remaining sentences and the top 3 are kept.
3. **NLI** on those 3 sentences.
4. **Same-regulator rule:** a claim about a regulator can only be refuted by that regulator's own documents.
5. **Lexical guard** (course `check_support`): a claim with new numbers or names cannot be SUPPORTED.
6. **One re-retrieval** if the result is NOT_ENOUGH_INFO.

Because the 60 claims guided this redesign, they are now a **development set**. A new **held-out test set** of 30 claims was written before the final run.

| Method | Development set (60) accuracy / macro-F1 | Held-out test (30) accuracy / macro-F1 |
|---|---|---|
| Lexical `check_support` only (course) | 0.500 / 0.394 | 0.400 / 0.279 |
| NLI over all sentences (first design) | 0.583 / 0.528 | 0.567 / 0.540 |
| **Final verifier, NLI xsmall** | **0.883 / 0.883** | **0.767 / 0.770** |
| Final verifier, NLI base (184M) | 0.883 / 0.885, at 2× the time | not run: the model was chosen on the development set |

- **Model choice:** xsmall and base score the same on the development set, so the 8× smaller and 2× faster xsmall is kept.
- **Threshold sweep:** a threshold of 0.7 is slightly better on the development set (0.917), but it is not adopted, to avoid tuning to that set.
- **The test set was run twice.** The first run (0.800 / 0.800) used the verifier before the sentence-splitting bug fix ("…Inc. of VMware" was split into two claims). The final code scores 0.767. Both runs are reported: the fix was a bug fix and was not made because of test errors.
- **The development-to-test gap is 0.883 → 0.767.** That 12-point drop is the cost of having designed the verifier on the development claims, and the test number is the honest estimate.
- **Test confusion** (rows = gold, columns = predicted; SUPPORTED / REFUTED / NOT_ENOUGH_INFO): [[8, 2, 0], [1, 7, 2], [0, 2, 8]].
- **Most frequent error:** a neutral sentence about the same deal is judged a contradiction. For example, T01 (CMA referred Microsoft/Activision to phase 2) was refuted by a sentence about a later stage.

### 5.6 Multi-step retrieval (requirement D)

Gold-document recall on the 8 multi-hop queries (`eval_multihop.py`). "Bigger top-k" gets **the same number of passages** as the iterative result.

| Method | Multi-hop recall: rule router | Multi-hop recall: **BERT router (default)** | Contradiction-query recall (BERT) |
|---|---|---|---|
| Single step (adaptive, top 5) | 0.309 | 0.277 | 0.803 |
| Bigger top-k (same passage budget) | 0.417 | 0.478 | **0.911** |
| **Iterative retrieval with gap check** | **0.478** | **0.488** | 0.803 |

- **Iterative retrieval is the best method on multi-hop questions with both routers**, far above a single step (+21 points with BERT). They fill the gap that the check found: a missing regulator (EC or CMA), a missing company, or a bridge entity such as "the company that bought Mellanox", which resolves to NVIDIA.
- **But its lead over simply retrieving more passages is small with the BERT router** (+1 point, against +6 with the rules). BERT routes multi-hop questions to deeper plans, so plain retrieval already finds more. With 8 questions (one question ≈ 4 points), the iterative method is better but not clearly so.
- **On contradiction questions the gap check finds nothing to add.** All versions of the fact concern one deal, so bigger top-k is better there.

**Hop-removal test** (does the answer depend on the combined evidence?):

| Measure | All hops | First round only |
|---|---|---|
| Key facts of the reference answer present **in the evidence** (7 multi-hop questions with later hops) | **0.698** | 0.509 |
| Key-fact recall of the **generated answer**, Qwen-1.5B (default) | **0.222** | 0.149 |
| Key-fact recall of the generated answer, Qwen-0.5B (earlier run) | 0.322 | 0.295 |

- **The evidence-level test shows the dependence.** For 5 of the 7 questions (Q36, Q40, Q41, Q42, Q43), facts needed for the reference answer are present *only* in passages found by later hops. One example is Q42, "how much more did Microsoft pay for Activision than for Nuance?": the Nuance price (USD 19.7 billion) arrives only through the missing-company sub-query.
- **With Qwen-1.5B the answers also depend on the later hops.** Removing them lowers answer KFR by a third (0.222 → 0.149). With 0.5B the effect was small (0.322 vs 0.295; with the rule router 0.262 vs 0.268), because 0.5B mostly answered from the first passages. The larger model actually uses the combined evidence.
- **Absolute answer quality on these 7 questions is low with both models**, and the 1.5B absolute value is below the 0.5B one. 1.5B answers "I don't know" to 2 of the 7 questions even with all hops (Q39, Q42), which scores 0; 0.5B almost never abstained and got partial credit by guessing. On 7 questions one answer moves the mean by 14 points, so the absolute values are noisy; the difference between full and removed hops is the measure that matters here.

### 5.7 End-to-end answers vs the closed-book baseline

Fifty-five queries (`eval_answers.py`, `analyse_answers.py`), with the BERT router, the final verifier and the manually verified reference answers. Key-fact recall (KFR) is the share of the reference answer's numbers, dates, companies, regulators and decision words that appear in the answer. The final run uses **Qwen2.5-1.5B**; the earlier 0.5B run (same router, verifier and references) is kept in `results/archive_qwen05_main/` for comparison.

| | Closed-book 1.5B (no documents) | **Full system, Qwen-1.5B (default)** | Full system, Qwen-0.5B |
|---|---|---|---|
| Key-fact recall (answerable) | 0.000 | **0.458** | 0.399 |
| Semantic similarity to the reference (MiniLM) | 0.118 | **0.570** | 0.535 |
| LLM abstains on answerable questions | 1.000 | 0.061 (3 of 49) | 0.041 |
| LLM abstains on unanswerable questions | 1.000 | **1.000** (6 of 6) | 0.167 |
| System abstains on unanswerable questions (after the verifier) | — | **1.000** | 0.667 |
| System withholds answers to answerable questions | — | 0.245 (12 of 49) | 0.306 (15 of 49) |
| Time per question | — | 40.7 s (generation 33.9 s) | 14.0 s (generation 9.3 s) |

(The closed-book 0.5B baseline in the earlier run: KFR 0.080, similarity 0.217.)

- **Memorisation baseline.** Without documents Qwen-1.5B answers "I don't know" to every question (KFR 0.000). Qwen-0.5B guessed more and recovered a few facts by chance or memory (0.080). Either way the facts in the system's answers come from retrieval, not from pre-training.
- **1.5B is better on every quality measure.** It recalls 6 more points of key facts, and it abstains correctly on all unanswerable questions by itself, where 0.5B invented answers ("the FTC fined Microsoft $75 million") that only the verifier caught.
- **The verifier filters in the right direction.** Shown answers have KFR 0.487, withheld ones 0.367. It is still cautious: it withholds a quarter of the answers to answerable questions.
- **The CONTRADICTED verdict still does not track quality.** Answers marked CONTRADICTED (15) have about the same KFR (0.50) as SUPPORTED ones (13, 0.55) and UNSUPPORTED ones (9, 0.49). The small NLI model's neutral/contradiction confusion (§8.3) is worse on long generated answers than on short claims. The verifier is reliable for abstaining, but its CONTRADICTED label on answerable questions should not be trusted.
- **Citations.** Qwen-1.5B wrote `[n]` citations in 8 of 55 answers (0.5B: 2 of 55). Cited documents are gold evidence documents in 83% of cases. Source references in the report mainly come from the verifier: each supported sentence is shown with the evidence sentence that entails it, plus document, regulator and date.
- **KFR by type (1.5B):** temporal 0.70, exact 0.69, relationship 0.50, semantic 0.33, multi-hop 0.23, contradiction 0.17. Questions that need facts combined from several documents remain the hardest.

## 6. Resource-constrained optimisation (requirement G)

| Experiment | Setting | Quality | Cost | Decision |
|---|---|---|---|---|
| Chunk size (adaptive retrieval) | 60 / **120** / 200 / 300 words | Recall@5 0.629 / **0.653** / 0.617 / 0.630 | reranking 0.8 / 1.2 / 1.9 / 3.7 s; build 78 / 55 / 44 / 38 s | **120 words** |
| Embedding model (dense retrieval) | **MiniLM-L6** / BGE-small / mpnet-base | Recall@5 0.512 / **0.631** / 0.605 | encoding per query 23 / 47 / 72 ms; build 79 / 142 / 328 s; dimensions 384 / 384 / 768 | keep MiniLM (see §7) |
| Exact vs approximate index | flat / HNSW with efSearch 16, 64, 256 | Recall@5 0.512 / 0.507, 0.512, 0.512; HNSW finds 98% of the exact top-10 | search time negligible for 1,272 vectors (query encoding dominates) | **flat**; HNSW only pays off at 10⁵ or more vectors |
| Retrieval depth k | 1 / 3 / **5** / 10 | Hit@k 0.61 / 0.82 / **0.96** / 0.98; recall 0.21 / 0.49 / 0.65 / 0.70 | context 127 / 394 / 670 / 1,360 tokens | **k = 5**: k = 10 doubles the context for +2 points of hit rate |
| Reranker | on / off | Recall@5 0.653 / 0.590 | 1,979 / 31 ms | on, for quality; off for a fast mode |
| LLM size (900-word context) | Qwen 0.5B / **1.5B**, on a 14-question subset (2 per type) | KFR 0.365 / **0.414**; similarity 0.545 / **0.591**; LLM abstains on unanswerable 0/2 / **2/2** | generation 11.8 / 35.4 s per question | **1.5B as the default.** Confirmed on all 55 questions (KFR 0.458 vs 0.399, §5.7). 0.5B stays selectable in the UI as the fast option (3× faster) |
| Context length (1.5B) | 300 / **900** words | KFR 0.343 / **0.414**; similarity 0.550 / **0.591** | prompt 570 / 1,023 tokens; generation 21.6 / 35.4 s | **900 words.** With 1.5B the longer context helps (+7 points KFR). With 0.5B there was no reliable difference (0.405 / 0.365; with the rule router 0.407 / 0.429): the small model did not use the extra passages |
| NLI model | xsmall 22M / base 184M | verifier development accuracy 0.883 / 0.883 | 434 / 892 s for 60 claims | **xsmall** |

Generation dominates latency: with 1.5B on average 33.9 s of the 40.7 s per question (0.5B: 9.3 of 14.0 s). Retrieval with reranking takes 1.7 s and verification 3.6 s. All answer measurements use the BERT router and the manually verified reference answers.

**Noise warning.** The 14-question subset has only 12 answerable questions. One question moving by 0.5 KFR changes the mean by 4 points, so differences under about 5 points between settings are not reliable. With 0.5B the context-length result even changed sign between two runs. The model-size decision is therefore confirmed on all 55 questions, not only on the subset.

## 7. Final configuration and recommendations

- **Keep:** chunks of 120 words, k = 5, flat FAISS index, reranker on, NLI xsmall, verifier with evidence selection.
- **Generator: Qwen2.5-1.5B** (`LLM_MODEL` in `config.py`). Better answers on all 55 questions (KFR 0.458 vs 0.399), correct abstention by itself, and it uses the evidence of later hops. The cost is about 40 s per question on a CPU; 0.5B (about 14 s) can be selected in the UI for a fast demo.
- **Context length:** 900 words. With 1.5B it beats 300 words (KFR 0.414 vs 0.343), and multi-hop questions need the room.
- **Recommended next changes**, not adopted because the evidence for them comes from the test queries:
  - BGE-small embeddings (+12 points dense recall at 1.6× the latency)
  - spaCy lemmatisation for BM25 (+10 recall points for BM25 alone; better than Porter stemming, +3). Its effect on the full adaptive system was not measured
  - a verifier threshold of 0.7

  Choosing them on test results would be tuning on the test set. They should first be confirmed on a separate development query set.
- **Router: the BERT router is the default** (`DEFAULT_STRATEGY = "adaptive_bert"` in `config.py`). On independent questions it is far more accurate (0.82 vs 0.61), and it also gives the best retrieval recall (0.669 vs 0.653) and slightly better answers (KFR 0.399 vs 0.383). The rules looked better only on questions by the same author. This decision used the classmate set once, as a held-out test, which is what it was collected for. The rule router remains selectable (`adaptive`).

## 8. Failure analysis

1. **The small generator.** Qwen-0.5B made errors that read fluently ("Both the EC and the CMA had concerns about iRobot", when the CMA cleared it; Bethesda, which is not in the corpus; almost no citations). Qwen-1.5B makes fewer, but still some, and the verifier does not catch them all:
   - Q34 "Who acquired Activision?": the answer "Microsoft acquired Activision." misses the 2008 Vivendi deal (the distractor X01) and is marked SUPPORTED, because the sentence itself is true.
   - Q50 (Meta/Kustomer, with or without conditions?): the answer "with conditions" is right, but it misses that the conditions were later waived (a reporting-period difference). It is marked SUPPORTED with KFR 0, which also shows how strict the key-fact metric is.
   - On multi-hop questions it sometimes answers "I don't know" although the facts are in the retrieved passages (Q39 and Q42, §5.6).
2. **The verifier checks support, not relevance.** Q55 asks what *the CMA* decided on Google/Fitbit, and the answer correctly describes *the EC* decision. Each sentence is supported, so it passes, but it does not answer the question.
3. **Neutral vs contradiction in small NLI.** "Microsoft agreed to acquire Activision Blizzard" was scored as contradicting "ABK stands for Activision Blizzard". Evidence selection reduces this but does not remove it.
4. **A hand-written regulator list does not generalise.** The test claim about a "Brazilian authority" (T25) was refuted using EC text because "Brazil" is not on the list. A NER-based check for organisation entities would generalise better.
5. **Multi-hop bridges by frequency.** Q39 ("the deal the CMA cleared after phase 2 in August 2023") picked the wrong bridge company. Selecting the bridge by date and decision metadata would fix this.
6. **The classifier learned deal names** for rare classes (§5.3).
7. **The rule router over-fits its author's phrasing.** It scores 0.76 on the author's questions but 0.61 on a classmate's (§5.2). BERT still misses most **exact** questions, often labelling them unanswerable.

## 9. Limitations

- **Two regulators only.** The FTC website blocks automated access.
- **Small evaluation sets.** 58 queries, 30 pairs, 60 + 30 claims, so confidence intervals are wide. One query is worth 2 points of recall.
- **Ground truth and system from the same source.** Both were drafted with the help of the same AI assistant. The mitigations:
  - automatic verification of every quote
  - **manual verification of all 58 reference answers** by the student against the source documents (`checked_by` in `eval/queries.csv`). Ten answers were corrected, mostly answers that did not fully answer the question (e.g. Q05 gave only the amount of a penalty, not its reason; Q09 listed 2 of the 4 documents asked for)
  - the 45 facts used by the queries were checked in the same pass; the other 34 facts were verified automatically only (verbatim quote found)
  - held-out test sets

  The verification was done by the student, not by a second person. The router was additionally tested on 28 questions written independently by a classmate (§5.2). See [AI_USAGE.md](AI_USAGE.md) and [eval/verification_log.md](eval/verification_log.md).
- **A strict answer metric.** Key-fact recall misses correct paraphrases ("prohibited" vs "blocked"), so the semantic similarity is reported next to it.
