# AI usage declaration

The examination rules allow AI tools if the work can be defended. This declares where an AI assistant was used and how its output was checked.

## Tool

- **Assistant:** Claude (Anthropic), used through Claude Code in VS Code.
- **Period:** 12 December 2026 – 15 December 2026, throughout the project.

## What the AI was used for

| Area | What the AI did | How it was checked |
|---|---|---|
| Dataset choice | It discussed options and ran a structured "council" of several perspectives on the dataset decision. | I made the final choice: EU and UK tech merger reviews from the European Commission and the UK CMA, because the documents are official, openly licensed, and the two regulators sometimes decide differently on the same deal. The AI's comparison of options was input to my decision. |
| Data collection | It wrote `scripts/collect_data.py` (EC API, GOV.UK API). | Every file is recorded in `data/manifest.csv` with its URL, licence and SHA-256. I ran the collection script, opened a sample of the downloaded files and compared them with the original EC and GOV.UK pages. |
| Fact table, queries, claims | It drafted the 79 facts with verbatim quotes, the 58 queries, 60 claims and 30 contradiction pairs. | Every quote is verified automatically against its document (`quote_verified`). I checked all 58 reference answers against the source documents myself and corrected 10 of them; every correction is recorded in `eval/verification_log.md` and my name is in the `checked_by` columns. I also checked 45 facts by hand and organised the independent 28-question router test written by a classmate. |
| Synthetic contradictions | It wrote the 14 one-fact edits (`scripts/prepare_dataset.py`). | They are declared as synthetic, kept in a separate folder, and excluded from retrieval by default. |
| Code | It wrote the modules in `src/` and the scripts in `scripts/`, following the course notebooks (BM25, chunking, embeddings, FAISS, BERT fine-tuning loop, Qwen prompting, notebooks 05–09). | I ran every script, read the code and can explain each module (design reasons in `TECHNICAL_REPORT.md`). I tested the app myself, including live uploads of the hold-out documents and an unseen non-merger PDF. |
| Router training questions | It wrote template-generated questions. | A leakage check confirms no training question is near-identical to a test query (token Jaccard < 0.6). |
| Report | It drafted text and tables from the result files in `results/`. | Every number in the report comes from a result file and can be regenerated. I read the full report, compared the main numbers (retrieval, router, verifier, answers) with the files in `results/`, and corrected the wording where needed. |

## What the AI was NOT used for

- It did not produce results that are not reproducible: every number comes from a script in `scripts/`.
- No test data was used for training or tuning, except where it is explicitly disclosed. For example, the duplicate threshold and one contradiction rule fix were chosen after looking at errors; the report states this.
- It did not make the project decisions. I decided what to keep, change or remove, for example the Streamlit interface instead of Gradio, keeping graph retrieval after its ablation, and keeping stemming and lemmatisation as switches rather than defaults.

## Corrections made during development

These are errors found by running and evaluating the AI-written code, and how each was corrected.

1. **FTC website blocked automated access (HTTP 404).**
   - The source was dropped, and this is documented in DATASET.md.
2. **EC Daily News excerpts contained unrelated news items.**
   - The heading detection in the collector was fixed and the data re-collected.
3. **A wrong document was matched (Electro Rent).**
   - It was excluded in `prepare_dataset.py`.
4. **Near-duplicate false positives:** CMA template notices of different deals share about 60% of their text.
   - A company-overlap guard and the containment measure were added.
   - F1 went from 0.36 to 0.88. The threshold was chosen on the duplicate gold set, which is disclosed.
5. **The BERT router was under-fitted at 3 epochs** (test accuracy 0.45).
   - It was retrained for 10 epochs, with the best epoch chosen by validation accuracy (never test accuracy).
6. **Contradiction checker.**
   - "Approved unconditionally" and "cleared" were treated as different decisions. This was fixed after error analysis on the pair set, which is disclosed.
   - "Approved" vs "conditional" and "concerns" vs "outcome" were flagged as genuine contradictions inside one press release. The procedural-level rule fixed this, and was found with a development question.
7. **Verifier, first design** (maximum NLI score over all evidence sentences): accuracy 0.57.
   - Almost every claim found some related sentence that the small NLI model called a contradiction.
   - It was redesigned with evidence-sentence selection, the same-regulator rule and a two-party topic guard.
   - Because this used `eval/claims.csv`, that file became a development set, and a new held-out set `eval/claims_test.csv` was written before the final run.
8. **Patch-script bug:** `\b` in a regular expression was written as a backspace character, which silently disabled the regulator rule. It was found by debugging single claims.
9. **Unfair multi-hop comparison:** the "bigger top-k" baseline received more passages than the iterative method. It was fixed to use the same passage budget.
10. **Multi-step retrieval was only used for some router intents,** so a routing error switched it off. The gap check now runs for every question.
11. **The verifier sentence splitter broke "Inc. of VMware" into two claims.**
    - The splitter from the preprocessing module is now used.
    - The held-out test was run before and after this bug fix, and both results are reported (0.800, then 0.767).
12. **NLI model size:** xsmall and base were compared on the development claims only. Both scored 0.883, so xsmall was kept.
13. **Streamlit's newest pyarrow needs NumPy 2**, which could break the other models. pyarrow is pinned to 17.0.0, which works with NumPy 1.26.
14. **Negative result kept:** the answer-level hop-removal test showed no gain with Qwen-0.5B. It is reported as it is, next to the evidence-level test, which shows the dependence. (With Qwen-1.5B the answer-level effect is clear: 0.222 vs 0.149.)
15. **Recommendations not adopted** (BGE-small embeddings, stemming or lemmatisation, threshold 0.7): they were measured on test queries, and adopting them would mean tuning on the test set.
16. **Manual verification of the AI-drafted ground truth** by the student: all 58 reference answers were checked against the source documents and 10 were corrected (`eval/verification_log.md`).
    - Typical problem: an answer that did not fully answer the question, e.g. it gave a penalty's amount but not its reason, or listed 2 of the 4 documents asked for.
    - All evaluations were re-run with the corrected answers.
17. **Excel corrupted the CSV files** (dates, `TRUE`/`FALSE`, 8 evidence quotes). The files were regenerated from the scripts, and the generators now keep the `checked_by` names.
18. **The independent router test changed the conclusion.** On the AI-assisted test queries the rule router seemed best (0.76 vs 0.67). On 28 questions written by a classmate, BERT is clearly better (0.82 vs 0.61). The report's router recommendation was changed accordingly.
19. **Generator changed from Qwen-0.5B to Qwen-1.5B** after the full 55-question run: KFR 0.458 vs 0.399, correct abstention on all unanswerable questions without the verifier (0.5B: 1 of 6), and the answers use the later retrieval hops. All answer evaluations were re-run; the 0.5B results are kept in `results/archive_qwen05_main/`. 0.5B stays selectable as the fast option.
20. **User interface moved from Gradio to Streamlit** (`streamlit_app.py`); the Gradio version was removed. 


## Known risks of AI use, and the mitigation

- **Circular checking:** the AI wrote both the system and the test questions. Mitigations:
  - a classmate-written router test set (`eval/router_test_classmate.csv`)
  - classmate verification of answers (`checked_by`)
  - real pairs and synthetic pairs are reported separately
- **Hallucinated facts in the ground truth:** every fact needs a verbatim quote that a script finds in the source document.

Signed: **[Akshay Myakal, 15-12-26]**
