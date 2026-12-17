# Verification log: reference answers and facts

This log records the independent check of the ground truth that the exam requires: "independently verified reference answers".

For each query in `eval/queries.csv`, the checker:
1. read the question and the reference answer
2. looked up its facts (`fact_ids`) in `data/fact_table.csv`
3. opened every document in `relevant_docs` (in `data/raw/`, or the original `url`)
4. confirmed each part of the answer (who, what, which company, when, how much) against the document text
5. confirmed that the answer actually answers the question

If everything is correct, the checker's name goes in the `checked_by` column. If something is wrong, it is corrected here first.

Corrections are also made in `scripts/build_eval_sets.py`, so regenerating the CSV does not undo them.

## Corrections

| Query/fact | Problem found | Change made | Checked by |
|---|---|---|---|
| Q01 | The facts were correct (EC, Statement of Objections, Broadcom, VMware, 12 April 2023), but the old question asked *which documents* mention the Statement of Objections, and the answer named none. | The question was changed to "What did the European Commission send to Broadcom in April 2023?". The answer is unchanged and now fits the question. | Akshay |
| Q05 | The question asks *what* penalty the CMA imposed, but the answer gave only the amount and the companies, not what the penalty was for. | Per the penalty decision (D09_CMA_PDF_Meta_Penalty_Decision, paragraphs 1–2), the answer now reads: £1.5 million, for failing to comply with the initial enforcement order of 9 June 2020 by not informing the CMA or seeking its consent before key staff left. | Akshay |
| Q09 | The question asks *which documents* mention Ubisoft. A search of all 104 corpus documents found 4, but the answer described only "the CMA's September 2023 documents" (one of them dated October 2023), and `relevant_docs` listed only 2. | The answer now names all 4 CMA documents: the 22 Sep 2023 news release, the ex-cloud case page, the ex-cloud phase 1 summary, and the 2022 phase 1 summary of the original deal (where Ubisoft appears as a cloud gaming entrant). The 2 missing documents were added to `relevant_docs` through `EXTRA_DOCS` in `build_eval_sets.py`. | Akshay |
| Q07 | The answer ("The UK CMA, on 27 September 2024.") was correct but only a fragment; it did not state what the CMA said. | The answer now reads: "The UK CMA: on 27 September 2024 it decided that Amazon's partnership with Anthropic does not qualify for investigation under the merger provisions of the Enterprise Act 2002." The wording follows the CMA case page. The question is unchanged. | Akshay |
| Q15 | The question asks only *what the worry was*, but the answer also listed procedural steps the question did not ask for (in-depth probe on 6 July 2023, Statement of Objections on 27 November 2023). | The steps were removed. The answer now states only the concern, worded after IP/23/3702 and IP/23/5990: restricting competition in robot vacuum cleaners by hampering rivals (delisting, reduced visibility on Amazon's marketplace), and at the opening also strengthening Amazon's position as a marketplace provider. | Akshay |
| Q20 | The facts were correct, but the wording was loose. It did not say clearly what changed (block → approval), "cloud gaming rights" was imprecise (the documents say cloud streaming rights outside the EEA), and "cleared" hid how the approval happened (undertakings accepted, consent granted). | The answer was reworded with the same facts and dates (26 April 2023 blocked; 13 October 2023 restructured deal approved: undertakings accepted, consent granted). | Akshay |
| Q34 | The answer was correct but did not explain why "Activision" is ambiguous. It looked as if two different companies were meant. Discussed whether only Vivendi should count (Activision Inc. became Activision Blizzard). Decision: keep both, because the 2023 EC and CMA documents explicitly call Activision Blizzard "Activision" (IP/23/2705: "Activision Blizzard ('Activision')"). | The answer was reworded into two parts: (1) Vivendi's acquisition of Activision Inc., approved by the EC in April 2008; (2) Microsoft's acquisition of Activision Blizzard, also called "Activision" in the documents, approved by the EC with conditions in May 2023 and, restructured, by the CMA in October 2023. | Akshay |
| Q35 | The question asks what each regulator decided, but the answer gave only the outcomes ("cleared with conditions", "cleared"), without the conditions or the reasons. | The answer was extended from IP/23/3777 and the CMA news release of 21 Aug 2023. EC: cleared with conditions on 12 July 2023, harm found for FC HBAs, commitments giving rivals (e.g. Marvell) access to interoperability information and driver source code. CMA: cleared on 21 Aug 2023 after Phase 2, no substantial lessening of competition in server hardware components in the UK. | Akshay |
| Q36 | The question has two parts (which regulator blocked it, and was the decision later changed), but the answer did not explicitly answer the second part with "yes" or say why it changed. | The answer was reworded to answer both parts: the UK CMA blocked it on 26 April 2023 (bridge: Call of Duty → Activision). Yes, it changed: after the restructuring (cloud streaming rights outside the EEA sold to Ubisoft), the CMA approved the restructured deal on 13 October 2023. | Akshay |
| Q39 | The answer gave only the EC outcome ("cleared with conditions on 12 July 2023"), not what the decision contained. | The answer was extended with the EC conditions from IP/23/3777, the same wording as Q35: harm found for FC HBAs; commitments giving rivals such as Marvell access to interoperability information and driver source code. The bridge step (CMA Phase 2 clearance on 21 August 2023 → Broadcom/VMware) is now stated explicitly. | Akshay |

## Other incidents

- **13 Dec 2026:** `queries.csv` and `fact_table.csv` were opened and saved in Excel. Excel rewrote `True`/`False` as `TRUE`/`FALSE`, turned ISO dates into `DD-MM-YYYY`, and changed 8 evidence quotes ("18 April 2023" → "18-Apr-23").
  - Both files were regenerated from the scripts, and the `checked_by` names were kept. The fact table quotes were re-verified (79/79).
  - From now on, edit these files in VS Code, not Excel.

## Note on earlier results

The evaluation results in `results/` (answers, key-fact recall) were computed before these corrections. Re-run `scripts/eval_answers.py` once all checks are finished, so that the reported numbers use the verified reference answers.
