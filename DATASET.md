# Dataset: Tech merger reviews by competition regulators

**Domain:** news analysis of official regulator announcements about big technology mergers.
The system reports **what regulators announced and when**; it does **not** do legal reasoning.

## 1. Why this dataset
- **Short, plain-English documents** (median ~600 words), so every answer can be read and checked by hand.
- **Openly licensed**, written by public bodies, with no personal data collected on purpose.
- **Several authorities report on the same deals**, so the data naturally contains the confusable
  differences the exam asks about: different regulator (entity), different date (reporting period),
  conditional vs unconditional (scope), and USD vs EUR or Facebook vs Meta (terminology).
- **Not used in any course exercise** (the course used Wikipedia, 20 Newsgroups and toy examples).

## 2. Provenance and licences

| Source | Format | Licence | How collected |
|---|---|---|---|
| European Commission press releases, statements, Daily News items | JSON (press corner API) | CC BY 4.0, Commission reuse policy (Decision 2011/833/EU). Attribution: © European Union | `scripts/collect_data.py`, `ec.europa.eu/commission/presscorner/api` |
| UK CMA press releases | HTML | Open Government Licence v3.0 | GOV.UK content API |
| UK CMA case pages (official timeline) | HTML | Open Government Licence v3.0 | GOV.UK content API |
| UK CMA decision summaries and notices (≤ 15 pages) | PDF | Open Government Licence v3.0 | attachments of the CMA case pages |
| Synthetic contradiction documents | TXT | derived from the above (modified) | `scripts/prepare_dataset.py` |

- Every file is listed in `data/manifest.csv` (raw) and `data/documents.csv` (curated), with URL, licence, fetch date and SHA-256 hash.
- **Only documents written by the regulators** are kept. Submissions by companies and third parties on the CMA case pages are skipped, because the CMA's licence does not cover them.
- **The US FTC was planned but not included.** Its website blocked automated access (HTTP 404 for every page, including the home page). Pages saved by hand in a browser can be added to `data/raw/ftc/` and ingested like any other document.
- The **raw texts are not redistributed** with the submission. The collection scripts rebuild the dataset from the URLs.

## 3. Scope

| | |
|---|---|
| Deals | 15 tech deals (D01–D15), 1 hold-out deal (H01 Synopsys/Ansys) and 1 distractor (X01: Vivendi/Activision 2008) |
| Period | 2008, then 2019–2025 |
| Documents | 104 corpus + 8 hold-out + 14 synthetic = 126 |
| Formats | PDF 40, JSON 39, HTML 33, TXT 14 |
| Size | about 100k words |

The deals are Microsoft/Activision Blizzard, Broadcom/VMware, NVIDIA/Arm, Adobe/Figma, Amazon/iRobot, Microsoft/Nuance, Google/Fitbit, Meta/Kustomer, Meta/Giphy, AMD/Xilinx, HPE/Juniper, NVIDIA/Mellanox, Microsoft/Inflection AI, Amazon/Anthropic and Microsoft/OpenAI. Illumina/Grail was dropped because it is genomics, not tech.

## 4. Curation decisions (`scripts/prepare_dataset.py`)
1. **Removed:** one wrong keyword match ("CMA requires Electro Rent to sell its UK arm" is not about NVIDIA/Arm).
2. **Distractor:** the 2008 EC release on *Vivendi* acquiring Activision is kept as deal `X01`. It tests entity/period disambiguation ("Who acquired Activision?").
3. **Hold-out (8 docs, not indexed):** all Synopsys/Ansys documents (an unseen deal), plus the EC statement on Amazon/iRobot's abandonment, which changes an existing answer. They are uploaded live in the demo.
4. **Event labels:** each document was labelled by hand as opened / concerns / cleared / cleared_conditions / blocked / abandoned / timeline / other. These are the gold labels for document classification.
5. **Synthetic contradictions (14):** a real passage with **exactly one fact changed** (decision, date, value or acquirer). They are stored in `data/synthetic/`, flagged `synthetic=True` and **used only to evaluate contradiction detection**, because official regulators do not contradict themselves. Every change is listed in the `note` column.

## 5. Ground truth
- `data/fact_table.csv`: 79 facts (deal, regulator, event, date, value). Each has a **verbatim quote** that a script checks against the document text (79/79 verified). 60 facts are confirmed by a **second document** (`two_source=True`).
- `eval/queries.csv`: 58 test queries in 7 types (exact, semantic, temporal, relationship, multi-hop, contradiction, unanswerable), each with a reference answer, its fact IDs and the gold evidence documents. Three queries need the hold-out upload. 46 use only two-source facts.
- `eval/contradiction_pairs.csv`: 14 genuine (synthetic) contradictions and 16 real pairs labelled period / entity / scope / terminology / consistent.
- `eval/claims.csv`: 60 claims for the verifier (20 supported, 20 refuted, 20 not enough info). The not-enough-info claims were checked to be absent from the corpus.
- **Independent verification:** the `checked_by` columns are filled in by a classmate, who re-checks every reference answer against the cited paragraph. Agreement is reported in the evaluation.
- The **evaluation files are never used for training or tuning.** The intent classifier is trained on template questions (`data/intent/`), and a leakage check removes any question with token Jaccard ≥ 0.6 to an evaluation query.

## 6. Limitations
- **Small corpus:** about 100 documents. Differences between exact and approximate indexes will be small at this scale, and this is reported honestly.
- **Only two jurisdictions** (EU, UK). US, Chinese and other decisions are missing, which is why those questions are *unanswerable* by design.
- **Genuine contradictions are synthetic.** The precision and recall reported for contradiction detection measure detection of injected one-fact changes, not of real-world disputes.
- **Famous deals:** language models may already know some facts (memorisation). This is checked with a closed-book baseline (the LLM answers without retrieval).
- **Single-source facts:** 19 facts have only one source document. Queries that rely on them are flagged.
- **PDF text extraction** loses table layout; the CMA summaries are mostly prose, so the impact is small.
- **The domain sits close to legal text.** Terms are explained in the glossary below. The system does not interpret law.

## 7. Personal data
The documents name **public officials acting in their official role** (e.g. a Commissioner or the CMA chief executive) and some company executives. No private individuals are targeted, and no data on people is collected on purpose. PERSON is extracted as an ordinary entity type, but the system builds **no profiles and no per-person aggregation**.

## 8. Glossary (what you need to know to defend the data)

| Term | Meaning |
|---|---|
| Phase 1 | first, short review (about 40 working days in the UK, 25 in the EU) |
| Phase 2 / in-depth investigation | longer, detailed review opened when Phase 1 finds possible harm |
| SLC | "substantial lessening of competition", the UK legal test for harm |
| Statement of Objections | EC's formal written list of its preliminary concerns |
| Commitments / remedies | promises by the buyer (e.g. licences, divestments) that fix the concerns |
| Cleared with conditions | approved only if the buyer keeps those promises |
| Undertakings in lieu (of reference) | UK: remedies accepted in Phase 1 instead of opening Phase 2 |
| Blocked / prohibited / prevented | the deal is not allowed |
| Divestment | the buyer must sell (part of) the business it bought |
| Abandoned / cancelled | the companies gave up the deal; the regulator closes its case |
| Article 22 referral | EU member states ask the Commission to review a deal below EU thresholds |
| Does not qualify | the deal is not a merger under the law (e.g. a partnership without control) |
| Remittal | a court sends a decision back to the regulator to be re-taken |
