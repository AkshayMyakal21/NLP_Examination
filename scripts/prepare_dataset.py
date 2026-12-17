"""Curate data/manifest.csv into data/documents.csv: drop wrong matches, mark the distractor and hold-out
documents, add event labels and create the synthetic documents.

  python scripts/prepare_dataset.py
"""
import csv, hashlib, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.loaders import load_document  # noqa: E402

RAW_MANIFEST = ROOT / "data" / "manifest.csv"
OUT = ROOT / "data" / "documents.csv"
SYN_DIR = ROOT / "data" / "synthetic"

# 1. wrong matches from the keyword search ("UK arm" is not NVIDIA/Arm)
EXCLUDE = ["D03_CMA_NEWS_cma-requires-electro-rent"]

# 2. distractor: a different, older deal about the same target company
RELABEL = {"D01_EC_IP-08-590": "X01"}

# 3. hold-out set for the live "upload a new document" demo
#    H01 = a deal the system has never seen; D05 abandonment = changes an existing answer
HOLDOUT_PREFIXES = ["H01_", "D05_EC_STATEMENT-24-521", "D05_EC_MEX-24-567"]

# 4. event-type labels, assigned by hand after reading each document title and lead paragraph
#    opened | concerns | cleared | cleared_conditions | blocked | abandoned | timeline | other
EVENT_LABELS = {
    "D01_EC_MEX-23-2784": "cleared_conditions", "D01_EC_IP-23-2705": "cleared_conditions",
    "D01_EC_MEX-22-6729": "opened", "D01_EC_IP-22-6578": "opened", "D01_EC_IP-08-590": "cleared",
    "D01_CMA_NEWS_cma-narrows": "concerns", "D01_CMA_NEWS_microsoft-activision-deal-could-lead": "concerns",
    "D01_CMA_NEWS_microsoft-activision-deal-could-harm": "concerns",
    "D01_CMA_NEWS_microsoft-activision-deal-prevented": "blocked",
    "D01_CMA_NEWS_new-microsoft-activision": "cleared_conditions",
    "D01_CMA_CASE_microsoft-slash-activision-blizzard-merg": "timeline",
    "D01_CMA_CASE_microsoft-slash-activision-blizzard-ex-c": "timeline",
    "D01_CMA_PDF_Commencement_notice": "opened", "D01_CMA_PDF_Microsoft_Activision_Summary_phase": "concerns",
    "D01_CMA_PDF_Decision_to_refer": "concerns", "D01_CMA_PDF_Microsoft_Activision_Overview": "blocked",
    "D01_CMA_PDF_MS_A_Summary_of_Final_Decision": "other",
    "D01_CMA_PDF_Notification_of_commencement": "opened",
    "D01_CMA_PDF_MS_A_phase_1_decision_summary": "cleared_conditions",
    "D02_EC_MEX-23-3824": "cleared_conditions", "D02_EC_IP-23-3777": "cleared_conditions",
    "D02_EC_MEX-23-2222": "concerns", "D02_EC_IP-23-2146": "concerns",
    "D02_EC_MEX-22-7867": "opened", "D02_EC_IP-22-7835": "opened",
    "D02_CMA_NEWS_cma-clears": "cleared", "D02_CMA_CASE": "timeline",
    "D02_CMA_PDF_Broadcom_VMware_Notice": "opened", "D02_CMA_PDF_Summary_of_Phase_1": "concerns",
    "D02_CMA_PDF_A_Broadcom_VMware_Decision_to_refer": "concerns",
    "D02_CMA_PDF_A_Notice_of_acceptance": "other",
    "D02_CMA_PDF_Summary_of_provisional": "cleared", "D02_CMA_PDF_Summary_of_final": "cleared",
    "D03_EC_IP-21-5624": "opened", "D03_CMA_NEWS_cma-to-investigate": "opened",
    "D03_CMA_NEWS_cma-finds": "concerns", "D03_CMA_NEWS_nvidia-abandons": "abandoned", "D03_CMA_CASE": "timeline",
    "D04_EC_MEX-23-6746": "abandoned", "D04_EC_STATEMENT-23-6715": "abandoned",
    "D04_EC_MEX-23-5905": "concerns", "D04_EC_IP-23-5778": "concerns",
    "D04_EC_MEX-23-4104": "opened", "D04_EC_IP-23-4082": "opened", "D04_EC_MEX-23-904": "opened",
    "D04_CMA_NEWS": "concerns", "D04_CMA_CASE": "timeline", "D04_CMA_PDF_Notice": "opened",
    "D04_CMA_PDF_Adobe_Figma_Summary": "concerns", "D04_CMA_PDF_Decision_to_refer": "concerns",
    "D04_CMA_PDF_Summary_of_provisional": "concerns",
    "D05_EC_MEX-24-567": "abandoned", "D05_EC_STATEMENT-24-521": "abandoned",
    "D05_EC_MEX-23-6141": "concerns", "D05_EC_IP-23-5990": "concerns",
    "D05_EC_MEX-23-3750": "opened", "D05_EC_IP-23-3702": "opened",
    "D05_CMA_CASE": "timeline", "D05_CMA_PDF_Notice": "opened", "D05_CMA_PDF_Summary": "cleared",
    "D06_EC_MEX": "cleared", "D06_EC_IP": "cleared", "D06_CMA_CASE": "timeline",
    "D06_CMA_PDF_110122": "opened", "D06_CMA_PDF_Microsoft_Nuance_Decision": "cleared",
    "D07_EC_MEX-20-2491": "cleared_conditions", "D07_EC_IP-20-2484": "cleared_conditions",
    "D07_EC_MEX-20-1454": "opened", "D07_EC_IP-20-1446": "opened",
    "D08_EC_MEX-23-5726": "other", "D08_EC_MEX-22-670": "cleared_conditions", "D08_EC_IP-22-652": "cleared_conditions",
    "D08_CMA_CASE": "timeline", "D08_CMA_PDF_Notice": "opened", "D08_CMA_PDF_Facebook_Kustomer": "cleared",
    "D09_CMA_NEWS_cma-directs": "blocked", "D09_CMA_NEWS_facebook-s-purchase": "concerns",
    "D09_CMA_NEWS_facebook-s-takeover": "concerns", "D09_CMA_NEWS_cma-welcomes": "other",
    "D09_CMA_NEWS_cma-orders": "blocked", "D09_CMA_NEWS_cat-endorses": "other", "D09_CMA_CASE": "timeline",
    "D09_CMA_PDF_Facebook_GIPHY_Summary_of_P1": "concerns", "D09_CMA_PDF_Facebook_GIPHY_Decision_to_refer": "concerns",
    "D09_CMA_PDF_Facebook_GIPHY_Summary_of_Provis": "concerns", "D09_CMA_PDF_Meta_Penalty": "other",
    "D09_CMA_PDF_Facebook_GIPHY_Remittal": "blocked", "D09_CMA_PDF_Meta_GIPHY_case_closure": "other",
    "D10_EC_MEX": "cleared", "D10_CMA_CASE": "timeline", "D10_CMA_PDF": "opened",
    "D11_EC_MEX": "cleared", "D11_EC_IP": "cleared", "D11_CMA_CASE": "timeline", "D11_CMA_PDF": "opened",
    "D12_EC_MEX": "cleared",
    "D13_CMA_CASE": "timeline", "D13_CMA_PDF_Commencement": "opened", "D13_CMA_PDF_Summary": "cleared",
    "D14_CMA_CASE": "timeline", "D14_CMA_PDF_Commencement": "opened", "D14_CMA_PDF_Summary": "cleared",
    "D15_CMA_NEWS": "opened", "D15_CMA_CASE": "timeline", "D15_CMA_PDF_1_MS_OAI_Commencement": "opened",
    "D15_CMA_PDF_1_MS_OAI_Summary": "cleared",
    "H01_EC": "cleared_conditions", "H01_CMA_NEWS": "concerns", "H01_CMA_CASE": "timeline",
    "H01_CMA_PDF_Commencement": "opened", "H01_CMA_PDF_Summary": "concerns",
}

# 5. SYNTHETIC contradiction documents. Each copies ONE real passage and changes exactly ONE fact.
#    They are stored separately, flagged synthetic=True, and are only used to evaluate
#    contradiction detection (the real corpus contains no genuine contradictions).
#    (id, base document prefix, original text, replacement text, type of change)
SYNTHETIC = [
    ("S01", "D02_CMA_NEWS_cma-clears", "The CMA has cleared Broadcom's $69 billion purchase of VMware",
     "The CMA has blocked Broadcom's $69 billion purchase of VMware", "decision"),
    ("S02", "D06_EC_IP-21-7067", "The European Commission has approved unconditionally,",
     "The European Commission has prohibited,", "decision"),
    ("S03", "D01_EC_IP-23-2705", "The approval is conditional on full compliance with the commitments offered by Microsoft.",
     "The approval is unconditional and Microsoft did not have to offer any commitments.", "decision"),
    ("S04", "D05_CMA_CASE", "16 June 2023: The CMA has cleared the anticipated acquisition by Amazon.com, Inc of iRobot Corporation.",
     "16 June 2023: The CMA has referred the anticipated acquisition by Amazon.com, Inc of iRobot Corporation "
     "for an in-depth phase 2 investigation.", "decision"),
    ("S05", "D03_CMA_CASE", "8 February 2022: The CMA has cancelled its merger inquiry into the anticipated acquisition by NVIDIA Corporation of Arm Limited.",
     "8 February 2022: The CMA has cleared the anticipated acquisition by NVIDIA Corporation of Arm Limited.", "decision"),
    ("S06", "D05_CMA_PDF_Summary", "for $1.7 billion on 4 August 2022", "for $2.4 billion on 4 August 2022", "value"),
    ("S07", "D01_CMA_PDF_Microsoft_Activision_Summary_phase", "for a purchase price of USD 68.7 billion",
     "for a purchase price of USD 75.2 billion", "value"),
    ("S08", "D04_CMA_NEWS", "the $20bn deal would", "the $28bn deal would", "value"),
    ("S09", "D04_CMA_CASE", "18 December 2023: The CMA has cancelled its merger inquiry",
     "2 February 2024: The CMA has cancelled its merger inquiry", "date"),
    ("S10", "D07_EC_IP-20-2484", "The approval is conditional on full compliance with a commitments package offered by Google.",
     "The approval is unconditional; Google was not required to offer any commitments.", "decision"),
    ("S11", "D08_CMA_CASE", "27 September 2021: The CMA has cleared the anticipated acquisition by Facebook, Inc. of Kustomer, Inc.",
     "27 September 2021: The CMA has referred the anticipated acquisition by Facebook, Inc. of Kustomer, Inc. "
     "for an in-depth phase 2 investigation.", "decision"),
    ("S12", "D09_CMA_PDF_Meta_Penalty", "it has imposed a penalty of £1.5 million", "it has imposed a penalty of £15 million", "value"),
    ("S13", "D11_CMA_CASE", "7 August 2024: The CMA has cleared the anticipated acquisition",
     "7 November 2024: The CMA has cleared the anticipated acquisition", "date"),
    ("S14", "D10_CMA_CASE", "The CMA has cleared the anticipated acquisition by Advanced Micro Devices, Inc. of Xilinx, Inc.",
     "The CMA has cleared the anticipated acquisition by Intel Corporation of Xilinx, Inc.", "entity"),
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def match_prefix(doc_id, table):
    hits = [k for k in table if doc_id.startswith(k)]
    return table[max(hits, key=len)] if hits else None


def main():
    rows = list(csv.DictReader(open(RAW_MANIFEST, encoding="utf-8")))
    out = []
    for r in rows:
        if any(r["doc_id"].startswith(p) for p in EXCLUDE):
            continue
        for p, new_deal in RELABEL.items():
            if r["doc_id"].startswith(p):
                r["deal_id"] = new_deal
                r["note"] = (r["note"] + " distractor: different, older deal about the same target").strip()
        r["split"] = "holdout" if any(r["doc_id"].startswith(p) for p in HOLDOUT_PREFIXES) else "corpus"
        label = match_prefix(r["doc_id"], EVENT_LABELS)
        if label is None:
            raise SystemExit(f"No event label for {r['doc_id']}")
        r["event_label"] = label
        out.append(r)

    # synthetic documents
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {r["doc_id"]: r for r in out}
    syn_rows = []
    for sid, base_prefix, original, replacement, change in SYNTHETIC:
        base = [r for r in out if r["doc_id"].startswith(base_prefix)]
        assert len(base) == 1, f"{sid}: base prefix {base_prefix} matched {len(base)} docs"
        base = base[0]
        text = load_document(ROOT / base["path"])["text"]
        paragraphs = [norm(p) for p in text.split("\n\n")]
        para = next((p for p in paragraphs if norm(original) in p), None)
        if para is None:   # PDFs break lines inside paragraphs: fall back to a sentence window
            flat = norm(text)
            i = flat.find(norm(original))
            assert i >= 0, f"{sid}: original text not found in {base['doc_id']}"
            start = flat.rfind(". ", 0, i) + 2 if flat.rfind(". ", 0, i) > 0 else 0
            end = flat.find(". ", i + len(original))
            para = flat[start: end + 1 if end > 0 else len(flat)]
        changed = para.replace(norm(original), replacement)
        assert changed != para
        body = f"{changed}\n"
        path = SYN_DIR / f"{sid}_from_{base['doc_id'][:40]}.txt"
        path.write_text(body, encoding="utf-8")
        syn_rows.append({**{k: "" for k in out[0]}, "doc_id": f"{sid}_SYN_{base['doc_id'][:30]}",
                         "deal_id": base["deal_id"], "source": "SYNTHETIC (author-modified copy)", "format": "txt",
                         "title": f"Synthetic variant of: {base['title'][:80]}", "date": base["date"],
                         "url": base["url"], "licence": base["licence"] + " (modified)", "fetched": base["fetched"],
                         "sha256": hashlib.sha256(body.encode()).hexdigest(),
                         "path": path.relative_to(ROOT).as_posix(), "split": "synthetic", "synthetic": True,
                         "note": f"base={base['doc_id']}; change={change}; original='{original}'; new='{replacement}'",
                         "event_label": base["event_label"]})
    all_rows = out + syn_rows
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    from collections import Counter
    print("documents:", Counter(r["split"] for r in all_rows))
    print("formats  :", Counter(r["format"] for r in all_rows))
    print("labels   :", Counter(r["event_label"] for r in out))
    print("deals    :", len({r['deal_id'] for r in out}))
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
