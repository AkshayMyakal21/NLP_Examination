"""Summarise answer runs (results/answers_<tag>.json): abstention, and key-fact recall of shown vs withheld answers.

  python scripts/analyse_answers.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

WITHHOLD = {"UNSUPPORTED", "ABSTAINED"}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def analyse(rows):
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    shown = [r for r in ans if r["verdict"] not in WITHHOLD]
    held = [r for r in ans if r["verdict"] in WITHHOLD]
    return {"n": len(rows),
            "kfr_all_answerable": mean([r["kfr"] for r in ans]),
            "semantic_sim": mean([r.get("semantic_sim") for r in ans]),
            "llm_abstain_unanswerable": mean([float(r["abstained"]) for r in una]),
            "system_abstain_unanswerable": mean([float(r["verdict"] in WITHHOLD) for r in una]),
            "system_abstain_answerable": mean([float(r["verdict"] in WITHHOLD) for r in ans]),
            "kfr_shown": mean([r["kfr"] for r in shown]), "n_shown": len(shown),
            "kfr_withheld": mean([r["kfr"] for r in held]), "n_withheld": len(held),
            "avg_generation_s": mean([r["timings"].get("generation_s") for r in rows]),
            "avg_total_s": mean([r["total_s"] for r in rows]),
            "avg_prompt_tokens": mean([r["prompt_tokens"] for r in rows])}


def main():
    out = {}
    main_rows = None
    for f in sorted(p for p in config.RESULTS_DIR.glob("answers_*.json") if p.stem != "answers_analysis"):
        d = json.load(open(f))
        tag = d["summary"]["tag"]
        out[tag] = analyse(d["rows"])
        if tag == "main":
            main_rows = d["rows"]
    subset_ids = None
    for tag in ("qwen05", "qwen15", "ctx300"):
        p = config.RESULTS_DIR / f"answers_{tag}.json"
        if p.exists():
            subset_ids = [r["qid"] for r in json.load(open(p))["rows"]]
    if main_rows and subset_ids:
        out["main_subset14"] = analyse([r for r in main_rows if r["qid"] in subset_ids])
    for k, v in out.items():
        print(k, v)
    json.dump(out, open(config.RESULTS_DIR / "answers_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
