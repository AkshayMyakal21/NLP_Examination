"""Multi-step retrieval with a gap check (missing company, missing regulator, bridge entity)."""
import re

import config
from src.extract import ALIASES, companies_in
from src.preprocess import lexical_tokens

BRIDGE_CUES = re.compile(r"\b(the company that|the buyer of|the company which|which buyer|which .* also|the deal (that|the)|"
                         r"the acquirer of|the regulator that|makes|bought|for the deal)\b", re.I)
BOTH_REGULATORS = re.compile(r"\b(eu and (the )?uk|ec and (the )?cma|cma and (the )?(ec|commission)|both regulators|"
                             r"regulators|same terms|differently|european commission and)\b", re.I)
REGULATORS = {"European Commission": re.compile(r"\b(eu|ec|european commission|commission)\b", re.I),
              "UK CMA": re.compile(r"\b(uk|cma|competition and markets)\b", re.I)}


def _keywords(query, n=6, drop=()):
    """Question words for a sub-query, without the names of other companies."""
    drop_toks = {t for d in drop for t in lexical_tokens(d)}
    return " ".join([t for t in lexical_tokens(query) if t not in drop_toks][:n])


def find_gaps(query, hits, kb, used_bridges):
    """Return a list of gaps: (type, value, sub_query, restrict_source)."""
    ev_text = " ".join(h["text"] for h in hits)
    ev_companies = companies_in(ev_text)
    ev_sources = {kb.docs[h["doc_id"]]["source"] for h in hits}
    gaps = []
    # 1. every company named in the question must appear in the evidence
    q_companies = companies_in(query)
    for c in q_companies:
        if c not in ev_companies:
            others = [o for o in q_companies if o != c] + [a for a, v in ALIASES.items() if v in q_companies and v != c]
            gaps.append(("missing_company", c, f"{c} {_keywords(query, drop=others)}", None))
    # 2. comparisons across regulators need evidence from both
    if BOTH_REGULATORS.search(query):
        for reg in ("European Commission", "UK CMA"):
            if not any(reg.split()[-1] in s for s in ev_sources):
                gaps.append(("missing_regulator", reg, query, reg.split()[-1]))
    # 3. bridge: the question describes an entity instead of naming it -> follow the companies found
    if BRIDGE_CUES.search(query):
        q_comp = set(companies_in(query))
        counts = {}
        for h in hits[:3]:
            for c in companies_in(h["text"]):
                if c not in q_comp and c not in used_bridges:
                    counts[c] = counts.get(c, 0) + 1
        for c, _ in sorted(counts.items(), key=lambda x: -x[1])[:1]:
            gaps.append(("bridge_entity", c, f"{c} {_keywords(query, drop=list(q_comp))}", None))
    return gaps


def iterative_search(kb, query, k=None, max_rounds=None, per_gap=3, strategy=None, include_synthetic=False,
                     rerank=None):
    strategy = strategy or config.DEFAULT_STRATEGY
    k = k or config.TOP_K
    max_rounds = max_rounds or config.MAX_RETRIEVAL_ROUNDS
    ranked, trace = kb.search(query, strategy, k=k, include_synthetic=include_synthetic, rerank=rerank, return_trace=True)
    evidence = kb.hits(ranked)
    for h in evidence:
        h["round"] = 1
    rounds = [{"round": 1, "query": query, "new_docs": sorted({h["doc_id"] for h in evidence}),
               "intent": trace.get("intent")}]
    used_bridges, done_gaps = set(), set()
    for r in range(2, max_rounds + 1):
        gaps = [g for g in find_gaps(query, evidence, kb, used_bridges) if (g[0], g[1]) not in done_gaps]
        rounds[-1]["gaps"] = [f"{g[0]}: {g[1]}" for g in gaps]
        if not gaps:
            break
        new = []
        seen = {h["chunk_id"] for h in evidence}
        for gtype, value, sub_q, src in gaps[:2]:
            done_gaps.add((gtype, value))
            if gtype == "bridge_entity":
                used_bridges.add(value)
            restrict = kb.chunks_where(source=src) if src else None
            res = kb.hits(kb.search(sub_q, "hybrid", k=per_gap + 5, include_synthetic=include_synthetic,
                                    rerank=rerank, restrict=restrict))
            # a new hop should bring NEW documents: prefer passages from documents not yet in the evidence
            have_docs = {h["doc_id"] for h in evidence + new}
            fresh = [h for h in res if h["chunk_id"] not in seen]
            fresh = sorted(fresh, key=lambda h: h["doc_id"] in have_docs)        # stable: new docs first
            for h in fresh[:per_gap]:
                h["round"] = r; h["gap"] = f"{gtype}: {value}"
                seen.add(h["chunk_id"]); new.append(h)
        rounds.append({"round": r, "query": " | ".join(g[2] for g in gaps[:2]), "new_docs": sorted({h['doc_id'] for h in new}),
                       "gaps_addressed": [f"{g[0]}: {g[1]}" for g in gaps[:2]]})
        if not new:
            rounds[-1]["gaps"] = ["no new evidence found"]
            break
        evidence += new
    else:
        rounds[-1]["gaps"] = [f"{g[0]}: {g[1]}" for g in find_gaps(query, evidence, kb, used_bridges)
                              if (g[0], g[1]) not in done_gaps]
    return evidence, rounds
