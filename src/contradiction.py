"""Contradiction checker: labels two statements as genuine, entity, period, scope, terminology or consistent."""
import re
from datetime import date

import config
from src.extract import ALIASES, canonical, companies_in, extract_dates
from src.nli import symmetric_contradiction

# ---------------------------------------------------------------- decision types and procedural order
# order: 1 = investigation opened / referred, 2 = concerns, 3 = provisional view, 4 = outcome
DECISIONS = [
    ("cleared_unconditional", 4, re.compile(r"\b(approved unconditionally|unconditional\w*|without (any )?conditions)", re.I)),
    ("provisional_clearance", 3, re.compile(r"\bprovisionally (cleared|clears|alleviates)", re.I)),
    ("concerns_dropped", 2, re.compile(r"\b(alleviates? concerns|narrows? (the )?scope of (its )?concerns|no longer)", re.I)),
    ("concerns", 2, re.compile(r"\b(statement of objections|competition concerns|provisionally found|could harm|"
                               r"preliminary view|may reduce competition|substantial lessening|raises? .*concerns)", re.I)),
    ("cleared_conditional", 4, re.compile(r"\b(conditional (up)?on|subject to (conditions|commitments)|accepted undertakings|"
                                          r"undertakings in lieu)", re.I)),
    ("commitments_waived", 4, re.compile(r"\bwaived\b", re.I)),
    ("blocked", 4, re.compile(r"\b(prohibit\w*|prevented|blocked|block the)\b", re.I)),
    ("abandoned", 4, re.compile(r"\b(abandon\w*|terminate\w* (their|the) agreement|cancelled its merger inquiry)", re.I)),
    ("divestment_ordered", 4, re.compile(r"\b(to sell|divest\w*)\b", re.I)),
    ("opened", 1, re.compile(r"\b(opened an in-depth|launch\w* (of )?its merger inquiry|invitation to comment|"
                             r"referred .*(phase 2|in-depth)|has referred|opens? (an )?in-depth)", re.I)),
    ("cleared", 4, re.compile(r"\b(cleared|clears|has approved|approves|approval|grant consent|does not give rise)\b", re.I)),
]
DECISION_ORDER = {name: order for name, order, _ in DECISIONS}
# different wording, same outcome
SAME_OUTCOME = {"cleared_unconditional": "cleared"}


GENERAL_CLEARANCE = {"cleared"}          # "approved"/"cleared" without saying whether conditions apply


def same_decision(d1, d2):
    return SAME_OUTCOME.get(d1, d1) == SAME_OUTCOME.get(d2, d2)


def decisions_conflict(da, db, same_regulator, same_explicit_day):
    """Do two decision types conflict?"""
    if not (da and db) or same_decision(da, db):
        return False
    if not same_regulator:
        return True
    if DECISION_ORDER[da] == DECISION_ORDER[db]:
        return not ({da, db} & GENERAL_CLEARANCE and {da, db} <= {"cleared", "cleared_conditional", "cleared_unconditional"})
    return same_explicit_day


def decision_of(text):
    for name, _, pat in DECISIONS:
        if pat.search(text):
            return name
    return None


# ---------------------------------------------------------------- money
_MONEY = re.compile(r"(\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b|�)\s?(\d+(?:[.,]\d+)?)\s?(billion|bn|million|m)\b", re.I)
_CUR = {"$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP", "�": "GBP?"}


def money_in(text):
    out = set()
    for cur, num, unit in _MONEY.findall(text):
        v = float(num.replace(",", "."))
        v *= 1e9 if unit.lower() in ("billion", "bn") else 1e6
        out.add((_CUR.get(cur.lower(), cur), round(v / 1e6, 1)))   # (currency, value in millions)
    return out


SCOPE_CUES = re.compile(r"\b(consisting of|equity|debt|including|excluding|in total|for breaching|for failing|per cent|"
                        r"of which)\b", re.I)


# ---------------------------------------------------------------- dates
_LEADING_DATE = re.compile(r"^\s*(\d{1,2} [A-Z][a-z]+ \d{4})\s*:")


def statement_date(text, doc_date):
    """Date of the statement: a timeline entry '16 June 2023: ...' wins, otherwise the publication date."""
    m = _LEADING_DATE.match(text)
    if m:
        d = extract_dates(m.group(1))
        if d:
            return d[0]
    return doc_date or None


def _to_date(iso):
    try:
        parts = [int(p) for p in iso.split("-")]
        return date(parts[0], parts[1] if len(parts) > 1 else 6, parts[2] if len(parts) > 2 else 15)
    except Exception:
        return None


def first_surface_names(text):
    """canonical company -> first surface form used for it (to spot 'Facebook' vs 'Meta')."""
    low = text.lower()
    best = {}
    for alias, canon in ALIASES.items():
        if len(alias) < 3 or canon in ("European Commission", "UK CMA", "CAT"):
            continue
        for m in re.finditer(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", low):
            if canon not in best or m.start() < best[canon][0]:
                best[canon] = (m.start(), alias.split()[0])
            break
    return {c: s for c, (_, s) in best.items()}


def regulator_of(source):
    s = (source or "").lower()
    if "commission" in s:
        return "EC"
    if "cma" in s or "competition and markets" in s:
        return "CMA"
    return s or None


# ---------------------------------------------------------------- the checker
def compare(a, b, nli_threshold=None, use_nli=True):
    """a, b = {"text", "source", "date"} -> {"label", "reasons", "nli_contradiction", "signals"}"""
    thr = config.CONTRADICTION_THRESHOLD if nli_threshold is None else nli_threshold
    ta, tb = a["text"], b["text"]
    reasons = []

    ra, rb = regulator_of(a.get("source")), regulator_of(b.get("source"))
    da, db = decision_of(ta), decision_of(tb)
    ma, mb = money_in(ta), money_in(tb)
    ca, cb = set(companies_in(ta)), set(companies_in(tb))
    xa, xb = set(extract_dates(ta)), set(extract_dates(tb))
    sa, sb = statement_date(ta, a.get("date")), statement_date(tb, b.get("date"))
    p_contra = symmetric_contradiction(ta, tb)[0] if use_nli else 0.0

    value_conflict = bool(ma and mb and ma != mb)
    currencies = {c for c, _ in ma} | {c for c, _ in mb}
    company_conflict = bool(ca and cb and (ca - cb) and (cb - ca))
    la, lb = _LEADING_DATE.match(ta), _LEADING_DATE.match(tb)
    same_day = bool(la and lb and la.group(1) == lb.group(1))
    decision_conflict = decisions_conflict(da, db, not (ra and rb and ra != rb), same_day)
    same_event_two_dates = bool(da and db and same_decision(da, db) and xa and xb and not (xa & xb))
    names_a, names_b = first_surface_names(ta), first_surface_names(tb)
    alias_mismatch = [c for c in set(names_a) & set(names_b) if names_a[c] != names_b[c]]

    signals = {"decision": (da, db), "money": (sorted(ma), sorted(mb)), "companies": (sorted(ca), sorted(cb)),
               "statement_dates": (sa, sb), "regulators": (ra, rb), "alias_mismatch": alias_mismatch,
               "value_conflict": value_conflict, "decision_conflict": decision_conflict,
               "company_conflict": company_conflict, "same_event_two_dates": same_event_two_dates}

    def out(label, why):
        reasons.append(why)
        return {"label": label, "reasons": reasons, "nli_contradiction": round(p_contra, 3), "signals": signals}

    # 1. terminology: same amount in two currencies, or the same company under another name
    if value_conflict and len(currencies) > 1:
        va = max(v for _, v in ma); vb = max(v for _, v in mb)
        if 0.7 <= va / vb <= 1.45:
            return out("terminology", f"same amount in different currencies ({sorted(ma)} vs {sorted(mb)})")
    if alias_mismatch and not (value_conflict or decision_conflict or company_conflict or same_event_two_dates):
        return out("terminology", f"same company under different names: {[(names_a[c], names_b[c]) for c in alias_mismatch]}")

    conflict = value_conflict or decision_conflict or company_conflict or same_event_two_dates or p_contra >= thr
    if not conflict:
        return out("consistent", f"no conflicting facts (NLI contradiction {p_contra:.2f} < {thr})")
    if decision_conflict:
        reasons.append(f"decision differs: {da} vs {db}")
    if value_conflict:
        reasons.append(f"value differs: {sorted(ma)} vs {sorted(mb)}")
    if company_conflict:
        reasons.append(f"companies differ: {sorted(ca - cb)} vs {sorted(cb - ca)}")
    if p_contra >= thr:
        reasons.append(f"NLI contradiction {p_contra:.2f}")

    # 2. different regulators can legitimately decide differently
    if ra and rb and ra != rb:
        return out("entity", f"different regulators ({ra} vs {rb}): both statements can be true")
    # 3. different measures (total vs equity, two different penalties)
    if value_conflict and (SCOPE_CUES.search(ta) or SCOPE_CUES.search(tb)):
        return out("scope", "the figures measure different things (scope words such as equity/debt/for breaching)")
    # 4. the same event stated with two different dates cannot both be true
    if same_event_two_dates:
        return out("genuine", f"same event ({da}) with different dates {sorted(xa)} vs {sorted(xb)}")
    # 5. different time: progression of the procedure, or a changed position
    d1, d2 = _to_date(sa) if sa else None, _to_date(sb) if sb else None
    if d1 and d2 and abs((d1 - d2).days) > 7:
        if da and db and DECISION_ORDER[da] != DECISION_ORDER[db]:
            early, late = (da, db) if d1 < d2 else (db, da)
            if DECISION_ORDER[early] < DECISION_ORDER[late]:
                return out("consistent", f"normal procedural progression {early} ({min(d1, d2)}) -> {late} ({max(d1, d2)})")
        return out("period", f"different time ({sa} vs {sb}): the position changed over time")
    return out("genuine", "same regulator, same time, conflicting facts: both cannot be true")


def nli_only(a, b, threshold=None):
    """Baseline: genuine contradiction iff P(contradiction) >= threshold, nothing else."""
    thr = config.CONTRADICTION_THRESHOLD if threshold is None else threshold
    p = symmetric_contradiction(a["text"], b["text"])[0]
    return "genuine" if p >= thr else "consistent", p


# ---------------------------------------------------------------- inside an investigation
_SENT = re.compile(r"(?<=[.!?])\s+")


def claim_sentences(hits, max_sentences=14):
    """Sentences from retrieved chunks that state a decision or an amount (the facts that can conflict)."""
    out, seen = [], set()
    for h in hits:
        for s in _SENT.split(h["text"]):
            s = s.strip()
            if len(s.split()) < 5 or s.lower() in seen:
                continue
            if decision_of(s) or money_in(s):
                seen.add(s.lower())
                out.append({"text": s, "doc_id": h["doc_id"], "source": h["source"], "date": h["date"],
                            "title": h["title"], "synthetic": h.get("synthetic", False)})
    return out[:max_sentences]


def find_conflicts(hits, max_sentences=14, duplicate_of=None):
    """Compare factual sentences from different documents about the same company (near-duplicates skipped)."""
    duplicate_of = duplicate_of or {}
    sents = claim_sentences(hits, max_sentences)
    results = []
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            a, b = sents[i], sents[j]
            if a["doc_id"] == b["doc_id"] and not (a.get("synthetic") or b.get("synthetic")):
                continue
            if duplicate_of.get(a["doc_id"]) == b["doc_id"] or duplicate_of.get(b["doc_id"]) == a["doc_id"]:
                continue
            if not (set(map(canonical, companies_in(a["text"]))) & set(map(canonical, companies_in(b["text"])))):
                continue
            r = compare(a, b)
            if r["label"] != "consistent":
                results.append({"a": a, "b": b, **r})
    order = {"genuine": 0, "period": 1, "entity": 2, "scope": 3, "terminology": 4}
    return sorted(results, key=lambda r: (order[r["label"]], -r["nli_contradiction"]))
