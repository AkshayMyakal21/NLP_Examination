"""Information extraction: dates, spaCy entities, entity normalisation and relations."""
import re
from datetime import date
from functools import lru_cache

import config

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
_DATE_FULL = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)? (January|February|March|April|May|June|July|August|September|"
                        r"October|November|December),? (\d{4})\b", re.I)
_DATE_MONTH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
                         r" (\d{4})\b", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b")


def extract_dates(text: str):
    """Return ISO dates found in text (full dates first)."""
    out = []
    for d, m, y in _DATE_FULL.findall(text):
        try:
            out.append(date(int(y), MONTHS[m.lower()], int(d)).isoformat())
        except ValueError:
            pass
    for m, y in _DATE_MONTH.findall(text):
        iso = f"{int(y):04d}-{MONTHS[m.lower()]:02d}"
        if not any(o.startswith(iso) for o in out):
            out.append(iso)
    return out


def years_in(text: str):
    return sorted({int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", text)})


# ---------------------------------------------------------------- entity normalisation
ALIASES = {
    "facebook": "Meta", "facebook, inc": "Meta", "meta platforms": "Meta", "meta": "Meta",
    "activision": "Activision Blizzard", "activision blizzard": "Activision Blizzard", "abk": "Activision Blizzard",
    "microsoft": "Microsoft", "microsoft corporation": "Microsoft", "microsoft corporate": "Microsoft",
    "broadcom": "Broadcom", "vmware": "VMware", "nvidia": "NVIDIA", "nvidia corporation": "NVIDIA",
    "arm": "Arm", "arm limited": "Arm", "adobe": "Adobe", "figma": "Figma", "amazon": "Amazon",
    "amazon.com": "Amazon", "irobot": "iRobot", "irobot corporation": "iRobot", "nuance": "Nuance",
    "nuance communications": "Nuance", "google": "Google", "alphabet": "Google", "fitbit": "Fitbit",
    "kustomer": "Kustomer", "giphy": "Giphy", "shutterstock": "Shutterstock", "amd": "AMD",
    "advanced micro devices": "AMD", "xilinx": "Xilinx", "hpe": "HPE", "hewlett packard enterprise": "HPE",
    "hewlett packard enterprise company": "HPE", "juniper": "Juniper Networks", "juniper networks": "Juniper Networks",
    "mellanox": "Mellanox", "mellanox technologies": "Mellanox", "inflection": "Inflection AI",
    "inflection ai": "Inflection AI", "anthropic": "Anthropic", "openai": "OpenAI", "synopsys": "Synopsys",
    "ansys": "Ansys", "vivendi": "Vivendi", "ubisoft": "Ubisoft", "sony": "Sony",
    "the commission": "European Commission", "european commission": "European Commission", "ec": "European Commission",
    "cma": "UK CMA", "competition and markets authority": "UK CMA",
    "the competition and markets authority": "UK CMA", "competition appeal tribunal": "CAT", "cat": "CAT",
}
_SUFFIX = re.compile(r"[,.]?\s+(inc|ltd|limited|llc|plc|corp|corporation|s\.a|pbc|company|group)\.?$", re.I)


def canonical(name: str):
    n = re.sub(r"[\"'()]", "", name).strip()
    n = re.sub(r"^the\s+", "the ", n, flags=re.I)
    key = n.lower().strip(" .,")
    if key in ALIASES:
        return ALIASES[key]
    key2 = _SUFFIX.sub("", key).strip(" .,")
    key2 = _SUFFIX.sub("", key2).strip(" .,")
    return ALIASES.get(key2, ALIASES.get(key2.replace("the ", ""), n.strip(" .,")))


KNOWN_COMPANIES = sorted({v for v in ALIASES.values() if v not in ("European Commission", "UK CMA", "CAT")})


def companies_in(text: str):
    """Fast dictionary lookup of known companies (used for routing and graph search)."""
    found = []
    low = text.lower()
    for alias, canon in ALIASES.items():
        if canon in ("European Commission", "UK CMA", "CAT") or len(alias) < 3:
            continue
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", low) and canon not in found:
            found.append(canon)
    return found


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load(config.SPACY_MODEL, disable=["lemmatizer"])


def named_entities(text: str):
    """spaCy NER -> list of (label, canonical text)."""
    doc = _nlp()(text[:100000])
    ents = []
    for e in doc.ents:
        if e.label_ in ("ORG", "PERSON", "GPE", "DATE", "MONEY"):
            val = canonical(e.text) if e.label_ == "ORG" else e.text.strip()
            if (e.label_, val) not in ents:
                ents.append((e.label_, val))
    return ents


# ---------------------------------------------------------------- relations
_NAME = r"([A-Z][\w.&'\-]*(?:[ ,]+(?:[A-Z][\w.&'\-]*|Inc\.?|Ltd|Limited|PBC|LLC|Corporation))*)"
ACQ_PATTERNS = [
    re.compile(rf"acquisition (?:of|by) {_NAME}(?: \([^)]*\))? by {_NAME}"),                 # acquisition of X by Y
    re.compile(rf"acquisition by {_NAME}(?: \([^)]*\))? of {_NAME}"),                       # acquisition by Y of X
    re.compile(rf"{_NAME}(?: \([^)]*\))? (?:has agreed to acquire|agreed to acquire|acquired|plans to purchase|"
               rf"intended to acquire(?: sole control over)?) {_NAME}"),                     # Y acquired X
    re.compile(rf"{_NAME}'s (?:proposed |anticipated |completed )?(?:acquisition|purchase|takeover) of {_NAME}"),  # Y's acquisition of X
    re.compile(rf"{_NAME}'s partnership with {_NAME}"),                                       # partnership
    re.compile(rf"sale to {_NAME}"),
]
DECISION_PATTERNS = [
    ("cleared_conditions", re.compile(r"\b(conditional on|subject to conditions|accepted undertakings|commitments offered)", re.I)),
    ("blocked", re.compile(r"\b(prohibit\w*|prevented|blocked|block the)\b", re.I)),
    ("abandoned", re.compile(r"\b(abandon\w*|terminate their agreement|cancelled its merger inquiry)\b", re.I)),
    ("divestment_ordered", re.compile(r"\b(to sell|directs .* to sell|orders? .* to sell|divest\w*)\b", re.I)),
    ("concerns", re.compile(r"\b(statement of objections|competition concerns|provisionally found|could harm|may reduce competition|substantial lessening)", re.I)),
    ("opened", re.compile(r"\b(opened an in-depth investigation|launch of its merger inquiry|inviting interested third parties|"
                          r"invitation to comment|referred .* for an in-depth|phase 2)", re.I)),
    ("not_qualifying", re.compile(r"does not qualify", re.I)),
    ("cleared", re.compile(r"\b(cleared|approved unconditionally|has approved|clears|approves|does not give rise)\b", re.I)),
]


def detect_decision(sentence: str):
    for label, pat in DECISION_PATTERNS:
        if pat.search(sentence):
            return label
    return None


def extract_relations(text: str, source_regulator: str = ""):
    """Return relation triples with the sentence they came from."""
    rels = []
    for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)):
        for i, pat in enumerate(ACQ_PATTERNS):
            for m in pat.finditer(sent):
                g = m.groups()
                if i == 0:
                    target, acquirer = g[0], g[1]
                elif i == 5:
                    rels.append({"head": "?", "relation": "SOLD_TO", "tail": canonical(g[0]), "sentence": sent})
                    continue
                elif i == 4:
                    acquirer, target = g[0], g[1]
                    rels.append({"head": canonical(acquirer), "relation": "PARTNERS_WITH", "tail": canonical(target),
                                 "sentence": sent})
                    continue
                elif i == 1:
                    acquirer, target = g[0], g[1]
                else:
                    acquirer, target = g[0], g[1]
                a, t = canonical(acquirer), canonical(target)
                if a != t and a in KNOWN_COMPANIES + ["Vivendi", "Shutterstock"] and t in KNOWN_COMPANIES:
                    rels.append({"head": a, "relation": "ACQUIRES", "tail": t, "sentence": sent})
        dec = detect_decision(sent)
        if dec and source_regulator:
            comps = companies_in(sent)
            if comps:
                rels.append({"head": source_regulator, "relation": "DECISION:" + dec, "tail": " / ".join(comps[:2]),
                             "sentence": sent, "dates": extract_dates(sent)})
    # de-duplicate
    seen, out = set(), []
    for r in rels:
        key = (r["head"], r["relation"], r["tail"])
        if key not in seen:
            seen.add(key); out.append(r)
    return out
