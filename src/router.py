"""Rule router and the intent -> retrieval plan mapping."""
import re

from src.extract import companies_in, years_in

PLANS = {
    "exact":         {"retrievers": ["bm25", "tfidf", "dense"], "weights": [2.0, 1.0, 0.5], "date_filter": False, "depth": 1.0},
    "semantic":      {"retrievers": ["dense", "bm25"],          "weights": [1.5, 1.0],      "date_filter": False, "depth": 1.0},
    "temporal":      {"retrievers": ["bm25", "dense"],          "weights": [1.0, 1.0],      "date_filter": True,  "depth": 1.5},
    "relationship":  {"retrievers": ["graph", "bm25", "dense"], "weights": [1.5, 1.0, 1.0], "date_filter": False, "depth": 1.5},
    "multi_hop":     {"retrievers": ["bm25", "dense", "graph"], "weights": [1.0, 1.0, 1.0], "date_filter": False, "depth": 1.0},
    "contradiction": {"retrievers": ["bm25", "dense"],          "weights": [1.0, 1.0],      "date_filter": False, "depth": 2.0},
    "unanswerable":  {"retrievers": ["bm25", "dense"],          "weights": [1.0, 1.0],      "date_filter": False, "depth": 1.0},
}


class RuleRouter:
    name = "rules"

    def predict(self, query: str):
        q = query.lower()
        ents = companies_in(query)
        if re.search(r"\b(ceo|chief executive|share price|salary|stock|email|phone|ftc|samr|china|japan|doj|"
                     r"department of justice|next year)\b", q):
            return "unanswerable"
        if re.search(r"\b(or|both|conflict\w*|contradict\w*|disagree|which is (right|correct)|different figures)\b", q) \
                and re.search(r"\b(\$|€|£|\d|approve|block|clear|conditional|fine|worth|facebook|meta)", q) \
                and re.search(r"\bor\b|conflict|contradict|disagree|different", q):
            return "contradiction"
        if re.search(r"\b(the company that|the buyer of|which .* also|and was (it|that)|and what happened|"
                     r"how much more|compare|treat\w* differently)\b", q):
            return "multi_hop"
        if re.search(r"\b(when|date|year|timeline|how long|before|after|first|between|changed|most recent|latest)\b", q) \
                or len(years_in(query)) >= 1:
            return "temporal"
        if re.search(r"\b(who (acquired|bought|tried|owns|sold)|which compan\w*|acquire[ds]?|partner\w*|"
                     r"relationship|targets?|buyer)\b", q) and ents:
            return "relationship"
        if re.search(r"(\bmention\w*\b|\bcontain\w*\b|\bphrase\b|\bquote\b|\bstand for\b|\babbreviation\b|"
                     r"\breference\b|me/\d|ip/\d|\$|£|€|\busd\b|\bexact\w*\b)", q):
            return "exact"
        return "semantic"


def plan_for(intent: str):
    return PLANS.get(intent, PLANS["semantic"])
