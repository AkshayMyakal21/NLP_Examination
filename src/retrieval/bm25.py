"""BM25 implemented from scratch.

    score(q, d) = sum_t IDF(t) * tf(t,d)*(k1 + 1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
    IDF(t) = ln((N - n_t + 0.5) / (n_t + 0.5) + 1)
"""
import math
from collections import Counter, defaultdict

import config
from src.preprocess import lexical_tokens


class BM25:
    def __init__(self, k1=None, b=None, tokenizer=lexical_tokens):
        self.k1 = config.BM25_K1 if k1 is None else k1
        self.b = config.BM25_B if b is None else b
        self.tokenizer = tokenizer
        self.postings = defaultdict(dict)     # term -> {doc_index: tf}
        self.df = Counter()                   # term -> number of docs containing it
        self.doc_len = []                     # length of each doc in tokens
        self.ids = []                         # external ids
        self.total_len = 0

    @property
    def N(self):
        return len(self.ids)

    @property
    def avgdl(self):
        return self.total_len / self.N if self.N else 0.0

    def add(self, ids, texts):
        for doc_id, text in zip(ids, texts):
            idx = len(self.ids)
            toks = self.tokenizer(text)
            tf = Counter(toks)
            for term, c in tf.items():
                self.postings[term][idx] = c
                self.df[term] += 1
            self.ids.append(doc_id)
            self.doc_len.append(len(toks))
            self.total_len += len(toks)

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def scores(self, query):
        """Score only documents that contain at least one query term (via postings)."""
        q_terms = self.tokenizer(query)
        scores = defaultdict(float)
        avgdl = self.avgdl or 1.0
        for term in q_terms:                    # repeated query terms count again
            if term not in self.postings:
                continue
            idf = self.idf(term)
            for idx, tf in self.postings[term].items():
                norm = 1 - self.b + self.b * self.doc_len[idx] / avgdl
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores

    def search(self, query, k=10, allowed=None):
        sc = self.scores(query)
        items = [(self.ids[i], s) for i, s in sc.items() if allowed is None or self.ids[i] in allowed]
        items.sort(key=lambda x: -x[1])
        return items[:k]

    def explain(self, query, doc_id):
        """Per-term contribution to the score."""
        idx = self.ids.index(doc_id)
        rows = []
        for term in self.tokenizer(query):
            tf = self.postings.get(term, {}).get(idx, 0)
            norm = 1 - self.b + self.b * self.doc_len[idx] / (self.avgdl or 1)
            contrib = self.idf(term) * tf * (self.k1 + 1) / (tf + self.k1 * norm) if tf else 0.0
            rows.append({"term": term, "tf": tf, "df": self.df.get(term, 0), "idf": round(self.idf(term), 3),
                         "doc_len": self.doc_len[idx], "avgdl": round(self.avgdl, 1), "contribution": round(contrib, 3)})
        return rows
