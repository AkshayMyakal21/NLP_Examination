"""Relationship retrieval over the entity graph built from extracted relations."""
from collections import defaultdict

from src.extract import companies_in


class RelationGraph:
    def __init__(self):
        self.edges = []                                  # dicts: head, relation, tail, chunk_id, sentence
        self.adj = defaultdict(set)                      # entity -> set(edge index)
        self.chunk_entities = {}                         # chunk_id -> list of companies mentioned

    def add(self, chunk_id, text, relations):
        self.chunk_entities[chunk_id] = companies_in(text)
        for r in relations:
            e = dict(r, chunk_id=chunk_id)
            idx = len(self.edges)
            self.edges.append(e)
            for node in [r["head"]] + [t.strip() for t in r["tail"].split("/")]:
                self.adj[node].add(idx)

    def neighbours(self, entity, relation_prefix=None):
        out = []
        for i in self.adj.get(entity, ()):
            e = self.edges[i]
            if relation_prefix and not e["relation"].startswith(relation_prefix):
                continue
            out.append(e)
        return out

    def triples(self, entities, relation_prefix=None):
        seen, out = set(), []
        for ent in entities:
            for e in self.neighbours(ent, relation_prefix):
                key = (e["head"], e["relation"], e["tail"])
                if key not in seen:
                    seen.add(key); out.append(e)
        return out

    def search(self, query, k=10, allowed=None, hops=1):
        q_ents = companies_in(query)
        if not q_ents:
            return []
        frontier = set(q_ents)
        for _ in range(hops):
            nxt = set()
            for ent in frontier:
                for e in self.neighbours(ent, "ACQUIRES") + self.neighbours(ent, "PARTNERS_WITH") + \
                         self.neighbours(ent, "SOLD_TO"):
                    nxt.add(e["head"]); nxt |= {t.strip() for t in e["tail"].split("/")}
            frontier |= nxt
        scores = defaultdict(float)
        for i, e in enumerate(self.edges):
            ents = {e["head"]} | {t.strip() for t in e["tail"].split("/")}
            overlap = len(ents & set(q_ents)) * 2 + len(ents & frontier)
            if overlap and (allowed is None or e["chunk_id"] in allowed):
                bonus = 1.0 if e["relation"] in ("ACQUIRES", "PARTNERS_WITH", "SOLD_TO") else 0.5
                scores[e["chunk_id"]] = max(scores[e["chunk_id"]], overlap + bonus)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
