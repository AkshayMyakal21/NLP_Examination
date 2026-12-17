"""Exact (SHA-256) and near-duplicate (MinHash) detection."""
import hashlib
import re

import numpy as np

import config

_P = (1 << 61) - 1                       # a large Mersenne prime for universal hashing


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def shingles(text: str, k=None):
    k = k or config.SHINGLE_SIZE
    words = normalise(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


class MinHasher:
    def __init__(self, num_perm=None, seed=config.SEED):
        self.num_perm = num_perm or config.MINHASH_PERMUTATIONS
        rng = np.random.default_rng(seed)
        # random universal hash functions h(x) = (a*x + b) mod p
        self.a = rng.integers(1, _P, self.num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, self.num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        sh = shingles(text)
        if not sh:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        # base hash of each shingle (stable across runs, unlike Python's hash())
        x = np.array([int.from_bytes(hashlib.md5(s.encode()).digest()[:7], "big") for s in sh], dtype=np.uint64)
        # (a*x + b) mod p for all permutations at once; Python ints avoid uint64 overflow
        sig = np.empty(self.num_perm, dtype=np.uint64)
        xs = [int(v) for v in x]
        for i, (a, b) in enumerate(zip(self.a.tolist(), self.b.tolist())):
            sig[i] = min((a * v + b) % _P for v in xs)
        return sig

    @staticmethod
    def jaccard(sig1, sig2) -> float:
        return float(np.mean(sig1 == sig2))


def exact_jaccard(t1: str, t2: str) -> float:
    a, b = shingles(t1), shingles(t2)
    return len(a & b) / len(a | b) if a | b else 0.0


class DuplicateDetector:
    """Stores the signatures of ingested documents and checks new ones incrementally."""

    def __init__(self, entity_guard=None):
        self.mh = MinHasher()
        self.hashes = {}        # sha -> doc_id
        self.sigs = {}          # doc_id -> signature
        self.sizes = {}         # doc_id -> number of shingles
        self.ents = {}          # doc_id -> set of companies
        self.entity_guard = config.DUP_ENTITY_GUARD if entity_guard is None else entity_guard

    def check(self, doc_id: str, text: str, threshold=None, companies=None):
        """Near-duplicate check with containment |A∩B| / min(|A|,|B|) and the company guard."""
        threshold = config.NEAR_DUP_CONTAINMENT if threshold is None else threshold
        h = sha256_text(text)
        if h in self.hashes:
            return {"status": "exact_duplicate", "of": self.hashes[h], "similarity": 1.0}
        sig = self.mh.signature(text)
        n = max(1, len(shingles(text)))
        comps = set(companies or [])
        best, best_id = 0.0, None
        for other, s in self.sigs.items():
            oc = self.ents.get(other, set())
            ent_j = len(comps & oc) / len(comps | oc) if comps | oc else 1.0
            if ent_j < self.entity_guard:
                continue                    # different companies -> boilerplate, not a duplicate
            j = self.mh.jaccard(sig, s)
            c = min(1.0, j / (1 + j) * (n + self.sizes[other]) / min(n, self.sizes[other]))
            if c > best:
                best, best_id = c, other
        status = "near_duplicate" if best >= threshold else "new"
        return {"status": status, "of": best_id if status != "new" else None, "similarity": round(best, 3),
                "_sha": h, "_sig": sig, "_size": n}

    def add(self, doc_id: str, text: str, check_result=None, companies=None):
        r = check_result or self.check(doc_id, text, companies=companies)
        self.hashes.setdefault(r.get("_sha") or sha256_text(text), doc_id)
        self.sigs[doc_id] = r["_sig"] if "_sig" in r else self.mh.signature(text)
        self.sizes[doc_id] = r.get("_size") or max(1, len(shingles(text)))
        self.ents[doc_id] = set(companies or [])
        return r
