"""TF-IDF + cosine retrieval."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.preprocess import lexical_tokens


class TfidfIndex:
    def __init__(self):
        self.ids, self.texts = [], []
        self.vec, self.matrix = None, None

    def add(self, ids, texts):
        self.ids.extend(ids); self.texts.extend(texts)
        self.vec = TfidfVectorizer(tokenizer=lexical_tokens, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(self.texts)

    def search(self, query, k=10, allowed=None):
        if self.matrix is None:
            return []
        sims = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        order = sims.argsort()[::-1]
        out = []
        for i in order:
            if sims[i] <= 0:
                break
            if allowed is None or self.ids[i] in allowed:
                out.append((self.ids[i], float(sims[i])))
            if len(out) >= k:
                break
        return out
