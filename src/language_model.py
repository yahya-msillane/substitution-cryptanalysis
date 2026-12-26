"""Lightweight French character n-gram language model (n = 2 and 3).

Training text goes through frequencies.normalize_text (A-Z only, no accents).

Model (a standard interpolated / backed-off character model):
    P1(c)       = (count(c) + 1) / (N + 26)                        add-one smoothing
    P2(c | b)   = (count(bc) + 0.1) / (count(b as context) + 2.6)  add-k smoothing
    P3(c | ab)  = 0.6 * count(abc)/count(ab) + 0.3 * P2(c|b) + 0.1 * P1(c)   if 'ab' was seen
                = 0.75 * P2(c|b) + 0.25 * P1(c)                              otherwise
Every probability is > 0, so log-probabilities are always finite.

Score of a text x1..xn (higher = more French-like):
    log P1(x1) + log P2(x2|x1) + sum_{i>=3} log P3(xi | x(i-2) x(i-1))
"""
import os
import numpy as np

from .frequencies import normalize_text, ALPHABET

DEFAULT_CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "data", "french_corpus.txt")
MIN_CORPUS_LETTERS = 500


class FrenchLanguageModel:
    def __init__(self, corpus_path=DEFAULT_CORPUS):
        if not os.path.isfile(corpus_path):
            raise FileNotFoundError(
                f"French corpus not found: {corpus_path}. "
                "Place a UTF-8 French text file there (see README).")
        with open(corpus_path, encoding="utf-8") as f:
            raw = f.read()
        self.corpus_path = corpus_path
        self.train(raw)

    def train(self, raw_text):
        s = normalize_text(raw_text)
        if len(s) < MIN_CORPUS_LETTERS:
            raise ValueError(f"Corpus too small ({len(s)} letters); need at least {MIN_CORPUS_LETTERS}.")
        idx = np.array([ord(c) - 65 for c in s], dtype=np.int64)
        self.corpus_letters = len(idx)

        uni = np.bincount(idx, minlength=26).astype(float)
        bi = np.zeros((26, 26))
        np.add.at(bi, (idx[:-1], idx[1:]), 1)
        tri = np.zeros((26, 26, 26))
        np.add.at(tri, (idx[:-2], idx[1:-1], idx[2:]), 1)

        p1 = (uni + 1) / (uni.sum() + 26)
        ctx1 = bi.sum(axis=1, keepdims=True)                 # count(b as context)
        p2 = (bi + 0.1) / (ctx1 + 2.6)                       # P2[b, c]
        ctx2 = tri.sum(axis=2, keepdims=True)                # count(ab)
        seen = ctx2 > 0
        ratio = np.divide(tri, ctx2, out=np.zeros_like(tri), where=seen)
        p2_b = p2[None, :, :]                                # broadcast over a
        p3 = np.where(seen,
                      0.6 * ratio + 0.3 * p2_b + 0.1 * p1[None, None, :],
                      0.75 * p2_b + 0.25 * p1[None, None, :])

        self.uni_log = np.log(p1)
        self.bi_log = np.log(p2)
        self.tri_log = np.log(p3)
        self.tri_flat = self.tri_log.reshape(-1)

    # -- scoring ---------------------------------------------------------
    def score_indices(self, p):
        """Score a numpy int array of letter indices 0..25 (fast path used by attacks)."""
        n = len(p)
        if n == 0:
            return 0.0
        s = self.uni_log[p[0]]
        if n >= 2:
            s += self.bi_log[p[0], p[1]]
        if n >= 3:
            s += self.tri_flat.take(p[:-2] * 676 + p[1:-1] * 26 + p[2:]).sum()
        return float(s)

    def score_text(self, text):
        """Log-probability of the normalized text; higher = more French-like."""
        s = normalize_text(text)
        if not s:
            return 0.0
        return self.score_indices(np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64) - 65)

    def score_per_char(self, text):
        n = len(normalize_text(text))
        return self.score_text(text) / n if n else 0.0
