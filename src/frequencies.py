"""Letter / bigram / trigram frequency analysis.

NORMALIZATION POLICY (identical for corpus, training and scoring):
    1. 'oe'/'ae' ligatures are expanded (OE -> OE, AE -> AE).
    2. Accents are removed (é, è, ê -> E; ç -> C; ...).
    3. Everything is upper-cased and only A-Z is kept: spaces, apostrophes,
       punctuation and digits are dropped.
N-grams are therefore computed over the continuous letter stream, ignoring
word boundaries.
"""
import unicodedata
from collections import Counter

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Approximate letter frequencies of written French (% of letters).
FRENCH_LETTER_FREQ = {
    "E": 14.7, "S": 7.9, "A": 7.6, "I": 7.5, "T": 7.2, "N": 7.1, "R": 6.6,
    "U": 6.3, "L": 5.5, "O": 5.4, "D": 3.7, "C": 3.3, "M": 3.0, "P": 3.0,
    "V": 1.6, "Q": 1.4, "G": 1.1, "F": 1.1, "B": 0.9, "H": 0.7, "J": 0.5,
    "X": 0.4, "Y": 0.3, "Z": 0.1, "K": 0.05, "W": 0.04,
}

_LIGATURES = {"œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE", "ß": "ss"}


def strip_accents(text):
    """Remove accents but keep case, spaces and punctuation (for display / encryption)."""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text):
    """Return only the letters A-Z (uppercase, accents removed)."""
    return "".join(ch for ch in strip_accents(text).upper() if "A" <= ch <= "Z")


def letter_counts(text):
    """Counter over A-Z (all 26 letters present, possibly with 0)."""
    c = Counter(normalize_text(text))
    return Counter({l: c.get(l, 0) for l in ALPHABET})


def to_percentages(counter):
    total = sum(counter.values())
    if total == 0:
        return {k: 0.0 for k in counter}
    return {k: 100.0 * v / total for k, v in counter.items()}


def letter_percentages(text):
    return to_percentages(letter_counts(text))


def ngram_counts(text, n):
    s = normalize_text(text)
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def bigram_counts(text):
    return ngram_counts(text, 2)


def trigram_counts(text):
    return ngram_counts(text, 3)


def ngram_percentages(text, n):
    return to_percentages(ngram_counts(text, n))


def top_ngrams(text, n, k=10):
    """List of (ngram, count, percentage) for the k most common n-grams."""
    counts = ngram_counts(text, n)
    total = sum(counts.values())
    return [(g, c, 100.0 * c / total) for g, c in counts.most_common(k)]
