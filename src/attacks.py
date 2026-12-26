"""Attacks on a monoalphabetic substitution cipher.

Internal representation inside the attacks: `dec` is a numpy array of 26 ints,
dec[c] = plaintext letter index assigned to ciphertext letter index c
(i.e. the DECRYPTION map). Results are converted back to the project-wide key
format {plain: cipher} (see cipher.py) so that decrypt(ciphertext, key) works.
"""
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .cipher import ALPHABET, decrypt, validate_key
from .frequencies import FRENCH_LETTER_FREQ, normalize_text, letter_counts


@dataclass
class AttackResult:
    algorithm: str
    plaintext: str
    key: dict                      # {plain: cipher}
    score: float
    iterations: int = 0
    restarts: int = 0
    seconds: float = 0.0
    top_candidates: list = field(default_factory=list)   # [(score, plaintext, key)]
    restart_scores: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _cipher_indices(ciphertext):
    s = normalize_text(ciphertext)
    if not s:
        raise ValueError("The ciphertext contains no alphabetic characters (A-Z).")
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64) - 65


def _dec_to_key(dec):
    """decryption map array (cipher idx -> plain idx)  ->  key {plain: cipher}."""
    key = {ALPHABET[int(p)]: ALPHABET[c] for c, p in enumerate(dec)}
    validate_key(key)
    return key


def _short_warning(n_letters):
    if n_letters < 100:
        return [f"Only {n_letters} letters: too short for reliable statistics, "
                "the result is likely to be wrong."]
    if n_letters < 250:
        return [f"Only {n_letters} letters: results may be partly wrong."]
    return []


def frequency_dec_map(ciphertext):
    """Rank cipher letters by frequency and map them onto French letters by rank.

    Ties (e.g. letters absent from the ciphertext) are broken alphabetically,
    so the result is always a complete permutation."""
    counts = letter_counts(ciphertext)
    cipher_rank = sorted(ALPHABET, key=lambda l: (-counts[l], l))
    french_rank = sorted(ALPHABET, key=lambda l: (-FRENCH_LETTER_FREQ[l], l))
    dec = np.zeros(26, dtype=np.int64)
    for c, p in zip(cipher_rank, french_rank):
        dec[ord(c) - 65] = ord(p) - 65
    return dec


def frequency_attack(ciphertext, model=None):
    """Baseline: most frequent cipher letter -> E, next -> S, ... (rough hypothesis)."""
    t0 = time.perf_counter()
    c = _cipher_indices(ciphertext)
    dec = frequency_dec_map(ciphertext)
    key = _dec_to_key(dec)
    score = model.score_indices(dec[c]) if model is not None else float("nan")
    return AttackResult("Frequency Analysis", decrypt(ciphertext, key), key, score,
                        iterations=0, restarts=0, seconds=time.perf_counter() - t0,
                        warnings=_short_warning(len(c)))


def hill_climbing(ciphertext, model, iterations=4000, restarts=10, seed=None,
                  patience=1500, top_k=3, progress=None):
    """Hill Climbing with random restarts.

    Neighbour = swap the plaintext letters assigned to two cipher letters.
    A neighbour is kept only if its language-model score is strictly higher.
    A restart stops after `iterations` swaps or `patience` swaps without improvement.
    Restart 0 starts from the frequency-analysis guess; later restarts start from a
    perturbed guess (odd) or a fully random key (even)."""
    if iterations < 1 or restarts < 1:
        raise ValueError("iterations and restarts must be >= 1.")
    t0 = time.perf_counter()
    c = _cipher_indices(ciphertext)
    rng = random.Random(seed)
    present = sorted(set(c.tolist()))
    base = frequency_dec_map(ciphertext)

    best = (-float("inf"), None)
    found = {}                       # plaintext key tuple -> score (dedupe)
    restart_scores, total_iter = [], 0

    for r in range(restarts):
        dec = base.copy()
        if r > 0:
            if r % 2 == 1:           # perturb the frequency guess
                for _ in range(2 + 2 * r):
                    i, j = rng.sample(range(26), 2)
                    dec[i], dec[j] = dec[j], dec[i]
            else:                    # fully random permutation
                perm = list(range(26)); rng.shuffle(perm)
                dec = np.array(perm, dtype=np.int64)
        cur = model.score_indices(dec[c])
        stale = 0
        for _ in range(iterations):
            total_iter += 1
            i = rng.choice(present)
            j = rng.randrange(26)
            if i == j:
                continue
            dec[i], dec[j] = dec[j], dec[i]
            new = model.score_indices(dec[c])
            if new > cur + 1e-12:
                cur, stale = new, 0
            else:
                dec[i], dec[j] = dec[j], dec[i]       # undo
                stale += 1
                if stale >= patience:
                    break
        restart_scores.append(cur)
        found[tuple(dec.tolist())] = cur
        if cur > best[0]:
            best = (cur, dec.copy())
        if progress:
            progress((r + 1) / restarts)

    top = []
    for dec_t, sc in sorted(found.items(), key=lambda kv: -kv[1])[:top_k]:
        key = _dec_to_key(np.array(dec_t))
        top.append((sc, decrypt(ciphertext, key), key))
    best_key = _dec_to_key(best[1])
    return AttackResult("Hill Climbing", decrypt(ciphertext, best_key), best_key, best[0],
                        iterations=total_iter, restarts=restarts,
                        seconds=time.perf_counter() - t0, top_candidates=top,
                        restart_scores=restart_scores, warnings=_short_warning(len(c)))
