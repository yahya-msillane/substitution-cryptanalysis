"""Repeatable benchmark: random keys + held-out French text of several lengths.

Metrics
- char_recovery : fraction of alphabetic positions where the recovered plaintext
                  equals the original (position-based; says nothing about meaning).
- key_exact     : the recovered key equals the true key on ALL 26 letters.
- key_present   : fraction of letters that APPEAR in the ciphertext whose mapping is
                  correct (letters absent from the ciphertext cannot be inferred).
Plaintext recovery and key recovery are reported separately on purpose.
"""
import os
import time
from collections import defaultdict

from .cipher import generate_key, encrypt
from .frequencies import normalize_text, strip_accents
from .attacks import frequency_attack, hill_climbing

EVAL_TEXTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "french_eval_texts.txt")


def load_eval_text(path=EVAL_TEXTS):
    with open(path, encoding="utf-8") as f:
        return strip_accents(" ".join(f.read().split()))


def make_sample(text, n_letters, offset_words=0):
    """Take consecutive words from `text` (wrapping around) until >= n_letters letters."""
    words = text.split()
    out, count, i = [], 0, offset_words % len(words)
    while count < n_letters and len(out) < 10 * len(words):
        w = words[i % len(words)]
        out.append(w); count += len(normalize_text(w)); i += 1
    return " ".join(out)


def char_recovery_rate(original, recovered):
    a, b = normalize_text(original), normalize_text(recovered)
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def key_scores(true_key, found_key, ciphertext):
    exact = true_key == found_key
    present = {ch for ch in normalize_text(ciphertext)}   # cipher letters in the text
    inv_true = {c: p for p, c in true_key.items()}
    inv_found = {c: p for p, c in found_key.items()}
    ok = sum(inv_true[c] == inv_found[c] for c in present)
    return exact, ok / len(present) if present else 0.0


def run_benchmark(model, lengths=(100, 200, 400, 800), trials=5, seed=0,
                  iterations=3000, restarts=5, progress=None):
    """Returns a list of per-trial dict rows (one per attack per trial)."""
    text = load_eval_text()
    total = len(lengths) * trials
    done, rows = 0, []
    n_words = len(text.split())
    for L in lengths:
        for t in range(trials):
            key = generate_key(seed * 1000 + L * 10 + t)
            plain = make_sample(text, L, offset_words=(t * 37 + L // 10) % n_words)
            cipher = encrypt(plain, key)
            for name, fn in (("Frequency Analysis",
                              lambda: frequency_attack(cipher, model)),
                             ("Hill Climbing",
                              lambda: hill_climbing(cipher, model, iterations, restarts,
                                                    seed=seed + t))):
                t0 = time.perf_counter()
                res = fn()
                dt = time.perf_counter() - t0
                exact, kp = key_scores(key, res.key, cipher)
                rows.append(dict(attack=name, length=L, actual_letters=len(normalize_text(plain)), trial=t,
                                 char_recovery=char_recovery_rate(plain, res.plaintext),
                                 key_exact=exact, key_present=kp, seconds=dt))
            done += 1
            if progress:
                progress(done / total)
    return rows


def summarize(rows):
    """Group rows by (attack, length): averages of every metric."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["attack"], r["length"])].append(r)
    out = []
    for (attack, length), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n = len(rs)
        out.append(dict(attack=attack, length=length, trials=n,
                        char_recovery=sum(r["char_recovery"] for r in rs) / n,
                        key_exact=sum(r["key_exact"] for r in rs) / n,
                        key_present=sum(r["key_present"] for r in rs) / n,
                        avg_seconds=sum(r["seconds"] for r in rs) / n))
    return out


if __name__ == "__main__":      # python -m src.evaluation
    from .language_model import FrenchLanguageModel
    rows = run_benchmark(FrenchLanguageModel(), lengths=(50, 100, 200, 400, 800), trials=10, seed=0,
                         iterations=3000, restarts=5)
    print(f"{'attack':20} {'len':>5} {'n':>3} {'plain%':>7} {'key-exact':>9} {'key-present':>11} {'sec':>7}")
    for r in summarize(rows):
        print(f"{r['attack']:20} {r['length']:>5} {r['trials']:>3} {r['char_recovery']*100:>6.1f}% "
              f"{r['key_exact']*100:>8.0f}% {r['key_present']*100:>10.1f}% {r['avg_seconds']:>7.3f}")
