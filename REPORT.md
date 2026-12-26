# Project Report — Cryptanalysis of Monoalphabetic Substitution (French)

## 1. Problem
A substitution cipher replaces each letter by another according to a secret permutation (26! keys), so
exhaustive search is impossible. But the cipher does not hide language statistics: letter, bigram and
trigram frequencies are *permuted*, not destroyed. We exploit this to recover French plaintext automatically.

## 2. Method
1. **Cipher** (`cipher.py`): random permutation keys, encrypt/decrypt preserving case and punctuation.
2. **Statistics** (`frequencies.py`): counts and percentages of letters, bigrams, trigrams over the
   normalized A–Z stream (accents removed, spaces/punctuation ignored).
3. **Frequency baseline**: sort cipher letters by frequency and map them, by rank, to French letters
   (E, S, A, I, T, N, R, U, L, O...). Quick but crude.
4. **Language model** (`language_model.py`): character trigram model with bigram/unigram back-off and
   smoothing, trained on `data/french_corpus.txt` (~13k letters). Score = total log-probability.
5. **Hill Climbing** (`attacks.py`): start from the frequency guess; repeatedly swap two plaintext
   assignments; keep the swap if the score rises; stop a restart after the iteration limit or 1,500
   swaps without improvement; repeat from perturbed/random starts and keep the best key.

## 3. Evaluation protocol
Held-out French text (not in the training corpus) is cut into samples of 50, 100, 200, 400, 800 letters,
encrypted with random keys (10 trials per length, seed 0), and attacked with each method
(Hill Climbing: 3,000 iterations × 5 restarts). Command: `python -m src.evaluation`.
*Plaintext recovery* = matching letters at the same positions / original letters (position-based; not
a semantic measure). *Exact key recovery* = all 26 mappings correct. *Key recovery (present)* = share of
letters appearing in the ciphertext whose mapping is correct.

## 4. Results (measured on the machine used for development)

| Attack | Letters | Plaintext recovery | Exact key | Key correct (letters present) | Avg time |
|---|---|---|---|---|---|
| Frequency Analysis | 50 | 26.5% | 0% | 14.5% | <1 ms |
| Frequency Analysis | 100 | 32.7% | 0% | 18.7% | <1 ms |
| Frequency Analysis | 200 | 32.4% | 0% | 21.8% | <1 ms |
| Frequency Analysis | 400 | 37.0% | 0% | 23.3% | <1 ms |
| Frequency Analysis | 800 | 47.3% | 0% | 37.6% | <1 ms |
| Hill Climbing | 50 | 49.4% | 0% | 35.0% | 0.05 s |
| Hill Climbing | 100 | 65.1% | 0% | 53.5% | 0.05 s |
| Hill Climbing | 200 | 98.9% | 0% | 95.6% | 0.06 s |
| Hill Climbing | 400 | 99.8% | 0% | 97.4% | 0.07 s |
| Hill Climbing | 800 | 99.9% | 10% | 97.5% | 0.09 s |

Observations:
- The frequency baseline never exceeds ~47% even on 800 letters: rank matching is only a starting point.
- Hill Climbing jumps to ~99% plaintext recovery from about 200 letters; below ~100 letters results
  are unreliable (large variance across trials).
- Exact key recovery stays near 0% although the plaintext is almost perfect: rare letters (K, W, X, Z,
  J, Q...) often do not appear in the ciphertext, so their mapping cannot be inferred. This is why plaintext
  and key recovery are reported separately.
- Residual errors at 400–800 letters involve rare letters/near-equivalent choices under a small corpus.
  A larger corpus would likely reduce them (not measured here).

## 5. Limitations
Letter frequencies depend on topic, style and length; short cryptograms lack statistical evidence;
Hill Climbing can reach a local optimum (restarts mitigate, not eliminate); a high language-model score
is an estimate of "French-likeness", not proof of correctness; the corpus is small and written for this
project; the benchmark has only 10 trials per length, so figures carry sampling noise.
