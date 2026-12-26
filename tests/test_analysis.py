import math
import pytest
from src.cipher import generate_key, encrypt, ALPHABET
from src.frequencies import (normalize_text, letter_counts, letter_percentages,
                             bigram_counts, trigram_counts, top_ngrams, strip_accents)
from src.language_model import FrenchLanguageModel
from src.attacks import frequency_attack, hill_climbing
from src.evaluation import (load_eval_text, make_sample, char_recovery_rate,
                            key_scores, run_benchmark, summarize)
from src.cipher import validate_key


@pytest.fixture(scope="module")
def model():
    return FrenchLanguageModel()


# ---- frequencies ----
def test_normalization_policy():
    assert normalize_text("Été, à l'œuf ! 42 Ça") == "ETEALOEUFCA"
    assert strip_accents("Été à Paris") == "Ete a Paris"


def test_letter_counts_and_percentages():
    c = letter_counts("Aab, B!")
    assert c["A"] == 2 and c["B"] == 2 and sum(c.values()) == 4
    assert math.isclose(sum(letter_percentages("hello world").values()), 100.0)
    assert len(c) == 26


def test_ngrams():
    assert bigram_counts("abca b")["AB"] == 2          # spaces ignored: ABCAB
    assert trigram_counts("abcab")["ABC"] == 1
    assert top_ngrams("ababab", 2, 1)[0][0] == "AB"
    assert trigram_counts("ab") == {}


# ---- language model ----
def test_model_scores_finite_and_ordered(model):
    french = "Le chat dort tranquillement sur le canapé du salon"
    junk = "Qzxj kvwp fqzt xxqj wkzv bqjx zzkq"
    s1, s2 = model.score_text(french), model.score_text(junk)
    assert math.isfinite(s1) and math.isfinite(s2)
    assert model.score_per_char(french) > model.score_per_char(junk)
    assert model.score_text("") == 0.0 and model.score_text("12 !!") == 0.0
    assert math.isfinite(model.score_text("A")) and math.isfinite(model.score_text("ab"))


def test_missing_corpus_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrenchLanguageModel(str(tmp_path / "nope.txt"))
    small = tmp_path / "s.txt"; small.write_text("trop court")
    with pytest.raises(ValueError):
        FrenchLanguageModel(str(small))


# ---- attacks ----
def _sample(n=500):
    plain = make_sample(load_eval_text(), n)
    key = generate_key(11)
    return plain, key, encrypt(plain, key)


def test_frequency_attack_valid_key(model):
    plain, key, cipher = _sample()
    res = frequency_attack(cipher, model)
    assert validate_key(res.key) and len(normalize_text(res.plaintext)) == len(normalize_text(plain))


def test_hill_climbing_recovers_text(model):
    plain, key, cipher = _sample(500)
    freq = frequency_attack(cipher, model)
    res = hill_climbing(cipher, model, iterations=3000, restarts=5, seed=1)
    assert validate_key(res.key)
    assert res.score >= freq.score
    assert res.iterations > 0 and res.restarts == 5 and res.seconds > 0
    assert char_recovery_rate(plain, res.plaintext) > 0.9
    # same seed -> same result
    assert hill_climbing(cipher, model, 3000, 5, seed=1).key == res.key


def test_attack_input_errors(model):
    with pytest.raises(ValueError):
        frequency_attack("1234 !!!", model)
    with pytest.raises(ValueError):
        hill_climbing("", model)
    with pytest.raises(ValueError):
        hill_climbing("abc", model, iterations=0)
    res = hill_climbing("Xyz abc", model, iterations=50, restarts=1, seed=0)  # very short
    assert res.warnings


# ---- evaluation ----
def test_metrics():
    assert char_recovery_rate("Abc d", "ABCD") == 1.0
    assert char_recovery_rate("abcd", "abce") == 0.75
    key = generate_key(2)
    exact, present = key_scores(key, key, "abc")
    assert exact and present == 1.0


def test_benchmark_runs(model):
    rows = run_benchmark(model, lengths=(150,), trials=1, iterations=500, restarts=2)
    summ = summarize(rows)
    assert {r["attack"] for r in summ} == {"Frequency Analysis", "Hill Climbing"}
    assert all(0 <= r["char_recovery"] <= 1 for r in summ)
