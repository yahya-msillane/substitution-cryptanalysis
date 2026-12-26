import pytest
from src.cipher import ALPHABET, generate_key, validate_key, encrypt, decrypt, invert_key


def test_generated_key_is_permutation():
    key = generate_key(seed=1)
    assert validate_key(key)
    assert sorted(key.values()) == list(ALPHABET)


def test_seed_reproducible():
    assert generate_key(5) == generate_key(5)
    assert generate_key(5) != generate_key(6)


@pytest.mark.parametrize("bad", [
    {}, "abc", {c: "A" for c in ALPHABET},
    {**generate_key(1), "A": "a"},
    {k: v for k, v in list(generate_key(1).items())[:25]},
])
def test_invalid_keys_rejected(bad):
    with pytest.raises(ValueError):
        validate_key(bad)


def test_round_trip_preserves_everything():
    key = generate_key(42)
    msg = "Bonjour, Monde ! Il y a 3 chats & 12 chiens... (Été à Paris)"
    enc = encrypt(msg, key)
    assert enc != msg
    assert decrypt(enc, key) == msg
    # digits / punctuation / spaces untouched, case pattern preserved
    assert enc[7] == "," and enc.count(" ") == msg.count(" ")
    assert [c.isupper() for c in enc if c.isalpha() and c.isascii()] == \
           [c.isupper() for c in msg if c.isalpha() and c.isascii()]


def test_direction_explicit():
    key = generate_key(3)
    inv = invert_key(key)
    assert encrypt("A", key) == key["A"]
    assert decrypt(key["A"], key) == "A"
    assert inv[key["Z"]] == "Z"
