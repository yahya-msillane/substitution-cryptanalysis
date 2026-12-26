"""Monoalphabetic substitution cipher.

KEY DIRECTION (used everywhere in the project):
    A key is a dict  {plaintext letter -> ciphertext letter}  over A-Z.
    - encrypt() uses the key as is.
    - decrypt() uses the inverted key (see invert_key()).

Formatting policy: only ASCII letters are substituted. Case is preserved;
spaces, punctuation, digits and any non-ASCII character are left untouched.
Use frequencies.strip_accents() first if the plaintext has French accents.
"""
import random
import string

ALPHABET = string.ascii_uppercase


def generate_key(seed=None):
    """Random permutation of A-Z as a {plain: cipher} dict (reproducible with seed)."""
    rng = random.Random(seed)
    letters = list(ALPHABET)
    rng.shuffle(letters)
    return dict(zip(ALPHABET, letters))


def validate_key(key):
    """Raise ValueError unless key is a complete one-to-one mapping of A-Z."""
    if not isinstance(key, dict):
        raise ValueError("Key must be a dict {plaintext letter: ciphertext letter}.")
    if set(key.keys()) != set(ALPHABET):
        raise ValueError("Key must contain exactly the 26 letters A-Z as plaintext letters.")
    values = list(key.values())
    if any((not isinstance(v, str)) or v not in ALPHABET for v in values):
        raise ValueError("Key values must be single uppercase letters A-Z.")
    if len(set(values)) != 26:
        raise ValueError("Key is not a permutation: some ciphertext letters are used twice.")
    return True


def invert_key(key):
    """Return {cipher: plain} from a {plain: cipher} key."""
    validate_key(key)
    return {c: p for p, c in key.items()}


def _translate(text, mapping):
    table = {}
    for src, dst in mapping.items():
        table[ord(src)] = dst
        table[ord(src.lower())] = dst.lower()
    return text.translate(table)


def encrypt(text, key):
    """Encrypt with a {plain: cipher} key, preserving case and non-letters."""
    validate_key(key)
    return _translate(text, key)


def decrypt(text, key):
    """Decrypt with the SAME {plain: cipher} key used to encrypt."""
    return _translate(text, invert_key(key))
