"""CRYPTANALYZER - Streamlit interface (all logic lives in src/)."""
import random

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.attacks import frequency_attack, hill_climbing
from src.cipher import ALPHABET, decrypt, encrypt, generate_key
from src.evaluation import char_recovery_rate, key_scores, load_eval_text, make_sample, run_benchmark, summarize
from src.frequencies import FRENCH_LETTER_FREQ, letter_counts, normalize_text, strip_accents, to_percentages, top_ngrams
from src.language_model import FrenchLanguageModel

st.set_page_config(page_title="CRYPTANALYZER", page_icon="🔓", layout="wide")


@st.cache_resource(show_spinner="Training the French language model...")
def get_model():
    return FrenchLanguageModel()


# ------------------------------------------------------------------ header
st.title("CRYPTANALYZER — Monoalphabetic Substitution Attack")
st.caption("Estimates the French plaintext of a substitution-cipher text using language statistics "
           "and Hill Climbing. Results are *estimated candidates*, not guaranteed decryptions.")

try:
    model = get_model()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Cannot load the French language model: {exc}")
    st.stop()

ss = st.session_state
ss.setdefault("cipher_input", "")
ss.setdefault("known", None)       # dict(plain, key, cipher) when we generated the cryptogram
ss.setdefault("attack_out", None)
ss.setdefault("bench_rows", None)


def use_sample():
    plain = make_sample(load_eval_text(), 400, offset_words=random.randint(0, 300))
    key = generate_key(random.randint(0, 10**6))
    cipher = encrypt(plain, key)
    ss.cipher_input = cipher
    ss.known = dict(plain=plain, key=key, cipher=cipher)
    ss.attack_out = None


def encrypt_own():
    text = ss.get("own_plain", "")
    if not normalize_text(text):
        ss.own_msg = "Please type a French text containing letters."
        return
    plain = strip_accents(text)          # accents are removed before encryption
    key = generate_key(int(ss.get("own_seed", 0)))
    cipher = encrypt(plain, key)
    ss.cipher_input = cipher
    ss.known = dict(plain=plain, key=key, cipher=cipher)
    ss.attack_out = None
    ss.own_msg = ""


# ------------------------------------------------------------------ input
st.header("1. Input")
c1, c2 = st.columns([3, 1])
with c1:
    st.text_area("Ciphertext", key="cipher_input", height=180,
                 placeholder="Paste a monoalphabetic substitution ciphertext here...")
with c2:
    st.button("Load a sample ciphertext", on_click=use_sample)
    st.caption("Generates a random key and encrypts a French text the model was NOT trained on.")
with st.expander("Or encrypt your own French text to create a test cryptogram"):
    st.text_area("French plaintext", key="own_plain", height=100)
    st.number_input("Key seed", key="own_seed", min_value=0, value=0, step=1)
    st.button("Encrypt and use as ciphertext", on_click=encrypt_own)
    if ss.get("own_msg"):
        st.warning(ss.own_msg)

ciphertext = ss.cipher_input
n_letters = len(normalize_text(ciphertext))
if ss.known and ss.known["cipher"] != ciphertext:
    ss.known = None                      # user edited the text: ground truth no longer valid
if not ciphertext.strip():
    st.info("Paste a ciphertext or load a sample to begin.")
elif n_letters == 0:
    st.warning("The input contains no alphabetic characters (A-Z). Nothing to analyse.")
else:
    st.caption(f"{n_letters} letters detected.")
    if n_letters < 100:
        st.warning("Very short ciphertext: statistics are unreliable, expect a wrong result.")

has_input = n_letters > 0

# ------------------------------------------------------------------ settings
st.header("2. Attack settings")
algo = st.radio("Attack", ["Hill Climbing", "Frequency Analysis"], horizontal=True)
if algo == "Hill Climbing":
    s1, s2, s3 = st.columns(3)
    iterations = s1.number_input("Iterations per restart", 100, 50000, 4000, step=500)
    restarts = s2.number_input("Random restarts", 1, 50, 10)
    seed = s3.number_input("Random seed", 0, 10**9, 42)
run = st.button("Run attack", type="primary", disabled=not has_input)

if run and has_input:
    try:
        base = frequency_attack(ciphertext, model)
        out = {"cipher": ciphertext, "base": base, "hc": None}
        if algo == "Hill Climbing":
            bar = st.progress(0.0, text="Hill Climbing...")
            out["hc"] = hill_climbing(ciphertext, model, int(iterations), int(restarts), int(seed),
                                      progress=lambda f: bar.progress(f, text="Hill Climbing..."))
            bar.empty()
        ss.attack_out = out
    except Exception as exc:             # show a useful message instead of crashing
        ss.attack_out = None
        st.error(f"The attack failed: {exc}")

# ------------------------------------------------------------------ frequency analysis
if has_input:
    st.header("3. Frequency analysis")
    counts = letter_counts(ciphertext)
    pct = to_percentages(counts)
    t1, t2 = st.columns([1, 2])
    with t1:
        df = pd.DataFrame({"Letter": list(ALPHABET), "Count": [counts[l] for l in ALPHABET],
                           "Cipher %": [round(pct[l], 2) for l in ALPHABET],
                           "French %": [FRENCH_LETTER_FREQ[l] for l in ALPHABET]})
        st.dataframe(df, hide_index=True, height=300)
    with t2:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        xs = range(26)
        ax.bar([x - 0.2 for x in xs], [pct[l] for l in ALPHABET], 0.4, label="Ciphertext")
        ax.bar([x + 0.2 for x in xs], [FRENCH_LETTER_FREQ[l] for l in ALPHABET], 0.4, label="French (typical)")
        ax.set_xticks(list(xs)); ax.set_xticklabels(list(ALPHABET)); ax.set_ylabel("%")
        ax.legend(); ax.set_title("Letter frequencies"); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
    b1, b2 = st.columns(2)
    for col, n, name in ((b1, 2, "bigrams"), (b2, 3, "trigrams")):
        with col:
            st.subheader(f"Most common {name}")
            rows = top_ngrams(ciphertext, n, 10)
            st.dataframe(pd.DataFrame(rows, columns=[name[:-1].capitalize(), "Count", "%"]).round(2),
                         hide_index=True)

# ------------------------------------------------------------------ results
out = ss.attack_out
if out and out["cipher"] == ciphertext:
    st.header("4. Results — estimated candidates")
    known = ss.known
    base, hc = out["base"], out["hc"]

    def recovery_line(res):
        if known:
            rate = char_recovery_rate(known["plain"], res.plaintext)
            exact, kp = key_scores(known["key"], res.key, ciphertext)
            return (f"Known-plaintext check: **{rate:.1%}** of letters recovered · "
                    f"exact key: **{'yes' if exact else 'no'}** · "
                    f"mapping correct for **{kp:.0%}** of the letters present in the ciphertext.")
        return None

    st.subheader("Initial frequency-based hypothesis")
    st.text_area("Frequency-analysis plaintext", base.plaintext, height=140, disabled=True)
    m1, m2 = st.columns(2)
    m1.metric("Language-model score", f"{base.score:.1f}")
    m2.metric("Time", f"{base.seconds * 1000:.1f} ms")
    line = recovery_line(base)
    if line:
        st.caption(line)
    for w in base.warnings:
        st.warning(w)

    final = hc or base
    if hc:
        st.subheader("Best optimized plaintext (Hill Climbing)")
        st.text_area("Hill Climbing plaintext", hc.plaintext, height=180, disabled=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Language-model score", f"{hc.score:.1f}",
                  delta=f"{hc.score - base.score:+.1f} vs frequency guess")
        k2.metric("Iterations", f"{hc.iterations:,}")
        k3.metric("Restarts", hc.restarts)
        k4.metric("Time", f"{hc.seconds:.2f} s")
        line = recovery_line(hc)
        if line:
            st.success(line)
        if len(hc.top_candidates) > 1:
            with st.expander("Other candidates (best of each distinct restart)"):
                for sc, txt, _ in hc.top_candidates[1:]:
                    st.markdown(f"**Score {sc:.1f}**")
                    st.text(txt[:400])
        st.caption("Restart scores: " + ", ".join(f"{s:.0f}" for s in hc.restart_scores))

    st.subheader("Candidate key")
    present = {l for l in normalize_text(ciphertext)}
    inv = {c: p for p, c in final.key.items()}
    kdf = pd.DataFrame({"Cipher letter": list(ALPHABET),
                        "→ Plain letter": [inv[l] for l in ALPHABET],
                        "In ciphertext": ["yes" if l in present else "no (guess)" for l in ALPHABET]}).T
    kdf.columns = list(ALPHABET)
    st.dataframe(kdf)
    st.caption("Letters absent from the ciphertext carry no evidence: their mapping is arbitrary.")
    st.download_button("Download estimated plaintext", final.plaintext, "estimated_plaintext.txt")

# ------------------------------------------------------------------ evaluation
st.header("5. Evaluation")
st.write("Encrypts held-out French samples with random keys, attacks them and measures recovery. "
         "Runs separately from normal decryption (about 10–30 seconds).")
e1, e2 = st.columns(2)
trials = e1.number_input("Trials per length", 1, 20, 5)
bench_seed = e2.number_input("Benchmark seed", 0, 10**6, 0)
if st.button("Run benchmark"):
    bar = st.progress(0.0, text="Benchmark running...")
    try:
        ss.bench_rows = run_benchmark(model, trials=int(trials), seed=int(bench_seed),
                                      progress=lambda f: bar.progress(f, text="Benchmark running..."))
    except Exception as exc:
        ss.bench_rows = None
        st.error(f"Benchmark failed: {exc}")
    bar.empty()

if ss.bench_rows:
    summ = pd.DataFrame(summarize(ss.bench_rows))
    show = summ.rename(columns={"attack": "Attack", "length": "Letters", "trials": "Trials",
                                "char_recovery": "Plaintext recovery", "key_exact": "Exact key recovery",
                                "key_present": "Key recovery (letters present)", "avg_seconds": "Avg time (s)"})
    st.dataframe(show.style.format({"Plaintext recovery": "{:.1%}", "Exact key recovery": "{:.0%}",
                                    "Key recovery (letters present)": "{:.1%}", "Avg time (s)": "{:.3f}"}),
                 hide_index=True)
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, g in summ.groupby("attack"):
        ax.plot(g["length"], g["char_recovery"] * 100, marker="o", label=name)
    ax.set_xlabel("Ciphertext length (letters)"); ax.set_ylabel("Plaintext recovery (%)")
    ax.set_ylim(0, 105); ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.caption("Plaintext recovery is position-based (matching letters / original letters); it does not "
               "measure meaning. Exact key recovery is stricter: it needs all 26 mappings right, and "
               "letters missing from short ciphertexts can never be inferred.")
