"""Text cleaning and n-gram matching used to compare a fixed skill list with job-ad text.

Steps applied to both sides of a comparison (list labels and ad text):
lower case, punctuation removal, Portuguese stop-word removal (NLTK), lemmatisation of each
token in isolation (spaCy pt_core_news_sm) and accent removal. Matching is exact on the
cleaned n-grams.

The optional `singular` function is a second, more permissive normaliser: it replaces
lemmatisation by a rule that maps Portuguese plurals to singular forms. A term counts as
matched under "singular = plural" if it matches with either normaliser.

Requirements: nltk (corpus "stopwords"), spacy with the model pt_core_news_sm.
"""
import re
import unicodedata

PUNCT = re.compile(r"[\\/+():;,.\-]+")
NOT_LETTER = re.compile(r"[^a-zA-ZÀ-ÿ0-9#+]+")  # keeps # and + (c#, c++)


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def tokenize(text):
    return [t for t in NOT_LETTER.split(PUNCT.sub(" ", str(text)).lower()) if t]


def load_stopwords():
    from nltk.corpus import stopwords
    p = set(stopwords.words("portuguese"))
    return p | {strip_accents(w) for w in p}


def lemma_table(vocab):
    """Lemma of each token taken in isolation (no sentence context)."""
    import spacy
    nlp = spacy.load("pt_core_news_sm", exclude=["parser", "ner"])
    vocab = sorted(vocab)
    return {vocab[i]: (doc[0].lemma_.lower() if len(doc) else vocab[i])
            for i, doc in enumerate(nlp.pipe(vocab, batch_size=5000))}


def clean(tokens, stop, lemma):
    """stop-word removal -> lemma -> accent removal"""
    return [strip_accents(lemma.get(t, t)) for t in tokens if t not in stop]


def singular(t):
    t = strip_accents(t)
    for a, b in (("oes", "ao"), ("aes", "ao"), ("ais", "al"), ("eis", "el"), ("ns", "m"), ("res", "r"), ("zes", "z")):
        if len(t) > 4 and t.endswith(a):
            return t[:-len(a)] + b
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def clean_singular(tokens, stop, lemma=None):
    return [singular(t) for t in tokens if t not in stop]


def build_matcher(labels, texts, cleaner=clean):
    """labels: list of (phrase, preferred_label). A phrase that starts with "\\x00" is a label
    whose first word (a verb) was dropped; it is kept only if two or more words remain.
    Returns a function text -> set of preferred labels found, and the number of distinct keys."""
    stop = load_stopwords()
    toks = [(["x"] if f.startswith("\x00") else []) + tokenize(f.lstrip("\x00")) for f, _ in labels]
    vocab = {t for ts in toks for t in ts}
    for x in texts:
        vocab.update(tokenize(x))
    lemma = lemma_table(vocab - stop) if cleaner is clean else {}
    keys = {}
    for (f, pref), ts in zip(labels, toks):
        lim = cleaner(ts[1:] if f.startswith("\x00") else ts, stop, lemma)
        key = " ".join(lim)
        if f.startswith("\x00") and len(lim) < 2:
            continue
        if len(key) > 1:  # one-letter keys ("R", "C") would match "R$" and stray letters
            keys.setdefault(key, set()).add(pref)
    n_max = max(len(k.split()) for k in keys)

    def match(text):
        lim = cleaner(tokenize(text), stop, lemma)
        found = set()
        for j in range(len(lim)):
            for n in range(1, min(n_max, len(lim) - j) + 1):
                found |= keys.get(" ".join(lim[j:j + n]), set())
        return found
    return match, len(keys)
