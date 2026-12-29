"""Harmonisation of skill strings with the dictionary (paper Sections 3.5 and 5.2).

Annotators and the model copy skills literally from the ad, and most of the difference
between two copies is where the span was cut ("redes" against "conhecimento em redes LAN,
Wi-Fi, VLAN, DHCP e DNS"), not what was meant. Comparing the literal text understates the
agreement, so every comparison of skill sets in this repository first harmonises both
sides with the same deterministic procedure, with no human or model decision:

1. each copied span is normalised (``dictionary.normalise``) and scanned from left to
   right; at each position the LONGEST dictionary term wins (up to six words) and is
   replaced by its canonical skill;
2. a term that the dictionary marks as not digital is consumed and discarded;
3. a span in which no dictionary term was found is kept as a "leftover": its normalised
   text without function words. Leftovers are the unknown terms that feed the review
   queue (``unknown_terms.py``).

The harmonised set of an ad is the union of the canonical skills found and the leftovers.

The procedure was defined after the annotations had been received, so it is a post hoc
analysis; the literal agreement is reported next to it (``annotator_agreement.py``).
"""
import dictionary as dic_module
import paths

# Function words and generic nouns of requirement that carry no skill by themselves
# (Portuguese, already normalised: no accents). They are dropped from leftovers only.
STOPWORDS = set(
    "de da do das dos e em a o as os com para por no na nos nas ou um uma ao conhecimento conhecimentos "
    "experiencia nocoes dominio uso basico basica avancado avancada intermediario".split()
)

MAX_TERM_WORDS = 6


def spans(skills):
    """Split a ``;``-separated list of copied skills into normalised, non-empty spans."""
    return [span for span in (dic_module.normalise(part) for part in str(skills).split(";")) if span]


def scan(skills, dictionary):
    """Harmonise one ``;``-separated list of copied skills.

    Returns ``(canonical skills found, leftovers)``, both as sets.
    """
    found, leftovers = set(), set()
    for span in spans(skills):
        words = span.split()
        position = 0
        matched_any = False
        unmatched_words = []
        while position < len(words):
            # Try the longest candidate first, then shorter ones.
            for length in range(min(MAX_TERM_WORDS, len(words) - position), 0, -1):
                candidate = " ".join(words[position:position + length])
                if candidate in dictionary:
                    canonical, group = dictionary[candidate]
                    if group != paths.NOT_DIGITAL:
                        found.add(canonical)
                    position += length
                    matched_any = True
                    break
            else:
                unmatched_words.append(words[position])
                position += 1
        content_words = [word for word in unmatched_words if word not in STOPWORDS]
        # A span is a leftover only when NOTHING in it was known to the dictionary.
        if not matched_any and content_words:
            leftovers.add(" ".join(content_words))
    return found, leftovers


def harmonised_set(skills, dictionary):
    """Comparable set of an ad: canonical skills (lower case) plus leftovers.

    Leftovers are prefixed with ``s:`` so that an unknown string can never collide with the
    name of a canonical skill.
    """
    found, leftovers = scan(skills, dictionary)
    return {canonical.lower() for canonical in found} | {"s:" + leftover for leftover in leftovers}


def jaccard(a, b):
    """Jaccard similarity of two sets; two empty sets agree fully."""
    return round(len(a & b) / len(a | b), 3) if (a | b) else 1.0
