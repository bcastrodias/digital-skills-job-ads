"""The versioned skill dictionary, in two layers (paper Section 4.3, Appendix B).

Layer 1, ``data/dictionary/terms.csv``: surface term -> canonical skill. This is the fine
level, the one that is classified. Every term with the same canonical skill is an alias
("ms excel", "planilhas excel", "excel" -> Excel).

Layer 2, ``data/dictionary/canonical_groups.csv``: canonical skill -> group. This is only
aggregation by a fixed, editable table. A group is one of the 23 groups defined in
``data/dictionary/groups_v04.json`` or one of two pseudo-groups:

* ``NAO_DIGITAL``: the term was reviewed and is not a digital skill ("5S", "atendimento ao
  cliente"). It is kept so that it is recognised, and discarded, when the model returns it.
* ``DEPENDE``: the term alone does not define the skill and the context decides
  ("oracle" may be a database or an ERP).

Moving the boundary of a group means editing rows of the second table. No term is recoded
and no model is retrained.

A few compound terms name two canonical skills at once. They are written with ``|`` in the
``canonical`` column ("ERP|WMS") and their group is the ``|``-joined groups of the parts.

The entries were coded by LLM agents, without human review of each entry.

Two versions are served from the same file:

* the production version (all 4,820 terms), used on the census;
* the evaluation version (``in_evaluation_version == "yes"``, 4,702 terms), which keeps
  only terms supported by ads outside the reserved and test partitions. Every comparison
  with the gold standard uses this version, so that no term learnt from evaluation ads
  helps the evaluation.

Run ``python src/dictionary.py`` to print the size of each version and of each group.
"""
import re
import unicodedata
from collections import Counter

import pandas as pd

import paths


def normalise(text):
    """Fixed normalisation applied to every term before lookup.

    Lower case, accents removed, punctuation turned into spaces (except ``+ # .``, which are
    part of names such as C++, C# and .NET), isolated dots removed, spaces collapsed.
    Words that express proficiency ("avancado", "basico") are NOT removed, because they can
    change the group (advanced Excel and Excel belong to different groups).
    """
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9+#. ]", " ", text)
    # A loose dot goes away; the dots of ".net" and "node.js" stay.
    text = re.sub(r"(?<![a-z0-9])\.|\.(?![a-z0-9])", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find(term, text):
    """Position of the first whole-word occurrence of ``term`` in ``text``, or -1.

    "excel" does not match inside "excelente". "office" preceded by "home" is ignored,
    because "home office" is a work arrangement and not the office suite.
    """
    term, text = term.lower(), text.lower()
    for match in re.finditer(r"(?<![\w])" + re.escape(term) + r"(?![\w])", text):
        is_home_office = term == "office" and text[max(0, match.start() - 5):match.start()] == "home "
        if not is_home_office:
            return match.start()
    return -1


def canonical_groups():
    """Second layer: lower-cased canonical skill -> group."""
    table = pd.read_csv(paths.DICT_GROUPS, dtype=str).fillna("")
    return dict(zip(table["canonical"].str.lower(), table["group"]))


def load(evaluation_version=True):
    """Return the dictionary as ``{normalised term: (canonical skill, group)}``.

    The group is never stored with the term: it is looked up in the second layer, so an
    edit of ``canonical_groups.csv`` takes effect without touching the terms.
    """
    terms = pd.read_csv(paths.DICT_TERMS, dtype=str).fillna("")
    terms["term"] = terms["term"].map(normalise)
    terms = terms.drop_duplicates("term", keep="last")
    if evaluation_version:
        terms = terms[terms["in_evaluation_version"] == "yes"]
    groups = canonical_groups()

    def group_of(canonical):
        return "|".join(groups[part.strip().lower()] for part in canonical.split("|"))

    return {term: (canonical, group_of(canonical)) for term, canonical in zip(terms["term"], terms["canonical"])}


def summary(dictionary):
    """Number of surface terms and of canonical skills per group.

    A compound term counts once in each group it names, so the sum over groups can exceed
    the number of terms by the number of compound terms.
    """
    terms_per_group, canonicals_per_group = Counter(), {}
    for canonical, group in dictionary.values():
        for part, part_group in zip(canonical.split("|"), group.split("|")):
            terms_per_group[part_group] += 1
            canonicals_per_group.setdefault(part_group, set()).add(part.strip().lower())
    rows = [{"group": g, "surface_terms": n, "canonical_skills": len(canonicals_per_group[g])}
            for g, n in sorted(terms_per_group.items())]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for label, flag in (("production version", False), ("evaluation version", True)):
        dictionary = load(evaluation_version=flag)
        canonicals = {part.strip().lower() for canonical, _ in dictionary.values() for part in canonical.split("|")}
        print(f"{label}: {len(dictionary):,} surface terms, {len(canonicals):,} canonical skills")
    print(summary(load(evaluation_version=False)).to_string(index=False))
