"""How much of what annotators copied from job ads is in the ESCO "Digital" collection?

Reproduces, from public material only:
  - the share of the 1,451 skill strings copied by the annotators that match an ESCO label
    (list as published; favourable version; each with and without "singular = plural");
  - the share of ads in which the list finds a digital requirement, against the gold standard,
    from the per-ad match flags in data/esco/esco_match_per_ad.csv. Those flags were computed
    on the ad texts, which cannot be redistributed, with the same functions used here.

Run from the repository root:  python src/esco_coverage.py
"""
import csv
import re
from pathlib import Path

import text_cleaning as tc

ROOT = Path(__file__).resolve().parent.parent
NO_DIGITAL = "Sem exigência digital"


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def esco_labels(favourable):
    """Published version: preferred and alternative Portuguese labels.
    Favourable version: also the label without its initial verb (skills of type
    "competência" with more than two words) and Brazilian variants of European Portuguese terms."""
    variants = [(r["european_portuguese"], r["brazilian_portuguese"]) for r in read(ROOT / "data/esco/ptbr_variants.csv")]
    out = []
    for r in read(ROOT / "data/esco/esco_digital_pt_v1.2.0.csv"):
        fr = [r["preferido"]] + [a.strip() for a in r["alternativos"].split("|") if a.strip()]
        fr = [re.sub(r"[«»\"]", "", f) for f in fr]
        if favourable:
            ext = []
            for f in fr:
                w = f.split()
                if r["tipo"] == "competência" and len(w) > 2:
                    ext.append("\x00" + " ".join(w[1:]))
            fr += ext
            fr += [f.replace(a, b) for f in list(fr) for a, b in variants if a in f]
        out += [(f, r["preferido"]) for f in dict.fromkeys(fr)]
    return out


def coverage():
    strings = [r["string"] for r in read(ROOT / "data/gold/gold_skill_strings.csv")]
    rows = []
    for name, fav in (("as published", False), ("favourable", True)):
        m1, _ = tc.build_matcher(esco_labels(fav), strings, tc.clean)
        m2, _ = tc.build_matcher(esco_labels(fav), strings, tc.clean_singular)
        a = [bool(m1(s)) for s in strings]
        b = [x or bool(m2(s)) for x, s in zip(a, strings)]
        rows.append((name, "original", sum(a) / len(a)))
        rows.append((name, "singular = plural", sum(b) / len(b)))
    return len(strings), rows


def per_ad():
    gold = {r["vacancy_id"]: r for r in read(ROOT / "data/gold/gold_standard_500.csv")}
    rows = []
    flags = read(ROOT / "data/esco/esco_match_per_ad.csv")
    cols = [c for c in flags[0] if c != "vacancy_id"]
    wsum = sum(float(g["weight"]) for g in gold.values())
    ref = {v: g["level"] != NO_DIGITAL for v, g in gold.items()}
    rows.append(("gold standard", sum(float(gold[v]["weight"]) for v in gold if ref[v]) / wsum, None, None))
    for c in cols:
        hit = {r["vacancy_id"]: r[c] == "1" for r in flags}
        w = lambda cond: sum(float(gold[v]["weight"]) for v in gold if cond(v))
        rows.append((c, w(lambda v: hit[v]) / wsum, w(lambda v: hit[v] and ref[v]) / w(lambda v: ref[v]),
                     w(lambda v: not hit[v] and not ref[v]) / w(lambda v: not ref[v])))
    return rows


if __name__ == "__main__":
    n, rows = coverage()
    print(f"Strings copied by the annotators: {n}")
    for name, matcher, c in rows:
        print(f"  ESCO Digital (pt), {name:13s} {matcher:18s} coverage {100 * c:5.1f}%")
    print("Share of ads with a digital requirement (weighted), sensitivity and specificity:")
    for name, p, se, sp in per_ad():
        extra = "" if se is None else f"  sensitivity {100 * se:5.1f}%  specificity {100 * sp:5.1f}%"
        print(f"  {name:34s} {100 * p:5.1f}%{extra}")
