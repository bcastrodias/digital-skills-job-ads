"""Agreement between the two annotators of each ad, before adjudication (paper Section 3.5).

Everything is computed from ``data/gold/gold_standard_500.csv``; no API is called.

Tables written to ``results/``:

    agreement_questions.csv    level, IT function and occupational area: agreement, weighted
                               agreement, Cohen's kappa, linear kappa (level only) and
                               Krippendorff's alpha, for all pairs and without the pair C-D,
                               which agrees far more than the others
    agreement_by_pair.csv      simple agreement by pair of annotators (Appendix A)
    agreement_level_pairs.csv  which pairs of levels the disagreements fall on (Table S2)
    agreement_skills.csv       agreement on the skills copied from the ad: literal strings,
                               canonical skills only, and harmonised sets (see harmonise.py)

Intervals: for the three questions, a bootstrap of ads (2,000 replicates, seed 20261208);
for the skills, a bootstrap stratified by sampling stratum (2,000 replicates, seed 20261227).
"Weighted" uses the sampling weights. The level is ordinal, so it also gets the linearly
weighted kappa and the ordinal alpha.

Requires the ``krippendorff`` package.

Usage:  python src/annotator_agreement.py [--out results]
"""
import argparse
import sys
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import dictionary as dic_module
import harmonise
import paths

LEVELS = paths.LEVELS
N_BOOTSTRAP = 2000
QUESTIONS = (("level", True), ("it_function", False), ("area", False))   # (column prefix, is ordinal)


def kappa(a, b, ordinal=False):
    if ordinal:
        return cohen_kappa_score(a.map(LEVELS.index), b.map(LEVELS.index), weights="linear")
    return cohen_kappa_score(a, b)


def agreement_with_intervals(a, b, weight, ordinal, rng):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    weight = weight.reset_index(drop=True).astype(float)

    def measures(indices):
        aa, bb, ww = a[indices], b[indices], weight[indices]
        same = aa.values == bb.values
        out = [same.mean(), (same * ww.values).sum() / ww.sum(), kappa(aa, bb)]
        if ordinal:
            out.append(kappa(aa, bb, True))
        return out

    point = measures(np.arange(len(a)))
    boot = np.array([measures(rng.integers(0, len(a), len(a))) for _ in range(N_BOOTSTRAP)])
    low, high = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    names = ["agreement", "weighted_agreement", "kappa"] + (["linear_kappa"] if ordinal else [])
    row = {"n": len(a)}
    row.update({name: round(value, 3) for name, value in zip(names, point)})
    row.update({f"{name}_ci95": f"{lo:.2f} to {hi:.2f}" for name, lo, hi in zip(names, low, high)})
    return row


def alpha(a, b, ordinal):
    categories = LEVELS if ordinal else sorted(set(a) | set(b))
    matrix = np.array([[categories.index(x) for x in a], [categories.index(x) for x in b]], dtype=float)
    return round(krippendorff.alpha(reliability_data=matrix, level_of_measurement="ordinal" if ordinal else "nominal"), 3)


def questions_table(gold):
    rng = np.random.default_rng(20261208)
    rows = []
    for question, ordinal in QUESTIONS:
        for label, subset in (("all pairs", gold), ("without the pair C-D", gold[gold["pair"] != "CD"])):
            first, second = subset[f"{question}_1"], subset[f"{question}_2"]
            row = {"question": question, "subset": label}
            row.update(agreement_with_intervals(first, second, subset["weight"], ordinal, rng))
            row["krippendorff_alpha"] = alpha(first, second, ordinal)
            rows.append(row)
    return pd.DataFrame(rows)


def by_pair_table(gold):
    rows = []
    for pair, subset in gold.groupby("pair"):
        row = {"pair": pair, "ads": len(subset)}
        for question, _ in QUESTIONS:
            row[question] = round((subset[f"{question}_1"] == subset[f"{question}_2"]).mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def level_pairs_table(gold):
    disputed = gold[gold["level_1"] != gold["level_2"]]
    pairs = pd.Series([" x ".join(sorted((a, b), key=LEVELS.index))
                       for a, b in zip(disputed["level_1"], disputed["level_2"])]).value_counts()
    return pd.DataFrame([{"pair_of_levels": pair, "ads": n, "share_of_disagreements": round(n / len(disputed), 3)}
                         for pair, n in pairs.items()])


def skills_table(gold):
    """Agreement on the skills, under three ways of comparing the two copies."""
    dictionary = dic_module.load(evaluation_version=True)
    weight = gold["weight"].values
    stratum = gold["stratum"].values
    strata = [np.where(stratum == s)[0] for s in sorted(set(stratum))]
    rng = np.random.default_rng(20261227)

    def sets(kind):
        first, second = [], []
        for row in gold.itertuples():
            if kind == "literal":
                a, b = set(harmonise.spans(row.skills_1)), set(harmonise.spans(row.skills_2))
            else:
                (canon_a, left_a), (canon_b, left_b) = harmonise.scan(row.skills_1, dictionary), harmonise.scan(row.skills_2, dictionary)
                a, b = (canon_a, canon_b) if kind == "canonical only" else (canon_a | left_a, canon_b | left_b)
            first.append(a)
            second.append(b)
        return first, second

    def measures(first, second, indices):
        common = np.array([len(first[i] & second[i]) for i in indices])
        n_first = np.array([len(first[i]) for i in indices])
        n_second = np.array([len(second[i]) for i in indices])
        union = n_first + n_second - common
        w = weight[indices]
        jaccard = np.where(union > 0, common / np.maximum(union, 1), 1.0)
        any_skill = union > 0
        identical = common == union
        return {
            "pooled_f1": 2 * common.sum() / (n_first.sum() + n_second.sum()),
            "mean_jaccard_all_ads": jaccard.mean(),
            "mean_jaccard_ads_with_a_skill": jaccard[any_skill].mean(),
            "identical_sets": identical.mean(),
            "identical_sets_weighted": (identical * w).sum() / w.sum(),
            "identical_sets_ads_with_a_skill": identical[any_skill].mean(),
            "ads_with_a_skill": int(any_skill.sum()),
            "items_annotator_1": int(n_first.sum()),
            "items_annotator_2": int(n_second.sum()),
            "items_in_common": int(common.sum()),
        }

    with_interval = ("pooled_f1", "mean_jaccard_all_ads", "mean_jaccard_ads_with_a_skill", "identical_sets", "identical_sets_weighted")
    rows = []
    for kind in ("literal", "canonical only", "harmonised"):
        first, second = sets(kind)
        point = measures(first, second, np.arange(len(gold)))
        boot = []
        for _ in range(N_BOOTSTRAP):
            indices = np.concatenate([rng.choice(members, len(members)) for members in strata])
            boot.append(measures(first, second, indices))
        row = {"comparison": kind}
        for name, value in point.items():
            row[name] = round(value, 4) if isinstance(value, float) else value
            if name in with_interval:
                low, high = np.percentile([b[name] for b in boot], [2.5, 97.5])
                row[name + "_ci95"] = f"{low:.3f} to {high:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=paths.RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")

    gold = pd.read_csv(paths.GOLD, dtype=str).fillna("")
    assert len(gold) == 500
    gold["weight"] = gold["weight"].astype(float)
    gold["pair"] = gold["annotator_1"] + gold["annotator_2"]

    for name, table in (("agreement_questions.csv", questions_table(gold)),
                        ("agreement_by_pair.csv", by_pair_table(gold)),
                        ("agreement_level_pairs.csv", level_pairs_table(gold)),
                        ("agreement_skills.csv", skills_table(gold))):
        table.to_csv(args.out / name, index=False, encoding="utf-8")
        print(f"\n== {name}\n{table.T.to_string() if name.endswith('skills.csv') else table.to_string(index=False)}")


if __name__ == "__main__":
    main()
