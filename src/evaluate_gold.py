"""Evaluation of the first stage against the gold standard (paper Sections 5.1, 5.2, 5.6).

Everything here is computed from files in the repository; no API is called.

Tables written to ``results/``:

    level_accuracy.csv        accuracy of the level, simple and weighted, kappa, linear kappa,
                              errors of two levels or more, split by whether the two annotators
                              had agreed; and the same measures for annotator 1 against annotator 2
    level_confusion.csv       confusion matrix (rows = gold standard, columns = model)
    level_by_annotator.csv    kappa of each annotator with the other annotators and with the model
    level_shares.csv          share of ads by level: model raw (census), model corrected (census),
                              human sample alone (the 500 ads), with 95% intervals
    level_shares_checks.csv   width of the intervals, effective sample size, split-half check
    level_shares_one_annotator.csv   the correction when one annotator alone is the reference
    skills_extraction.csv     precision, recall and F1 of the skills, after harmonisation

Uncertainty: one stratified bootstrap (2,000 replicates, resampling ads within each of the
five sampling strata, seed in ``paths.SEED``) is drawn once and reused by every table, so
the intervals of different tables are comparable. "Weighted" means weighted by the sampling
weight of the stratum (ads in the frame / ads sampled).

Correction of the shares (Section 4.5). Let q_j be the share of census ads to which the
model assigns level j, and p_(k|j) the weighted share of gold-standard ads with human
level k among those to which the model assigned level j. The corrected share of level k is
sum_j p_(k|j) q_j. The raw shares q come from ``data/census/level_counts.csv``.

Usage:  python src/evaluate_gold.py [--out results]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import dictionary as dic_module
import harmonise
import paths

LEVELS = paths.LEVELS
ANY_DIGITAL = "Any digital requirement"


def interval(values):
    """95% percentile interval of bootstrap values, formatted."""
    low, high = np.percentile(values, [2.5, 97.5])
    return f"{low:.1f} to {high:.1f}"


def level_index(series):
    return series.map(LEVELS.index).values


def is_digital(levels):
    return np.asarray(levels) != paths.NO_DIGITAL


def load():
    """Gold standard joined with the model output, in the row order of the gold file."""
    gold = pd.read_csv(paths.GOLD, dtype=str).fillna("")
    model = pd.read_csv(paths.GOLD_MODEL, dtype=str).fillna("")
    model = model.rename(columns={"level": "model_level", "skills": "model_skills"})
    data = gold.merge(model[["vacancy_id", "model_level", "model_skills"]], on="vacancy_id")
    assert len(data) == 500
    data["weight"] = data["weight"].astype(float)
    return data


def stratified_bootstrap(data, rng):
    """Indices of the bootstrap replicates: ads are resampled within each sampling stratum."""
    stratum_code = data["stratum"].map({s: i for i, s in enumerate(data["stratum"].unique())}).values
    strata = [np.where(stratum_code == s)[0] for s in range(5)]
    replicates = np.array([np.concatenate([rng.choice(members, len(members)) for members in strata])
                           for _ in range(paths.N_BOOTSTRAP)])
    return stratum_code, strata, replicates


# ---------------------------------------------------------------- level accuracy

def accuracy_row(name, predicted, reference, data, replicates, against_gold):
    weight = data["weight"].values
    hit = (predicted == reference).astype(float)
    ref_idx = np.array([LEVELS.index(v) for v in reference])
    pred_idx = np.array([LEVELS.index(v) for v in predicted])
    row = {
        "comparison": name,
        "accuracy": round(hit.mean() * 100, 1),
        "accuracy_ci95": interval(hit[replicates].mean(1) * 100),
        "weighted_accuracy": round(np.average(hit, weights=weight) * 100, 1),
        "weighted_accuracy_ci95": interval((hit[replicates] * weight[replicates]).sum(1) / weight[replicates].sum(1) * 100),
        "kappa": round(cohen_kappa_score(reference, predicted), 3),
        "linear_kappa": round(cohen_kappa_score(ref_idx, pred_idx, weights="linear"), 3),
        "error_of_two_levels_or_more": round((abs(ref_idx - pred_idx) >= 2).mean() * 100, 1),
        "digital_yes_no_accuracy": round((is_digital(predicted) == is_digital(reference)).mean() * 100, 1),
    }
    if against_gold:
        # "Consensus" ads: the two annotators gave the same level before adjudication.
        consensus = (data["level_1"] == data["level_2"]).values
        wrong = predicted != reference
        disputed_wrong = wrong & ~consensus
        with_losing_annotator = disputed_wrong & ((predicted == data["level_1"].values) | (predicted == data["level_2"].values))
        boot_consensus = np.array([hit[i][consensus[i]].mean() for i in replicates]) * 100
        boot_disputed = np.array([hit[i][~consensus[i]].mean() for i in replicates]) * 100
        gold_digital, pred_digital = is_digital(reference), is_digital(predicted)
        row.update({
            "weighted_share_predicted_digital": round(np.average(pred_digital, weights=weight) * 100, 1),
            "correct": int(hit.sum()),
            "wrong": int(wrong.sum()),
            "accuracy_when_annotators_agreed": round(hit[consensus].mean() * 100, 1),
            "accuracy_when_annotators_agreed_ci95": interval(boot_consensus),
            "accuracy_when_annotators_disagreed": round(hit[~consensus].mean() * 100, 1),
            "accuracy_when_annotators_disagreed_ci95": interval(boot_disputed),
            "wrong_against_both_annotators_agreeing": int((wrong & consensus).sum()),
            "wrong_but_equal_to_the_annotator_not_chosen": int(with_losing_annotator.sum()),
            "wrong_and_equal_to_neither_annotator": int((disputed_wrong & ~with_losing_annotator).sum()),
            "weighted_sensitivity_digital": round((weight * (pred_digital & gold_digital)).sum() / (weight * gold_digital).sum(), 3),
            "weighted_specificity_digital": round((weight * (~pred_digital & ~gold_digital)).sum() / (weight * ~gold_digital).sum(), 3),
        })
    return row


def by_annotator(data):
    """Kappa of each annotator with the colleague who read the same ad, and with the model.

    Computed for all pairs and again without the pair of annotators that agrees most, to show
    that the comparison does not rest on that pair.
    """
    data = data.assign(pair=["".join(sorted(p)) for p in zip(data["annotator_1"], data["annotator_2"])])
    kappa_by_pair = {pair: cohen_kappa_score(g["level_1"], g["level_2"]) for pair, g in data.groupby("pair")}
    top_pair = max(kappa_by_pair, key=kappa_by_pair.get)
    rows = []
    for label, mask in (("all pairs", np.ones(len(data), bool)),
                        (f"without the most concordant pair ({top_pair})", (data["pair"] != top_pair).values)):
        subset = data[mask]
        rows.append({
            "subset": label, "annotator": "all", "n": 2 * len(subset),
            "kappa_with_other_annotators": round(cohen_kappa_score(subset["level_1"], subset["level_2"]), 3),
            "kappa_with_model": round(cohen_kappa_score(pd.concat([subset["level_1"], subset["level_2"]]),
                                                        pd.concat([subset["model_level"], subset["model_level"]])), 3),
        })
        for annotator in "ABCD":
            first, second = subset["annotator_1"] == annotator, subset["annotator_2"] == annotator
            own = pd.concat([subset[first]["level_1"], subset[second]["level_2"]])
            colleague = pd.concat([subset[first]["level_2"], subset[second]["level_1"]])
            model = pd.concat([subset[first]["model_level"], subset[second]["model_level"]])
            rows.append({"subset": label, "annotator": annotator, "n": len(own),
                         "kappa_with_other_annotators": round(cohen_kappa_score(own, colleague), 3),
                         "kappa_with_model": round(cohen_kappa_score(own, model), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- shares and correction

def conditional_matrix(indices, rows, columns, weight):
    """Weighted P(column level | row level) on the ads in ``indices``.

    A row level that does not occur in the (re)sample gets the identity row, i.e. the model
    level is left as it is.
    """
    matrix = np.zeros((5, 5))
    np.add.at(matrix, (rows[indices], columns[indices]), weight[indices])
    totals = matrix.sum(1, keepdims=True)
    return np.where(totals > 0, matrix / np.where(totals == 0, 1, totals), np.eye(5))


def weighted_distribution(indices, values, weight):
    return np.bincount(values[indices], weights=weight[indices], minlength=5) / weight[indices].sum()


def share_digital(distribution):
    return 100 * (1 - distribution[0])


def shares(data, strata, stratum_code, replicates, rng):
    weight = data["weight"].values
    gold_idx, model_idx = level_index(data["level"]), level_index(data["model_level"])
    counts = pd.read_csv(paths.DATA / "census" / "level_counts.csv").set_index("level")["ads"]
    raw = (counts.reindex(LEVELS).fillna(0) / counts.sum()).values      # q_j: model shares on the census

    def estimates(indices):
        return {
            "human": weighted_distribution(indices, gold_idx, weight),
            "corrected": raw @ conditional_matrix(indices, model_idx, gold_idx, weight),
            "model_on_gold": weighted_distribution(indices, model_idx, weight),
        }

    everything = np.arange(len(data))
    point = estimates(everything)
    boot = [estimates(indices) for indices in replicates]

    table = []
    for j, level in enumerate(LEVELS + [ANY_DIGITAL]):
        def value(estimate, key, j=j):
            return 100 * estimate[key][j] if j < 5 else share_digital(estimate[key])
        table.append({
            "level": level,
            "model_raw_census": round(100 * raw[j], 1) if j < 5 else round(share_digital(raw), 1),
            "model_corrected_census": round(value(point, "corrected"), 1),
            "model_corrected_census_ci95": interval([value(b, "corrected") for b in boot]),
            "human_sample_alone": round(value(point, "human"), 1),
            "human_sample_alone_ci95": interval([value(b, "human") for b in boot]),
            "model_raw_on_gold_sample": round(value(point, "model_on_gold"), 1),
            "model_raw_on_gold_sample_ci95": interval([value(b, "model_on_gold") for b in boot]),
        })

    checks = []
    difference = [share_digital(b["corrected"]) - share_digital(b["human"]) for b in boot]
    checks.append({"measure": "any digital requirement: corrected minus human sample alone (points)",
                   "estimate": round(share_digital(point["corrected"]) - share_digital(point["human"]), 1),
                   "ci95": interval(difference)})
    for label, key in (("human sample alone", "human"), ("model corrected", "corrected")):
        low, high = np.percentile([share_digital(b[key]) for b in boot], [2.5, 97.5])
        checks.append({"measure": f"width of the 95% interval, any digital requirement: {label}",
                       "estimate": round(high - low, 1), "ci95": ""})
    checks.append({"measure": "effective sample size of the gold standard (Kish)",
                   "estimate": round(weight.sum() ** 2 / (weight ** 2).sum(), 1), "ci95": ""})
    # Split-half check: the correction matrix is estimated on a random half of each stratum and
    # the corrected share is compared with the human share of the other half (1,000 splits).
    gaps = []
    for _ in range(1000):
        half = np.concatenate([rng.permutation(members)[: len(members) // 2] for members in strata])
        other = np.setdiff1d(everything, half)
        corrected = raw @ conditional_matrix(half, model_idx, gold_idx, weight)
        gaps.append(share_digital(corrected) - share_digital(weighted_distribution(other, gold_idx, weight)))
    gaps = np.array(gaps)
    checks.append({"measure": "split-half check (1,000 splits by stratum): corrected on one half minus human on the other, mean",
                   "estimate": round(gaps.mean(), 2), "ci95": f"root mean squared error {np.sqrt((gaps ** 2).mean()):.1f}"})

    # One annotator alone as the reference: only the ads that annotator read (about 250),
    # with the weights rebuilt for that subsample.
    frame_size = np.array([weight[members].sum() for members in strata])
    one_annotator = []

    def corrected_with(indices, reference):
        codes = stratum_code[indices]
        subsample_weight = frame_size[codes] / np.bincount(codes, minlength=5)[codes]
        matrix = np.zeros((5, 5))
        np.add.at(matrix, (model_idx[indices], reference), subsample_weight)
        totals = matrix.sum(1, keepdims=True)
        matrix = np.where(totals > 0, matrix / np.where(totals == 0, 1, totals), np.eye(5))
        return raw @ matrix

    for annotator in "ABCD":
        read = ((data["annotator_1"] == annotator) | (data["annotator_2"] == annotator)).values
        indices = np.where(read)[0]
        own = np.where(data["annotator_1"] == annotator, level_index(data["level_1"]), level_index(data["level_2"]))
        with_annotator = corrected_with(indices, own[indices])
        with_gold = corrected_with(indices, gold_idx[indices])
        sub_strata = [np.where(read & (stratum_code == s))[0] for s in range(5)]
        boot_pairs = []
        for _ in range(paths.N_BOOTSTRAP):
            resampled = np.concatenate([rng.choice(members, len(members)) for members in sub_strata])
            boot_pairs.append((share_digital(corrected_with(resampled, own[resampled])),
                               share_digital(corrected_with(resampled, gold_idx[resampled]))))
        boot_pairs = np.array(boot_pairs)
        one_annotator.append({
            "reference": f"annotator {annotator} alone", "n": len(indices),
            "corrected_any_digital": round(share_digital(with_annotator), 1), "ci95": interval(boot_pairs[:, 0]),
            "corrected_computer_literacy": round(100 * with_annotator[1], 1),
            "adjudicated_labels_on_the_same_ads": round(share_digital(with_gold), 1),
            "difference": round(share_digital(with_annotator) - share_digital(with_gold), 1),
            "difference_ci95": interval(boot_pairs[:, 0] - boot_pairs[:, 1]),
        })
    return pd.DataFrame(table), pd.DataFrame(checks), pd.DataFrame(one_annotator)


# ---------------------------------------------------------------- skills

def skills_extraction(data, replicates):
    """Precision, recall and F1 of the skills returned by the model.

    Reference: the strings in the final labels of the gold standard. Both sides are
    harmonised with the evaluation version of the dictionary, and an item is a canonical
    skill or a leftover. Recall is also split into reference items that the dictionary knows
    and reference items outside it.
    """
    dictionary = dic_module.load(evaluation_version=True)
    reference = [harmonise.harmonised_set(s, dictionary) for s in data["skills_as_written"]]
    predicted = [harmonise.harmonised_set(s, dictionary) for s in data["model_skills"]]
    counts = np.zeros((len(data), 7))   # per ad: tp, fp, fn, tp inside, n inside, tp outside, n outside
    for i, (ref, pred) in enumerate(zip(reference, predicted)):
        outside = {item for item in ref if item.startswith("s:")}
        inside = ref - outside
        counts[i] = (len(ref & pred), len(pred - ref), len(ref - pred),
                     len(inside & pred), len(inside), len(outside & pred), len(outside))

    def measures(total):
        tp, fp, fn = total[0], total[1], total[2]
        return np.array([tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn), total[3] / total[4], total[5] / total[6]])

    point = measures(counts.sum(0))
    boot = np.array([measures(counts[indices].sum(0)) for indices in replicates])

    def ci(column):
        low, high = np.percentile(boot[:, column], [2.5, 97.5])
        return f"{low:.3f} to {high:.3f}"

    literal_items = sum(len([v for v in s.split("; ") if v]) for s in data["skills_as_written"])
    return pd.DataFrame([{
        "literal_strings_in_the_gold_standard": literal_items,
        "reference_items": int(counts[:, 0].sum() + counts[:, 2].sum()),
        "returned_items": int(counts[:, 0].sum() + counts[:, 1].sum()),
        "precision": round(point[0], 3), "precision_ci95": ci(0),
        "recall": round(point[1], 3), "recall_ci95": ci(1),
        "f1": round(point[2], 3), "f1_ci95": ci(2),
        "reference_items_in_dictionary": int(counts[:, 4].sum()),
        "recall_in_dictionary": round(point[3], 3), "recall_in_dictionary_ci95": ci(3),
        "reference_items_outside_dictionary": int(counts[:, 6].sum()),
        "recall_outside_dictionary": round(point[4], 3), "recall_outside_dictionary_ci95": ci(4),
    }])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=paths.RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")

    data = load()
    rng = np.random.default_rng(paths.SEED)
    stratum_code, strata, replicates = stratified_bootstrap(data, rng)   # first use of the generator: do not reorder

    def save(table, name, index=False):
        table.to_csv(args.out / name, index=index, encoding="utf-8")
        print(f"\n== {name}\n{table.to_string(index=index)}")

    gold_level = data["level"].values
    save(pd.DataFrame([
        accuracy_row("model against the gold standard", data["model_level"].values, gold_level, data, replicates, True),
        accuracy_row("provisional level of the keyword rules (stratum) against the gold standard",
                     data["stratum"].values, gold_level, data, replicates, True),
        accuracy_row("annotator 1 against annotator 2", data["level_2"].values, data["level_1"].values, data, replicates, False),
    ]), "level_accuracy.csv")

    confusion = pd.crosstab(data["level"], data["model_level"]).reindex(index=LEVELS, columns=LEVELS, fill_value=0)
    confusion.index.name, confusion.columns.name = "gold_standard", None
    save(confusion, "level_confusion.csv", index=True)

    save(by_annotator(data), "level_by_annotator.csv")

    table, checks, one_annotator = shares(data, strata, stratum_code, replicates, rng)
    save(table, "level_shares.csv")
    save(checks, "level_shares_checks.csv")
    save(one_annotator, "level_shares_one_annotator.csv")

    save(skills_extraction(data, replicates), "skills_extraction.csv")


if __name__ == "__main__":
    main()
