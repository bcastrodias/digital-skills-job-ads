"""Second stage, step 2: effect of one review round of the queue on the dictionary.

Paper Section 5.3 (Table 5). Each term of the queue (``data/queue/queue_terms.csv``, built
by ``unknown_terms.py``) receives a decision from a reviewer: ``accept`` with a canonical
skill and a group, or ``reject`` (the term is not a digital skill). Accepted terms enter the
dictionary; rejected terms enter it too, marked as not digital, so that they stop coming
back to the queue. The script measures what one round changes:

* on the census: the share of mentions returned by the model that still have no
  dictionary entry, and the share that gain a skill and a group;
* on the gold standard: precision, recall and F1 of the skills returned by the model,
  before and after, with a bootstrap interval for the difference.

The dictionary files are NOT modified: the updated version exists only in memory.

    RESULTS SIMULATED BY MODELS. The two sets of decisions shipped in
    ``data/queue/simulated/`` were produced by language models, not by people: reviewer 1
    saw each term with two excerpts of ads, reviewer 2 saw only the term and its count.
    To measure a human round, pass your own decision files with ``--decisions``.

A decision file is a CSV with the columns ``id, decision, canonical, group``.

Input: ``data/census/model_output.jsonl``, the model output on the census (shipped).
No API is called.

Usage:  python src/dictionary_update.py [--model-output PATH] [--decisions FILE ...]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import classify
import dictionary as dic_module
import harmonise
import paths

GROUPS = ["PRODB", "IT01", "IT02", "IT03", "IT04", "IT05", "IT06", "IT07", "IT08", "IT09", "IT10", "IT11", "IT12",
          "IT13", "IT14", "FISC", "MRKT", "CAD3D", "LOGOP", "AUTIND", "GENAI", "DSGNG", "DSGN", paths.DEPENDS]
BOOTSTRAP_SEED = 20261214
DEFAULT_DECISIONS = [paths.DATA / "queue" / "simulated" / "decisions_reviewer_1.csv",
                     paths.DATA / "queue" / "simulated" / "decisions_reviewer_2.csv"]


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    observed = (a == b).mean()
    expected = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (observed - expected) / (1 - expected)


def read_decisions(path, queue):
    decisions = pd.read_csv(path, dtype=str).fillna("")
    decisions = decisions.drop(columns=[c for c in ("term",) if c in decisions.columns])
    decisions = queue[["id", "term"]].merge(decisions, on="id", how="left").fillna("")
    decisions["decision"] = decisions["decision"].str.strip().str.lower()
    bad = decisions[~decisions["decision"].isin(["accept", "reject"])]
    assert bad.empty, f"{path.name}: every queue term needs 'accept' or 'reject' ({len(bad)} do not)"
    accepted = decisions[decisions["decision"] == "accept"]
    assert accepted["group"].isin(GROUPS).all(), f"{path.name}: unknown group in an accepted term"
    return decisions


def precision_recall_f1(counts):
    tp, fp, fn = counts[0], counts[1], counts[2]
    return np.array([tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)]) * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-output", type=Path, default=paths.CENSUS_MODEL)
    parser.add_argument("--decisions", type=Path, nargs="+", default=DEFAULT_DECISIONS)
    parser.add_argument("--out", type=Path, default=paths.RESULTS / "simulated")
    args = parser.parse_args()
    simulated = args.decisions == DEFAULT_DECISIONS
    tag = " (SIMULATED BY MODELS)" if simulated else ""

    queue = pd.read_csv(paths.DATA / "queue" / "queue_terms.csv", dtype=str)
    reviewers = {f"reviewer {i}{tag}": read_decisions(path, queue) for i, path in enumerate(args.decisions, 1)}

    rows = [("terms in the queue (returned by the model in 10+ ads, outside the dictionary)", len(queue))]
    for name, decisions in reviewers.items():
        rows.append((f"{name}: accepted", int((decisions["decision"] == "accept").sum())))
    if len(reviewers) == 2:
        first, second = reviewers.values()
        both = (first["decision"] == "accept") & (second["decision"] == "accept")
        rows += [
            (f"same decision between the two reviewers{tag} (%)", round(100 * (first["decision"] == second["decision"]).mean(), 1)),
            (f"kappa between the two reviewers{tag}", round(kappa(first["decision"], second["decision"]), 2)),
            ("accepted by both", int(both.sum())),
            ("same group among those accepted by both (%)", round(100 * (first["group"][both] == second["group"][both]).mean(), 1)),
        ]

    # ---- effect on the census: mentions without a dictionary entry, before and after
    production = dic_module.load(evaluation_version=False)
    census = classify.read_model_output(args.model_output)
    mentions_of = defaultdict(int)     # unknown term -> mentions in the census
    total_mentions = 0
    for skills in census["skills"].fillna(""):
        if skills:
            total_mentions += len(harmonise.spans(skills))
            for leftover in harmonise.scan(skills, production)[1]:
                mentions_of[leftover] += 1
    unknown_mentions = sum(mentions_of.values())
    rows.append(("census: mentions without a dictionary entry, before the round (%)", round(100 * unknown_mentions / total_mentions, 1)))
    for name, decisions in reviewers.items():
        decided = sum(mentions_of[t] for t in decisions["term"])
        accepted = sum(mentions_of[t] for t in decisions[decisions["decision"] == "accept"]["term"])
        rows.append((f"census, {name}: mentions without a dictionary entry after the round (%)",
                     round(100 * (unknown_mentions - decided) / total_mentions, 1)))
        rows.append((f"census, {name}: mentions of accepted terms (% of all mentions)",
                     round(100 * accepted / total_mentions, 1)))
        rows.append((f"census, {name}: mentions of terms reviewed and rejected (% of all mentions)",
                     round(100 * (decided - accepted) / total_mentions, 1)))
        # Accepted terms coded as context-dependent gain no group: count the others apart.
        accepted_rows = decisions[decisions["decision"] == "accept"]
        in_group = sum(mentions_of[t] for t in accepted_rows[accepted_rows["group"] != paths.DEPENDS]["term"])
        rows.append((f"census, {name}: mentions that gain a skill in one of the groups (% of all mentions)",
                     round(100 * in_group / total_mentions, 1)))
        rows.append((f"census, {name}: mentions that gain a skill in one of the groups (% of unknown mentions)",
                     round(100 * in_group / unknown_mentions, 1)))
        # The subtraction above counts only the reviewed terms themselves. Applying the updated
        # dictionary to every stored string again also resolves longer expressions that contain
        # a reviewed term, so fewer mentions stay without an entry.
        updated = dict(production)
        for row in decisions.itertuples():
            if row.term not in updated:
                updated[row.term] = ((row.canonical or row.term, row.group) if row.decision == "accept"
                                     else ("rejected", paths.NOT_DIGITAL))
        still_unknown = sum(len(harmonise.scan(skills, updated)[1]) for skills in census["skills"].fillna("") if skills)
        rows.append((f"census, {name}: mentions without a dictionary entry after reapplying the dictionary (%)",
                     round(100 * still_unknown / total_mentions, 1)))

    # ---- effect on the gold standard: skills returned by the model, before and after
    before = dic_module.load(evaluation_version=True)
    gold = pd.read_csv(paths.GOLD, dtype=str).fillna("")
    model = pd.read_csv(paths.GOLD_MODEL, dtype=str).fillna("")
    reference = dict(zip(gold["vacancy_id"], gold["skills_as_written"]))
    returned = dict(zip(model["vacancy_id"], model["skills"]))
    ids = sorted(reference)

    def count(reference_dictionary, model_dictionary):
        """Per ad: true positives, false positives, false negatives.

        Rejected terms are added only to the dictionary applied to the model output: a
        rejection removes a term from what the model is counted as returning, and must not
        remove anything from the human reference.
        """
        counts = np.zeros((len(ids), 3))
        for i, vacancy_id in enumerate(ids):
            ref = harmonise.harmonised_set(reference[vacancy_id], reference_dictionary)
            pred = harmonise.harmonised_set(returned.get(vacancy_id, ""), model_dictionary)
            counts[i] = len(ref & pred), len(pred - ref), len(ref - pred)
        return counts

    counts_before = count(before, before)
    for name, decisions in reviewers.items():
        accepted = {r.term: (r.canonical or r.term, r.group)
                    for r in decisions[decisions["decision"] == "accept"].itertuples() if r.term not in before}
        rejected = {t: ("rejected", paths.NOT_DIGITAL)
                    for t in decisions[decisions["decision"] == "reject"]["term"] if t not in before}
        counts_after = count(before | accepted, before | accepted | rejected)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        differences = [precision_recall_f1(counts_after[j].sum(0)) - precision_recall_f1(counts_before[j].sum(0))
                       for j in rng.integers(0, len(ids), (2000, len(ids)))]
        low, high = np.quantile(differences, [.025, .975], axis=0)
        point_before, point_after = precision_recall_f1(counts_before.sum(0)), precision_recall_f1(counts_after.sum(0))
        for i, measure in enumerate(("precision", "recall", "F1")):
            rows.append((f"gold standard, {name}: {measure} before -> after",
                         f"{point_before[i]:.1f} -> {point_after[i]:.1f}; difference "
                         f"{point_after[i] - point_before[i]:.1f} ({low[i]:.1f} to {high[i]:.1f})"))

    table = pd.DataFrame(rows, columns=["measure", "value"])
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "dictionary_update_round.csv", index=False, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    if simulated:
        print("RESULTS SIMULATED BY MODELS: the reviewers of this round are language models, not people.\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
