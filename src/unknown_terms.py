"""Second stage, step 1: the queue of terms that the dictionary does not know.

Paper Section 5.3. The model returns the skills as they are written in the ad. Each
returned string is harmonised with the production version of the dictionary
(``harmonise.scan``). A string in which no piece matches the dictionary is an UNKNOWN
term. Unknown terms are counted by the number of ads in which they occur, and those that
occur in at least ``--min-ads`` ads (10 in the paper) form the review queue.

No API is called: the script reads the model output on the census.

Inputs:
    data/census/model_output.jsonl   written by classify.py (shipped)
    data/census/ad_dates.csv         vacancy_id and published_at, for the month (shipped); used
                                     when data/census/ads.csv, which has the ad texts, is absent

Outputs:
    results/unknown_terms_by_term.csv   one row per unknown term: ads, ads per month
    results/unknown_terms_summary.csv   the counts reported in the paper
    data/queue/queue_terms.csv          id, term, ads (the queue; rewritten only with --write-queue)

Months: only August, September and October 2026 have continuous collection and a complete
month. Earlier months hold only the ads that survived until the collection began, and
November is incomplete. The comparison between August and October is descriptive.

Usage:  python src/unknown_terms.py [--model-output PATH] [--ads PATH] [--min-ads 10]
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import classify
import dictionary as dic_module
import harmonise
import paths

MONTHS = ["2026-08", "2026-09", "2026-10"]
FIRST_MONTH, LAST_MONTH = MONTHS[0], MONTHS[-1]
CONTEXT_WORDS = 14     # words kept on each side of a term in an excerpt for reviewers


def enter_and_leave(table, minimum=10):
    """Terms with at least ``minimum`` ads in the last month and none in the first, and the reverse."""
    enter = int(((table[LAST_MONTH] >= minimum) & (table[FIRST_MONTH] == 0)).sum())
    leave = int(((table[FIRST_MONTH] >= minimum) & (table[LAST_MONTH] == 0)).sum())
    return enter, leave


def rate_changes(table, ads_per_month, minimum=30):
    """Among terms with at least ``minimum`` ads in the first and last months together, how many
    change their rate per ad (two-proportion z test, Benjamini-Hochberg at 5%)."""
    from scipy.stats import norm

    tested = table[(table[FIRST_MONTH] + table[LAST_MONTH]) >= minimum].copy()
    n_first, n_last = ads_per_month[FIRST_MONTH], ads_per_month[LAST_MONTH]
    p_first, p_last = tested[FIRST_MONTH] / n_first, tested[LAST_MONTH] / n_last
    pooled = (tested[FIRST_MONTH] + tested[LAST_MONTH]) / (n_first + n_last)
    z = (p_last - p_first) / np.sqrt(pooled * (1 - pooled) * (1 / n_first + 1 / n_last))
    z = np.asarray(z, float)
    p_values = 2 * (1 - norm.cdf(np.abs(z)))
    order = np.argsort(p_values)
    thresholds = 0.05 * np.arange(1, len(p_values) + 1) / len(p_values)
    passed = p_values[order] <= thresholds
    n_significant = passed.nonzero()[0].max() + 1 if passed.any() else 0
    significant = np.zeros(len(p_values), bool)
    significant[order[:n_significant]] = True
    tested["rises"] = significant & (z > 0)
    tested["falls"] = significant & (z < 0)
    return len(tested), int(tested["rises"].sum()), int(tested["falls"].sum())


def excerpt(text, term):
    """Words around the first occurrence of ``term`` in ``text`` (for the reviewers' sheet).

    The term is a leftover, i.e. normalised text without function words, so the ad text is
    normalised word by word in the same way before the term is searched for.
    """
    words = re.findall(r"\S+", text)
    normalised = [" ".join(w for w in dic_module.normalise(word).split() if w not in harmonise.STOPWORDS)
                  for word in words]
    target = term.split()
    sequence = [(i, piece) for i, norm_word in enumerate(normalised) for piece in norm_word.split()]
    for start in range(len(sequence) - len(target) + 1):
        if [piece for _, piece in sequence[start:start + len(target)]] == target:
            first, last = sequence[start][0], sequence[start + len(target) - 1][0]
            return " ".join(words[max(0, first - CONTEXT_WORDS):last + CONTEXT_WORDS + 1])
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-output", type=Path, default=paths.CENSUS_MODEL)
    parser.add_argument("--ads", type=Path, default=paths.CENSUS_ADS)
    parser.add_argument("--min-ads", type=int, default=10, help="ads needed for a term to enter the queue")
    parser.add_argument("--out", type=Path, default=paths.RESULTS, help="folder for the two result tables")
    parser.add_argument("--write-queue", action="store_true", help="rewrite data/queue/queue_terms.csv")
    args = parser.parse_args()

    output = classify.read_model_output(args.model_output)
    if not args.ads.exists():
        # The ad texts of the census are not shipped; the publication dates are enough here.
        args.ads = paths.CENSUS_DATES
    dates = pd.read_csv(args.ads, dtype=str, usecols=["vacancy_id", "published_at"]).drop_duplicates("vacancy_id")
    dates["month"] = pd.to_datetime(dates["published_at"], errors="coerce", utc=True, format="mixed").dt.strftime("%Y-%m")
    output = output.merge(dates[["vacancy_id", "month"]], on="vacancy_id", how="left")
    dictionary = dic_module.load(evaluation_version=False)   # production version: this is what a live system would use

    ads_per_month = output["month"].value_counts().to_dict()
    ads_with_term = Counter()                        # unknown term -> number of ads
    ads_with_term_by_month = defaultdict(Counter)    # unknown term -> month -> ads
    ads_with_skill_by_month = defaultdict(Counter)   # known canonical skill -> month -> ads
    mentions = {"total": 0, "unknown": 0}
    ads = {"with_term": 0, "with_unknown": 0}
    by_month = defaultdict(lambda: {"with_term": 0, "with_unknown": 0, "mentions": 0, "unknown": 0})
    cache = {}    # many ads return exactly the same list of skills
    for skills, month in zip(output["skills"].fillna(""), output["month"]):
        if not skills:
            continue
        if skills not in cache:
            found, leftovers = harmonise.scan(skills, dictionary)
            cache[skills] = (found, leftovers, len(harmonise.spans(skills)))
        found, leftovers, n_mentions = cache[skills]
        mentions["total"] += n_mentions
        mentions["unknown"] += len(leftovers)
        ads["with_term"] += 1
        ads["with_unknown"] += bool(leftovers)
        month_counts = by_month[month]
        month_counts["with_term"] += 1
        month_counts["with_unknown"] += bool(leftovers)
        month_counts["mentions"] += n_mentions
        month_counts["unknown"] += len(leftovers)
        for term in leftovers:
            ads_with_term[term] += 1
            ads_with_term_by_month[term][month] += 1
        for canonical in found:
            ads_with_skill_by_month[canonical][month] += 1

    unknown = pd.DataFrame({"term": list(ads_with_term), "ads": list(ads_with_term.values())})
    unknown = unknown.sort_values("ads", ascending=False)
    known = pd.DataFrame({"term": list(ads_with_skill_by_month)})
    for month in MONTHS:
        unknown[month] = unknown["term"].map(lambda t, m=month: ads_with_term_by_month[t][m])
        known[month] = known["term"].map(lambda t, m=month: ads_with_skill_by_month[t][m])

    enter_unknown, leave_unknown = enter_and_leave(unknown)
    enter_known, leave_known = enter_and_leave(known)
    tested_unknown, rise_unknown, fall_unknown = rate_changes(unknown, ads_per_month)
    tested_known, rise_known, fall_known = rate_changes(known, ads_per_month)

    rows = [
        ("census ads with a valid answer", len(output)),
        ("ads in which the model returned at least one term", ads["with_term"]),
        ("terms returned (mentions)", mentions["total"]),
        ("mentions with no piece in the dictionary (%)", round(100 * mentions["unknown"] / mentions["total"], 1)),
        ("ads with a term in which some term is unknown (%)", round(100 * ads["with_unknown"] / ads["with_term"], 1)),
        ("distinct unknown terms", len(unknown)),
        ("unknown terms in one ad only", int((unknown["ads"] == 1).sum())),
        (f"unknown terms in {args.min_ads} ads or more (queue)", int((unknown["ads"] >= args.min_ads).sum())),
        ("unknown terms in 50 ads or more", int((unknown["ads"] >= 50).sum())),
    ]
    for month in MONTHS:
        counts = by_month[month]
        rows.append((f"{month}: ads", ads_per_month[month]))
        rows.append((f"{month}: unknown mentions (%)", round(100 * counts["unknown"] / counts["mentions"], 1)))
        rows.append((f"{month}: ads with an unknown term, per thousand ads",
                     round(1000 * counts["with_unknown"] / ads_per_month[month], 1)))
    rows += [
        ("unknown terms: 10+ ads in October and none in August (enter)", enter_unknown),
        ("unknown terms: 10+ ads in August and none in October (leave)", leave_unknown),
        ("dictionary skills: 10+ ads in October and none in August (enter)", enter_known),
        ("dictionary skills: 10+ ads in August and none in October (leave)", leave_known),
        ("unknown terms with 30+ ads in Aug+Oct: tested", tested_unknown),
        ("unknown terms: rate rises from August to October (BH 5%)", rise_unknown),
        ("unknown terms: rate falls from August to October (BH 5%)", fall_unknown),
        ("dictionary skills with 30+ ads in Aug+Oct: tested", tested_known),
        ("dictionary skills: rate rises (BH 5%)", rise_known),
        ("dictionary skills: rate falls (BH 5%)", fall_known),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    unknown.to_csv(args.out / "unknown_terms_by_term.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows, columns=["measure", "value"]).to_csv(args.out / "unknown_terms_summary.csv", index=False, encoding="utf-8")
    if args.write_queue:
        queue = unknown[unknown["ads"] >= args.min_ads].reset_index(drop=True)
        queue.insert(0, "id", [f"Q{n:03d}" for n in range(1, len(queue) + 1)])
        queue[["id", "term", "ads"]].to_csv(paths.DATA / "queue" / "queue_terms.csv", index=False, encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")
    for measure, value in rows:
        print(f"{value:>10}  {measure}")
    print("\n50 most frequent unknown terms:\n", ", ".join(f"{t} ({n})" for t, n in zip(unknown["term"].head(50), unknown["ads"].head(50))))


if __name__ == "__main__":
    main()
