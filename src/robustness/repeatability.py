"""Repeatability of the first stage: the same 300 census ads classified ten times on two days.

The model is called at temperature 0 with one inference provider pinned, but a hosted
model is still not guaranteed to answer identically twice. This test measures how much
the answer changes: the same ads are classified five times in a row on one day and five
times again on a later day (three days later in the paper), with the production prompt
and parameters.

For every pair of runs, three things are compared per ad: the level, the binary question
"is anything digital required?" and the harmonised set of skills (canonical skills plus
leftovers, see ``harmonise.py``; the production version of the dictionary is used, as on
the census). The share of ads whose answer differs is averaged over the pairs of runs of
the same day (10 pairs per day) and over the pairs of runs of different days (25 pairs).
The interval resamples ads (2,000 replicates, seed 20261213).

Backs paper Section 5.5 and Table S5: the level changes in 1.07% of the answers between
two runs of day 1, 1.27% of day 2 and 1.23% across days; digital yes/no in 0.93%, 0.93%
and 0.99%; the harmonised skill set in 5.77%, 5.33% and 5.51%.

Commands (run from the repository root):

    python src/robustness/repeatability.py run --day 1    # CALLS THE PAID MODEL API (1,500 calls)
    python src/robustness/repeatability.py run --day 2    # CALLS THE PAID MODEL API, on a later day
    python src/robustness/repeatability.py measure        # table from the saved answers (no API)

Inputs:
  ``run --day 1``  ``--census`` (census CSV: vacancy_id, title, company, description) and
                   ``--census-output`` (the JSONL written by ``classify.py`` on the census).
                   The ads are the first 300 answered without error in that file; since
                   ``classify.py`` processes the census in a fixed random order, they are
                   a random sample of it. Neither file is shipped.
  ``run --day 2``  the same census file and the answers of day 1, whose ads are reused.
  ``measure``      the two files of answers: ``vacancy_id`` and, for each run r = 0..4,
                   ``level_r`` and ``skills_r``.
Outputs: ``data/robustness/repeatability_day1.csv``, ``data/robustness/repeatability_day2.csv``
and ``results/repeatability.csv``.
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dictionary  # noqa: E402
import harmonise  # noqa: E402
import paths  # noqa: E402
from sampling import partition  # noqa: E402

N_ADS = 300
RUNS_PER_DAY = 5

ROBUSTNESS_DATA = paths.DATA / "robustness"
DEFAULT_DAY1 = ROBUSTNESS_DATA / "repeatability_day1.csv"
DEFAULT_DAY2 = ROBUSTNESS_DATA / "repeatability_day2.csv"
DEFAULT_TABLE = paths.RESULTS / "repeatability.csv"


# --------------------------------------------------------------------------- run (paid API)

def first_answered_ads(census_output, n):
    """Identifiers of the first ``n`` ads answered without error in the census run."""
    if not Path(census_output).exists():
        raise SystemExit(f"Model output on the census not found: {census_output}. It is not shipped; see the README.")
    identifiers = []
    with Path(census_output).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if not record["error"]:
                identifiers.append(str(record["vacancy_id"]))
            if len(identifiers) == n:
                break
    return identifiers


def load_ads(census_file, identifiers):
    """Rows of the census for the given ads, one per ad."""
    if not Path(census_file).exists():
        raise SystemExit(f"Census file not found: {census_file}. It is not shipped; see the README.")
    wanted = set(identifiers)
    chunks = pd.read_csv(census_file, dtype=str, low_memory=False, chunksize=20000,
                         usecols=["vacancy_id", "title", "company", "description"])
    ads = pd.concat(chunk[chunk["vacancy_id"].isin(wanted)] for chunk in chunks)
    return ads.fillna("").drop_duplicates("vacancy_id")


def run(arguments):
    """Classify the 300 ads five times in a row. THIS CALLS THE PAID MODEL API."""
    import classify

    if arguments.day == 1:
        identifiers = first_answered_ads(arguments.census_output, N_ADS)
        reserved = partition.reserved_from_arguments(arguments)
        if set(identifiers) & reserved:
            raise ValueError("a reserved ad is among the ads drawn for the test")
        ads = load_ads(arguments.census, identifiers)
        output_file = arguments.day1
    else:
        if not arguments.day1.exists():
            raise SystemExit(f"Answers of day 1 not found: {arguments.day1}. Run '--day 1' first.")
        day1 = pd.read_csv(arguments.day1, dtype=str, encoding="utf-8-sig")
        ads = load_ads(arguments.census, day1["vacancy_id"])
        # Same ads, in the order of the day-1 file.
        ads = day1[["vacancy_id"]].merge(ads, on="vacancy_id")
        output_file = arguments.day2
    if len(ads) != N_ADS:
        raise ValueError(f"expected {N_ADS} ads, found {len(ads)} in the census file")

    api = classify.client()

    def call_one(ad):
        return classify.call(api, ad)

    answers = ads[["vacancy_id"]].copy()
    for run_number in range(RUNS_PER_DAY):
        with ThreadPoolExecutor(8) as pool:
            results = pd.DataFrame(list(pool.map(call_one, list(ads.itertuples()))))
        answers[f"level_{run_number}"] = results["level"].values
        answers[f"skills_{run_number}"] = results["skills"].values
        print(f"run {run_number}: failures {(results['error'] != '').sum()}", flush=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    answers.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"saved: {output_file}")


# --------------------------------------------------------------------------- measure

def measure(arguments):
    """Share of answers that change between two runs, within each day and across days."""
    for file in (arguments.day1, arguments.day2):
        if not file.exists():
            raise SystemExit(f"Answers not found: {file}. They are written by the 'run' command.")
    day1 = pd.read_csv(arguments.day1, dtype=str, encoding="utf-8-sig").fillna("")
    day2 = pd.read_csv(arguments.day2, dtype=str, encoding="utf-8-sig").fillna("")
    both = day1.merge(day2, on="vacancy_id", suffixes=("_a", "_b"))
    runs = range(RUNS_PER_DAY)
    level_columns = [f"level_{r}_a" for r in runs] + [f"level_{r}_b" for r in runs]
    skill_columns = [f"skills_{r}_a" for r in runs] + [f"skills_{r}_b" for r in runs]
    # Only ads with the ten answers valid are compared (a failed call leaves the level empty).
    both = both[(both[level_columns] != "").all(axis=1)].reset_index(drop=True)
    n_ads = len(both)

    entries = dictionary.load(evaluation_version=False)
    levels = both[level_columns].values
    skill_sets = np.array([[frozenset(harmonise.harmonised_set(answer, entries)) for answer in row]
                           for row in both[skill_columns].values], dtype=object)
    n_runs = 2 * RUNS_PER_DAY
    pairs_by_comparison = {
        "same day, day 1": list(itertools.combinations(range(RUNS_PER_DAY), 2)),
        "same day, day 2": list(itertools.combinations(range(RUNS_PER_DAY, n_runs), 2)),
        "different days (day 1 x day 2)": [(i, j) for i in range(RUNS_PER_DAY) for j in range(RUNS_PER_DAY, n_runs)],
    }

    def level_differs(ad, i, j):
        return levels[ad, i] != levels[ad, j]

    def digital_differs(ad, i, j):
        return (levels[ad, i] != paths.NO_DIGITAL) != (levels[ad, j] != paths.NO_DIGITAL)

    def skills_differ(ad, i, j):
        return skill_sets[ad, i] != skill_sets[ad, j]

    measures = (("level: % of answers that change between two runs", level_differs),
                ("digital yes/no: % that changes", digital_differs),
                ("skills: % with a different harmonised set", skills_differ))

    # One matrix of resampled ad indices, shared by every measure.
    generator = np.random.default_rng(paths.SEED)
    resampled = generator.integers(0, n_ads, (paths.N_BOOTSTRAP, n_ads))
    rows = [("ads with 10 valid answers", n_ads, "")]
    for comparison, pairs in pairs_by_comparison.items():
        for measure_name, differs in measures:
            changed = np.array([[differs(ad, i, j) for i, j in pairs] for ad in range(n_ads)], float)
            per_ad = changed.mean(1)                       # share of the pairs of runs in which the ad changes
            replicates = per_ad[resampled].mean(1) * 100
            interval = f"{np.percentile(replicates, 2.5):.1f} to {np.percentile(replicates, 97.5):.1f}"
            rows.append((f"{comparison} | {measure_name}", round(per_ad.mean() * 100, 2), interval))

    level_frame = pd.DataFrame(levels)
    rows.append(("level: ads with any change over the 10 runs", int((level_frame.nunique(axis=1) > 1).sum()), ""))
    modal_day1 = pd.DataFrame(levels[:, :RUNS_PER_DAY]).mode(axis=1)[0]
    modal_day2 = pd.DataFrame(levels[:, RUNS_PER_DAY:]).mode(axis=1)[0]
    rows.append(("level: ads whose most frequent level differs between the days", int((modal_day1 != modal_day2).sum()), ""))
    digital_share = (levels != paths.NO_DIGITAL).mean(0) * 100
    day1_share, day2_share = digital_share[:RUNS_PER_DAY], digital_share[RUNS_PER_DAY:]
    rows.append(("% digital per run, day 1 (min to max)", f"{day1_share.min():.1f} to {day1_share.max():.1f}", ""))
    rows.append(("% digital per run, day 2 (min to max)", f"{day2_share.min():.1f} to {day2_share.max():.1f}", ""))

    table = pd.DataFrame(rows, columns=["measure", "value", "ci95"])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_colwidth", 110)
    print(table.to_string(index=False))
    print(f"saved: {arguments.output}")


# --------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Repeatability of the first stage (paper Section 5.5, Table S5).")
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("run", help="classify the 300 ads five times (CALLS THE PAID MODEL API)")
    sub.add_argument("--day", type=int, choices=(1, 2), required=True)
    sub.add_argument("--census", type=Path, default=paths.CENSUS_ADS, help="census CSV (not shipped)")
    sub.add_argument("--census-output", type=Path, default=paths.CENSUS_MODEL,
                     help="JSONL written by classify.py on the census (not shipped)")
    sub.add_argument("--day1", type=Path, default=DEFAULT_DAY1)
    sub.add_argument("--day2", type=Path, default=DEFAULT_DAY2)
    partition.add_arguments(sub)
    sub.set_defaults(run=run)

    sub = commands.add_parser("measure", help="table from the saved answers (no API)")
    sub.add_argument("--day1", type=Path, default=DEFAULT_DAY1)
    sub.add_argument("--day2", type=Path, default=DEFAULT_DAY2)
    sub.add_argument("--output", type=Path, default=DEFAULT_TABLE)
    sub.set_defaults(run=measure)

    arguments = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    arguments.run(arguments)


if __name__ == "__main__":
    main()
