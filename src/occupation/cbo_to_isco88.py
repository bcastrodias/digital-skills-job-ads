"""Convert the occupation codes of the census (CBO 2002) to the international ISCO-88.

Backs Section 4.4 of the paper and Online Resource Table S4: it shows how much of the
coder's output can be read in an international classification. The conversion uses the
official table CBO 2002 - CBO 94 - ISCO-88 (CIUO-88) of the Brazilian Ministry of Labour,
captured on 26 July 2026:
  1. by the six-digit occupation, when the official table has a line for it;
  2. otherwise by the four-digit family: the most frequent ISCO-88 code among the
     occupations of the family that are in the official table.
The census is the set of ads with an answer of the first-stage model. The code of an ad is
the one the coder kept (column ``cbo``) or, when it kept none, the nearest occupation of the
bi-encoder (column ``cbo_biencoder``).

Inputs
  --model-output  data/census/model_output.jsonl, one JSON line per ad with ``vacancy_id``
                  (written by classify.py; not shipped).
  --coder         output of the occupation coder on the census: vacancy_id, cbo,
                  cbo_biencoder. Default: data/census/coder_output.csv (not shipped).
  --official      data/occupation/cbo2002_cbo94_isco88_official.csv (shipped).
  --families      data/occupation/cbo2002_family_isco88.csv (shipped).
Output
  --output        table measure, value. Default: results/cbo_to_isco88.csv.

Run from the repository root:  python src/occupation/cbo_to_isco88.py
Does not call the model API.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

OCCUPATION_DATA = paths.DATA / "occupation"
OFFICIAL_TABLE = OCCUPATION_DATA / "cbo2002_cbo94_isco88_official.csv"
FAMILY_TABLE = OCCUPATION_DATA / "cbo2002_family_isco88.csv"
CODER_OUTPUT = paths.DATA / "census" / "coder_output.csv"
OUTPUT = paths.RESULTS / "cbo_to_isco88.csv"

ISCO88_MAJOR_GROUPS = {
    "1": "Legislators, senior officials and managers",
    "2": "Professionals",
    "3": "Technicians and associate professionals",
    "4": "Clerks",
    "5": "Service workers and shop and market sales workers",
    "6": "Skilled agricultural and fishery workers",
    "7": "Craft and related trades workers",
    "8": "Plant and machine operators and assemblers",
    "9": "Elementary occupations",
    "0": "Armed forces",
}


def require(path, what):
    """Stop with a clear message when an input is missing."""
    if not Path(path).exists():
        sys.exit(f"{what} not found: {path}\nSee the module docstring; pass its location on the command line.")


def census_ids(model_output):
    """Identifiers of the ads with a line in the first-stage output."""
    require(model_output, "First-stage model output")
    ids = set()
    with open(model_output, encoding="utf-8") as lines:
        for line in lines:
            ids.add(str(json.loads(line)["vacancy_id"]))
    return ids


def convert(coder, official_table=OFFICIAL_TABLE, family_table=FAMILY_TABLE):
    """Add the columns code, by_occupation, by_family and isco88 to the coder's output."""
    require(official_table, "Official conversion table")
    require(family_table, "Family conversion table")
    official = pd.read_csv(official_table, dtype=str)
    families = pd.read_csv(family_table, dtype=str)
    # The official table writes the code as "1111-05"; the coder writes "111105".
    isco_of_occupation = dict(zip(official.cbo2002.str.replace("-", "", regex=False), official.ciuo88))
    isco_of_family = dict(zip(families.familia, families.isco88))

    coder = coder.copy()
    coder["code"] = coder.cbo.where(coder.cbo != "", coder.cbo_biencoder).str.replace(r"\D", "", regex=True).str[:6]
    coder["by_occupation"] = coder.code.map(isco_of_occupation)
    coder["by_family"] = coder.code.str[:4].map(isco_of_family)
    coder["isco88"] = coder.by_occupation.fillna(coder.by_family)
    return coder


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-output", type=Path, default=paths.CENSUS_MODEL)
    parser.add_argument("--coder", type=Path, default=CODER_OUTPUT)
    parser.add_argument("--official", type=Path, default=OFFICIAL_TABLE)
    parser.add_argument("--families", type=Path, default=FAMILY_TABLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    ids = census_ids(args.model_output)
    require(args.coder, "Output of the occupation coder on the census")
    coder = pd.read_csv(args.coder, dtype=str, encoding="utf-8-sig", usecols=["vacancy_id", "cbo", "cbo_biencoder"])
    coder = coder.drop_duplicates("vacancy_id")
    coder = coder[coder.vacancy_id.isin(ids)].fillna("")
    coder = convert(coder, args.official, args.families)

    rows = [
        ("ads in the census", len(ids)),
        ("ads with a CBO code", len(coder)),
        ("distinct CBO occupations", coder.code.nunique()),
        ("% converted by the occupation", round(100 * coder.by_occupation.notna().mean(), 1)),
        ("% converted by the occupation or by the family", round(100 * coder.isco88.notna().mean(), 1)),
    ]
    shares = (100 * coder.isco88.dropna().str[0].value_counts(normalize=True)).round(1).sort_index()
    for group, share in shares.items():
        rows.append((f"% of the converted ads in ISCO-88 major group {group} ({ISCO88_MAJOR_GROUPS[group]})", share))
    table = pd.DataFrame(rows, columns=["measure", "value"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
