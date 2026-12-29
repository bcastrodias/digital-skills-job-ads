"""Fixed table: official occupation code (CBO 2002) -> occupational area, skill level, IT function.

The occupation coder returns a six-digit code of the Brazilian Classification of Occupations
(CBO 2002). Everything the monitor reports about occupations is derived from that code by the
rules written in this file. No model is involved, so the table can be audited line by line.
Backs Section 4.4 of the paper (the coder) and Online Resource Table S4.

AREA (the nine areas of the annotation form). The longest CBO prefix listed in ``AREA`` wins:
six-digit occupation > four-digit family > three-digit subgroup > two-digit main subgroup >
one-digit major group. The area follows the FUNCTION of the job, not the sector of the firm.
The nine areas are an aggregation made for this project; they are not part of the CBO.

SKILL LEVEL (the four levels of the annotation form, which are the ISCO skill levels). The CBO
has no skill level and its first digit cannot stand in for one (CBO major group 9 is
maintenance and repair, not elementary occupations). The level therefore comes from the
official conversion table CBO 2002 - CBO 94 - ISCO-88 of the Ministry of Labour, in this order:
  1. the occupation itself in the official table;
  2. a prefix of four, three or two digits in the prefix table (``--ladder``), which lists a
     prefix only when the mapped occupations under it agree;
  3. the exceptions in ``ELEMENTARY_ISCO08``: occupations created after CBO 94 that are
     unambiguously elementary in ISCO-08;
  4. the fixed rules in ``LEVEL_RULE``.
From the ISCO-88 code: major group 1 or 2 -> "superior" (higher education); 3 -> "técnico"
(technical); 4 to 8 -> "básico" (basic); 9 -> "elementar" (elementary). The column
``level_source`` records which path was used. The last-resort rule by CBO major group never
returns "elementar".

IT FUNCTION: occupations whose function is information technology in the CBO itself (families
1236, 1425, 2122-2124, 3171-3172, 3722 and occupation 211220, data scientist). This does not
replace the IT question of the annotation form; it is what the coder is compared with.

Inputs
  --structure  folder with the official CBO 2002 structure files of the Ministry of Labour,
               under their original names ("CBO2002 - Ocupacao.csv", "CBO2002 - Familia.csv";
               separator ";", latin-1). Default: data/occupation/cbo2002_structure/.
  --official   data/occupation/cbo2002_cbo94_isco88_official.csv (shipped).
  --ladder     prefix -> ISCO-88 table (columns prefix, isco88), taken from the R package
               ocupacoesBR 0.8.2 (MIT licence). Default: data/occupation/cbo2002_prefix_isco88.csv.
Output
  --output     one line per six-digit occupation. Default: data/occupation/cbo2002_area_level.csv.

Run from the repository root:  python src/occupation/area_map.py
Does not call the model API.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

OCCUPATION_DATA = paths.DATA / "occupation"
STRUCTURE_DIR = OCCUPATION_DATA / "cbo2002_structure"
OFFICIAL_TABLE = OCCUPATION_DATA / "cbo2002_cbo94_isco88_official.csv"
LADDER = OCCUPATION_DATA / "cbo2002_prefix_isco88.csv"
OUTPUT = OCCUPATION_DATA / "cbo2002_area_level.csv"

# The nine occupational areas of the annotation form (values stay in Portuguese).
HEALTH = "Saúde e cuidado"                                          # Health and care
LEGAL = "Jurídico e social"                                         # Legal and social
EDUCATION = "Educação"                                              # Education
SCIENCE = "Ciência, engenharia e tecnologia"                        # Science, engineering and technology
BUSINESS = "Negócios, administração e finanças"                     # Business, administration and finance
COMMERCE = "Comércio, vendas e marketing"                           # Commerce, sales and marketing
SERVICES = "Serviços pessoais, alimentação, limpeza e segurança"    # Personal services, food, cleaning and security
INDUSTRY = "Indústria, construção, manutenção e transporte"         # Industry, construction, maintenance and transport
CULTURE = "Comunicação, cultura e artes"                            # Communication, culture and arts
AREAS = [HEALTH, LEGAL, EDUCATION, SCIENCE, BUSINESS, COMMERCE, SERVICES, INDUSTRY, CULTURE]

# Tenth option of the form, for ads whose occupation cannot be told from the text.
UNIDENTIFIABLE = "Ocupação não identificável"
# Label used in the evaluations when an instrument returns no usable code for an ad.
NO_AREA = "Outras"

AREA = {
    # Project decisions: logistics goes to Industry ... and transport. The whole family 4141
    # (storekeeper, stock clerk, checker, dispatcher, logistics assistant) follows it; the
    # logistics engineer (214945) stays in Science and engineering. Telemarketing (4223,
    # outbound and inbound) goes to Commerce.
    "4141": INDUSTRY, "4223": COMMERCE, "410240": INDUSTRY, "252715": INDUSTRY, "252720": INDUSTRY,
    # Major groups and main subgroups (general rule).
    "0": SERVICES, "11": BUSINESS, "12": BUSINESS, "13": SERVICES, "14": BUSINESS,
    "20": SCIENCE, "21": SCIENCE, "22": HEALTH, "23": EDUCATION, "24": LEGAL, "25": BUSINESS,
    "26": CULTURE, "27": SERVICES,
    "30": SCIENCE, "31": SCIENCE, "32": HEALTH, "33": EDUCATION, "34": INDUSTRY, "35": BUSINESS,
    "37": CULTURE, "39": INDUSTRY,
    "41": BUSINESS, "42": BUSINESS, "51": SERVICES, "52": COMMERCE,
    "6": INDUSTRY, "7": INDUSTRY, "8": INDUSTRY, "9": INDUSTRY,
    # Subgroups (three digits).
    "221": SCIENCE, "222": SCIENCE, "251": LEGAL, "253": COMMERCE, "263": LEGAL,
    "320": SCIENCE, "321": SCIENCE, "323": SCIENCE, "325": SCIENCE, "328": SCIENCE, "377": SERVICES,
    # Families (four digits): directors and managers by the area they direct.
    "1221": INDUSTRY, "1222": INDUSTRY, "1223": INDUSTRY, "1224": COMMERCE, "1225": SERVICES,
    "1226": INDUSTRY, "1233": COMMERCE,
    "1236": SCIENCE, "1237": SCIENCE, "1238": INDUSTRY, "1312": HEALTH, "1313": EDUCATION,
    "1411": INDUSTRY, "1412": INDUSTRY, "1413": INDUSTRY, "1414": COMMERCE, "1415": SERVICES,
    "1416": INDUSTRY, "1418": INDUSTRY,
    "1423": COMMERCE, "1425": SCIENCE, "1426": SCIENCE, "1427": INDUSTRY,
    # Researchers and experts by field of knowledge.
    "2033": HEALTH, "2035": LEGAL, "2041": LEGAL,
    "2241": EDUCATION,                 # physical education: as fitness instructors (ISCO-08 3423)
    "2392": EDUCATION, "2394": EDUCATION,
    "2533": BUSINESS, "2532": BUSINESS, "2534": CULTURE,
    # Administrative and commercial technicians.
    "3514": LEGAL,
    "3516": HEALTH,                    # occupational safety technician = occupational health inspectors (ISCO-08 3257)
    "3518": SERVICES, "3519": SERVICES, "3522": HEALTH, "3523": SCIENCE, "3524": CULTURE,
    "3541": COMMERCE, "3547": COMMERCE,
    "3714": SERVICES, "3722": SCIENCE,
    # Customer service and services.
    "5143": SERVICES, "514310": INDUSTRY, "514325": INDUSTRY,   # 5143 mixes cleaning and building maintenance
    "4211": COMMERCE,                  # cashiers (except bank): as shop cashiers (ISCO-88 5230)
    "5151": HEALTH, "5152": HEALTH, "5153": LEGAL, "5162": HEALTH, "5191": INDUSTRY,
}

# Prefixes of the occupations whose function is information technology.
IT_PREFIXES = ("1236", "1425", "2122", "2123", "2124", "3171", "3172", "3722", "211220")

# Occupations without a line in the official table (created after CBO 94) that are elementary
# in ISCO-08 (code on the right).
ELEMENTARY_ISCO08 = {
    "513505": "9412",  # food service assistant = kitchen helpers
    "519205": "9612",  # recyclable material collector = refuse sorters
    "519210": "9612",  # recyclable material sorter = refuse sorters
    "519930": "9412",  # washer of bottles, glass and other utensils
    "521125": "9334",  # shelf filler
    "992120": "9129",  # parts washer = other cleaning workers
    "992225": "9312",  # road conservation general assistant = civil engineering labourers
}

# First digit of the ISCO-88 code -> skill level. Digits 4 to 8 fall back to "básico".
ISCO_LEVEL = {"1": "superior", "2": "superior", "3": "técnico", "9": "elementar", "0": None}

# Rules for the occupations the official table does not reach (prefix -> level; longest wins).
LEVEL_RULE = {
    "0101": "superior", "0102": "superior", "0103": "básico",
    "020": "superior", "021": "básico", "030": "superior", "031": "básico",
    "1": "superior",                   # directors and managers: the form places them with higher education
    "2": "superior", "3": "técnico", "4": "básico", "5": "básico", "6": "básico", "7": "básico",
    "8": "básico", "9": "básico",      # CBO major group 9 is maintenance: never "elementar" by rule
}


def longest_prefix(code, mapping):
    """Value of the longest prefix of ``code`` (6, 4, 3, 2 or 1 digits) present in ``mapping``.

    Returns (value, prefix), or (None, None) when no prefix is listed.
    """
    for length in (6, 4, 3, 2, 1):
        if code[:length] in mapping:
            return mapping[code[:length]], code[:length]
    return None, None


def area_of(code):
    """Occupational area of a CBO code of four or six digits (None if no prefix applies)."""
    return longest_prefix(code, AREA)[0]


def is_it(code):
    """True when the CBO code is an information technology occupation."""
    return code.startswith(IT_PREFIXES)


def read_structure(name, structure_dir=STRUCTURE_DIR):
    """Read one official structure file of the CBO 2002 ("Ocupacao", "Sinonimo" or "Familia").

    The files are distributed by the Ministry of Labour with ";" as separator, in latin-1,
    with the code in the first column and the title in the second.
    """
    path = Path(structure_dir) / f"CBO2002 - {name}.csv"
    if not path.exists():
        sys.exit(f"Official CBO 2002 structure file not found: {path}\n"
                 "Download the structure files from the Ministry of Labour (CBO downloads page) "
                 "or pass their folder with --structure.")
    return pd.read_csv(path, sep=";", dtype=str, encoding="latin-1")


def load_occupations(structure_dir=STRUCTURE_DIR):
    """The 2,725 occupations with title, family, area and IT function (no skill level).

    Columns: cbo, title, family, family_title, area, area_prefix, it_occupation.
    The order of the lines is the order of the official occupation file.
    """
    occupations = read_structure("Ocupacao", structure_dir)
    occupations.columns = ["cbo", "title"]
    occupations["title"] = occupations.title.str.strip()
    families = read_structure("Familia", structure_dir)
    family_title = dict(zip(families.CODIGO, families.TITULO.str.strip()))

    rows = []
    for code, title in zip(occupations.cbo, occupations.title):
        area, area_prefix = longest_prefix(code, AREA)
        rows.append({"cbo": code, "title": title, "family": code[:4],
                     "family_title": family_title.get(code[:4], ""),
                     "area": area, "area_prefix": area_prefix, "it_occupation": is_it(code)})
    table = pd.DataFrame(rows)
    assert table.area.notna().all()
    return table


def load_isco88(official_table=OFFICIAL_TABLE, ladder=LADDER):
    """CBO prefix or six-digit code -> ISCO-88 code. The six-digit code has priority."""
    for path in (official_table, ladder):
        if not Path(path).exists():
            sys.exit(f"Conversion table not found: {path}")
    prefixes = pd.read_csv(ladder, dtype=str)
    isco = dict(zip(prefixes.prefix, prefixes.isco88))
    official = pd.read_csv(official_table, dtype=str)
    # The official table writes the code as "1111-05"; the structure files write "111105".
    isco.update(dict(zip(official.cbo2002.str.replace("-", "", regex=False), official.ciuo88)))
    return isco


def build_table(structure_dir=STRUCTURE_DIR, official_table=OFFICIAL_TABLE, ladder=LADDER):
    """Full table: ``load_occupations`` plus skill_level, isco88 and level_source."""
    table = load_occupations(structure_dir)
    isco = load_isco88(official_table, ladder)

    levels, codes, sources = [], [], []
    for code in table.cbo:
        isco88, isco_prefix = longest_prefix(code, isco)
        if code in ELEMENTARY_ISCO08 and isco_prefix != code:
            # No line of its own in the official table: the declared exception beats the prefix.
            isco88, isco_prefix = None, None
        level = ISCO_LEVEL.get(isco88[0], "básico") if isco88 else None
        if level:
            source = f"official table via ISCO-88 {isco88} (prefix {isco_prefix})"
        elif code in ELEMENTARY_ISCO08:
            level = "elementar"
            source = f"declared exception: ISCO-08 {ELEMENTARY_ISCO08[code]}"
        else:
            level, rule_prefix = longest_prefix(code, LEVEL_RULE)
            source = f"fixed rule (prefix {rule_prefix})"
        levels.append(level)
        codes.append(isco88 or "")
        sources.append(source)

    table["skill_level"] = levels
    table["isco88"] = codes
    table["level_source"] = sources
    assert table.skill_level.notna().all()
    return table[["cbo", "title", "family", "family_title", "area", "area_prefix", "skill_level",
                  "isco88", "level_source", "it_occupation"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--structure", type=Path, default=STRUCTURE_DIR)
    parser.add_argument("--official", type=Path, default=OFFICIAL_TABLE)
    parser.add_argument("--ladder", type=Path, default=LADDER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    table = build_table(args.structure, args.official, args.ladder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"{len(table)} occupations -> {args.output.name}\n")
    print(pd.crosstab(table.area, table.skill_level, margins=True).to_string())
    from_table = table.level_source.str.startswith("official table")
    own_line = table.level_source.str.extract(r"prefix (\w+)\)$")[0].str.len() == 6
    print("\nsource of the skill level:")
    print(f"  official table, the occupation itself:        {int((from_table & own_line).sum())}")
    print(f"  official table, by prefix (family/subgroup):  {int((from_table & ~own_line).sum())}")
    print(f"  declared exception (elementary in ISCO-08):   {int(table.level_source.str.startswith('declared').sum())}")
    print(f"  fixed rule:                                   {int(table.level_source.str.startswith('fixed').sum())}")
    print("IT occupations in the CBO:", int(table.it_occupation.sum()))


if __name__ == "__main__":
    main()
