"""Shared locations and constants for the LabourDrift code.

Every script in ``src/`` imports this module instead of building paths by hand, so the
repository can be cloned anywhere. Data that is too large for the repository (the census
of ads and the model output on it) is read from ``data/census/`` when present; each script
that needs it also accepts the file path on the command line.

Labels are kept in Brazilian Portuguese, exactly as the annotators and the model wrote
them. The constants below give the English meaning once, so the rest of the code can use
the Portuguese values without repeating the translation.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CONFIG = ROOT / "config"

# Gold standard (500 ads, two annotators per ad, blind adjudication).
GOLD = DATA / "gold" / "gold_standard_500.csv"        # labels, stratum and sampling weight
GOLD_ADS = DATA / "gold" / "gold_ads_500.csv"         # title, description, publication date
GOLD_MODEL = DATA / "gold" / "model_output_500.csv"   # first-stage output on the same ads

# Two-layer skill dictionary.
DICT_TERMS = DATA / "dictionary" / "terms.csv"                 # surface term -> canonical skill
DICT_GROUPS = DATA / "dictionary" / "canonical_groups.csv"     # canonical skill -> group
GROUP_DEFINITIONS = DATA / "dictionary" / "groups_v04.json"    # the 23 groups, with definitions

# Census. The ad texts (ads.csv) are not shipped; the model output and the dates are (see README).
CENSUS_ADS = DATA / "census" / "ads.csv"                       # vacancy_id, title, company, description, published_at
CENSUS_MODEL = DATA / "census" / "model_output.jsonl"          # one JSON line per ad, written by classify.py
CENSUS_DATES = DATA / "census" / "ad_dates.csv"                # vacancy_id, published_at (shipped)

CODEBOOK = ROOT / "codebook" / "codebook_pt.md"

# The five levels of the digital ladder, in increasing order of requirement.
LEVELS = [
    "Sem exigência digital",       # No digital requirement
    "Letramento computacional",    # Computer literacy
    "Escritório",                  # Office
    "Especializado",               # Specialised
    "Desenvolvimento",             # Development
]
NO_DIGITAL = LEVELS[0]

# Two pseudo-groups of the dictionary, next to the 23 real ones.
NOT_DIGITAL = "NAO_DIGITAL"   # the term was reviewed and is not a digital skill
DEPENDS = "DEPENDE"           # the term alone does not define the skill; context decides

SEED = 20261213               # seed of every resampling reported in the paper
N_BOOTSTRAP = 2000            # replicates of the stratified bootstrap
