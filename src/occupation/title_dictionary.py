"""Frozen dictionary: job-ad title -> occupation of the Brazilian classification (CBO 2002).

First step of the occupation coder (Section 4.4 of the paper). The title of the ad is
normalised by fixed rules and looked up in three layers, in this order; the first that
matches wins and nothing is random:
  1. dictionary entries (normalised title -> six-digit CBO code, or the marker GENERICO for
     titles that do not define the occupation without the description, such as "atendente"
     or "jovem aprendiz"). The entries were coded by LLM agents in rounds over the most
     frequent titles still uncovered; they are NOT human annotation. Each round is one
     versioned file, and a later file overrides an earlier one;
  2. official titles and synonyms of the CBO, without the synonyms that point to more than
     one four-digit family (the official list has misleading generic synonyms);
  3. prefix: the longest known entry that starts the title, in whole words.
Titles left without a code, and GENERICO titles, go to the bi-encoder (biencoder.py).

Normalisation: lower case, no accents, no parentheses; the title is cut at " - ", " | ",
" / ", commas, semicolons and colons; seniority, place, contract type and gender markers
are removed; the first word is put in the masculine form (vendedora -> vendedor), as the
CBO titles are written.

The census is split once, by a hash of the ad identifier, so that the coder is built and
measured on different ads:
  reserved      ads that are or were in any sample of human annotation; they never enter
                anything that builds the coder;
  test          20% of the others;
  construction  the remaining 80%; only these supply entries and training examples.
With ``only_construction`` (the default), entries whose title appears in no ad of the
construction part are dropped: the dictionary that is evaluated is the one that would be
built without the test ads and without the reserved ones.

Inputs (only the official conversion tables are shipped in the repository)
  --census     ads of the census (columns vacancy_id, title, description).
               Default: data/census/ads.csv. Not shipped.
  --reserved   identifiers of the reserved ads (column vacancy_id).
               Default: data/occupation/reserved_ids.csv.
  --entries    folder with the versioned entry files entries_v*.csv (columns title_norm, cbo).
               Default: data/occupation/title_dictionary/.
  --structure  folder with the official CBO 2002 structure files (see area_map.py).

Run from the repository root:
  python src/occupation/title_dictionary.py coverage
      coverage of the current version on the census
  python src/occupation/title_dictionary.py batch NUMBER SIZE
      writes batch NUMBER with the SIZE most frequent uncovered titles of the construction
      part, their frequency and an example description, to be coded in the next round
  python src/occupation/title_dictionary.py apply
      writes the per-ad table (default data/census/occupation_by_title.csv)
Does not call the model API.
"""
import argparse
import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import area_map  # noqa: E402

ENTRIES_DIR = area_map.OCCUPATION_DATA / "title_dictionary"
GENERIC_HEADS_FILE = "entries_v2_heads.csv"       # round that coded the one-word head nouns
RESERVED_IDS = area_map.OCCUPATION_DATA / "reserved_ids.csv"
PER_AD_OUTPUT = paths.DATA / "census" / "occupation_by_title.csv"

GENERIC = "GENERICO"            # marker: the title alone does not define the occupation
PARTITION_SEED = 20261117       # seed of the hash that splits the census
TEST_FRACTION = 0.20

# Layers returned by ``lookup``.
DICTIONARY = "dictionary"
OFFICIAL = "official_title"
PREFIX = "prefix"
NO_COVERAGE = "no_coverage"
EXACT_LAYERS = [DICTIONARY, OFFICIAL]

# Words that do not describe the occupation: seniority, contract type, place, shift, gender.
NOISE = (r"jr|junior|pleno|pl|senior|sr|i{1,3}|iv|v|trainee|temporari[oa]|efetiv[oa]|pcd|pcds|home office|"
         r"hibrido|remoto|presencial|urgente|vaga|vagas|imediat[oa]|inicio imediato|zona \w+|regiao \w+|clt|pj|"
         r"meio periodo|periodo integral|noturno|diurno|\d+x\d+|sp|rj|mg|pr|sc|rs|ba|pe|ce|go|df|es|"
         r"exclusiva para pcd|para pcd|com experiencia|sem experiencia|masculino|feminino|freelancer|freela|"
         r"intermitente|substitut[oa]|folguista|ferista|afastamento")

# Feminine endings of the first word and their masculine form. A plain final "a" is only
# changed when the masculine form exists in the official lexicon (see ``masculine``).
FEMININE_SUFFIXES = [(r"^(\w+)dora$", r"\1dor"), (r"^(\w+)eira$", r"\1eiro"), (r"^(\w+)ora$", r"\1or")]


def strip_accents(text):
    """Lower case without diacritics."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(char for char in text if not unicodedata.combining(char))


def clean(span):
    """Remove gender markers ("o/a", "/a"), non-letters and noise words from one span."""
    span = re.sub(r"\b(o|a)\s*/\s*(a|o)\b|/a\b|\bos/as\b", " ", span)
    span = re.sub(r"[^a-z ]", " ", span)
    span = re.sub(rf"\b({NOISE})\b", " ", span)
    return re.sub(r"\s+", " ", span).strip()


def title_spans(title):
    """All spans of the title, cleaned, in order; empty and one-letter spans are dropped."""
    text = strip_accents(title)
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text)
    spans = [clean(span) for span in re.split(r"\s[-–|]\s|\s/\s|,|;|:|\|", text)]
    return [span for span in spans if len(span) > 1]


def first_span(title):
    """The first cleaned span of the title ("" when nothing is left)."""
    spans = title_spans(title)
    return spans[0] if spans else ""


def masculine(span, words):
    """Put the first word of the span in the masculine form.

    ``words`` is the set of words of the official lexicon; "secretaria" becomes "secretario"
    only if "secretario" is a word the CBO uses.
    """
    if not span:
        return span
    first, *rest = span.split(" ")
    for pattern, replacement in FEMININE_SUFFIXES:
        if re.match(pattern, first):
            first = re.sub(pattern, replacement, first)
            return " ".join([first] + rest)
    if first.endswith("a") and first[:-1] + "o" in words:
        first = first[:-1] + "o"
    return " ".join([first] + rest)


def normalise_official(title):
    """Normalise an official title WITHOUT cutting qualifiers.

    "Auxiliar de serviços gerais - na confecção de roupas" stays whole, so that it does not
    become a generic synonym of "auxiliar de servicos gerais".
    """
    text = strip_accents(title)
    text = re.sub(r"[^a-z ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def require(path, what):
    """Stop with a clear message when an input that is not shipped is missing."""
    if not Path(path).exists():
        sys.exit(f"{what} not found: {path}\nThis input is not shipped in the repository; "
                 "see the module docstring and pass its location on the command line.")


def generic_heads(entries_dir=ENTRIES_DIR):
    """One-word head nouns coded as GENERICO ("analista", "operador", ...).

    They are read from the round that coded the head nouns, before later rounds override it.
    """
    path = Path(entries_dir) / GENERIC_HEADS_FILE
    if not path.exists():
        return set()
    heads = pd.read_csv(path, dtype=str)
    return set(heads[heads.cbo == GENERIC].title_norm)


def official_lexicon(structure_dir=area_map.STRUCTURE_DIR, entries_dir=ENTRIES_DIR):
    """Official titles and synonyms of the CBO as a dict normalised text -> six-digit code.

    Returns (lexicon, ambiguous), where ``ambiguous`` is the set of normalised texts removed
    because they point to more than one four-digit family.
    """
    rows = []
    for kind in ("Ocupacao", "Sinonimo"):
        table = area_map.read_structure(kind, structure_dir)
        rows += [(code.strip(), normalise_official(text), kind)
                 for code, text in zip(table.iloc[:, 0], table.iloc[:, 1])]
    lexicon = pd.DataFrame(rows, columns=["cbo", "norm", "kind"])
    lexicon = lexicon[lexicon.norm != ""]
    # Generic head words standing alone leave the official lexicon: as official synonyms they
    # point to unrelated occupations ("analista" -> psychoanalyst, "operador" -> cigarette maker).
    one_word = lexicon.norm.str.count(" ") == 0
    lexicon = lexicon[~(one_word & lexicon.norm.isin(generic_heads(entries_dir)))]
    families_per_text = lexicon.groupby("norm").cbo.agg(lambda codes: len({code[:4] for code in codes}))
    ambiguous = set(families_per_text[families_per_text > 1].index)
    lexicon = lexicon[~lexicon.norm.isin(ambiguous)]
    # Inside one family the official title ("Ocupacao") beats the synonym ("Sinonimo"); then
    # the lowest code wins.
    lexicon = lexicon.sort_values(["norm", "kind", "cbo"]).drop_duplicates("norm")
    return dict(zip(lexicon.norm, lexicon.cbo)), ambiguous


def load_entries(entries_dir=ENTRIES_DIR):
    """Dictionary entries of all versions as a dict normalised title -> code (or GENERICO).

    Files are read in alphabetical order and the last occurrence of a title wins, so a later
    round corrects an earlier one. Returns (entries, table with the source file of each entry).
    """
    files = sorted(Path(entries_dir).glob("entries_v*.csv"))
    if not files:
        return {}, pd.DataFrame()
    table = pd.concat([pd.read_csv(file, dtype=str).assign(file=file.name) for file in files]).fillna("")
    table["title_norm"] = table.title_norm.str.strip()
    table = table.drop_duplicates("title_norm", keep="last")
    return dict(zip(table.title_norm, table.cbo.str.strip())), table


def load_reserved(reserved_ids=RESERVED_IDS):
    """Identifiers of the ads that are or were in a sample of human annotation."""
    require(reserved_ids, "List of reserved ads")
    return frozenset(pd.read_csv(reserved_ids, dtype=str, usecols=["vacancy_id"]).vacancy_id.dropna())


def partition(vacancy_id, reserved):
    """Part of the census an ad belongs to: "reserved", "test" or "construction".

    The draw is a hash (sha256 of "seed:vacancy_id"), so it does not depend on the order of
    the file or on which ads exist: a new ad always falls in the same part.
    """
    vacancy_id = str(vacancy_id)
    if vacancy_id in reserved:
        return "reserved"
    digest = hashlib.sha256(f"{PARTITION_SEED}:{vacancy_id}".encode()).hexdigest()
    draw = int(digest[:8], 16) / 0xFFFFFFFF
    return "test" if draw < TEST_FRACTION else "construction"


def pick_span(title, entries, lexicon, words):
    """Normalised title used for the lookup.

    The first span of the title that is a known entry or official title wins; when none is
    known, the first span is kept ("Loja Centro - Vendedora" -> "vendedor").
    """
    candidates = [masculine(span, words) for span in title_spans(title)]
    for candidate in candidates:
        if candidate in entries or candidate in lexicon:
            return candidate
    return candidates[0] if candidates else ""


def load_census(census=paths.CENSUS_ADS, reserved_ids=RESERVED_IDS, structure_dir=area_map.STRUCTURE_DIR,
                entries_dir=ENTRIES_DIR, only_construction=True):
    """Census with the normalised title and the part of each ad.

    Returns (ads, lexicon, entries, ambiguous). ``ads`` has the columns vacancy_id, title,
    description, part and norm.
    """
    require(census, "Census of ads")
    lexicon, ambiguous = official_lexicon(structure_dir, entries_dir)
    words = {word for text in lexicon for word in text.split()}
    entries, _ = load_entries(entries_dir)
    reserved = load_reserved(reserved_ids)
    ads = pd.read_csv(census, usecols=["vacancy_id", "title", "description"], dtype=str).fillna("")
    ads["part"] = ads.vacancy_id.map(lambda vacancy_id: partition(vacancy_id, reserved))
    ads["norm"] = ads.title.map(lambda title: pick_span(title, entries, lexicon, words))
    if only_construction:
        supported = set(ads.loc[ads.part == "construction", "norm"])
        unsupported = {title for title in entries if title not in supported}
        if unsupported:
            entries = {title: code for title, code in entries.items() if title in supported}
            # The choice of span depends on the entries, so it is redone without the dropped ones.
            ads["norm"] = ads.title.map(lambda title: pick_span(title, entries, lexicon, words))
            print(f"entries with no ad in the construction part (dropped): {len(unsupported)}")
    return ads, lexicon, entries, ambiguous


def lookup(norm, lexicon, entries):
    """Code of a normalised title and the layer that supplied it.

    Returns (code, layer). The code is "" with layer NO_COVERAGE when nothing matches, and may
    be the marker GENERICO.
    """
    if norm in entries:
        return entries[norm], DICTIONARY
    if norm in lexicon:
        return lexicon[norm], OFFICIAL
    # Prefix layer: the longest known entry that starts the title, in whole words. One-word
    # GENERICO entries ("atendente") do not serve as prefix, because what follows defines them.
    words = norm.split()
    for length in range(len(words) - 1, 0, -1):
        prefix = " ".join(words[:length])
        if prefix in entries and not (entries[prefix] == GENERIC and length == 1):
            return entries[prefix], PREFIX
        if prefix in lexicon and length > 1:   # a one-word prefix only comes from the reviewed entries
            return lexicon[prefix], PREFIX
    return "", NO_COVERAGE


def code_ads(ads, lexicon, entries):
    """Add the columns ``cbo`` and ``layer`` (as returned by ``lookup``) to the ads."""
    result = ads.norm.map(lambda norm: lookup(norm, lexicon, entries))
    ads["cbo"] = result.str[0]
    ads["layer"] = result.str[1]
    return ads


def coverage(args):
    """Print the share of ads resolved by each layer, overall and by part of the census."""
    ads, lexicon, entries, ambiguous = load_census(args.census, args.reserved, args.structure, args.entries)
    ads = code_ads(ads, lexicon, entries)
    ads.loc[ads.cbo == GENERIC, "layer"] = "generic"
    with_code = [DICTIONARY, OFFICIAL, PREFIX]
    print(f"dictionary entries: {len(entries)} | official lexicon: {len(lexicon)} "
          f"(without {len(ambiguous)} ambiguous synonyms)")
    print(f"ads: {len(ads)} | distinct titles: {ads.norm.nunique()}")
    print((ads.layer.value_counts(normalize=True) * 100).round(1).to_string())
    print(f"\nwith a CBO code: {ads.layer.isin(with_code).mean():.1%} | "
          f"generic (needs the description): {(ads.layer == 'generic').mean():.1%}")
    for part, group in ads.groupby("part"):
        print(f"  part {part}: {len(group)} ads | exact {group.layer.isin(EXACT_LAYERS).mean():.1%} | "
              f"with code {group.layer.isin(with_code).mean():.1%} | "
              f"generic {(group.layer == 'generic').mean():.1%}")
    return ads


def batch(args):
    """Write the next batch of uncovered titles of the construction part, to be coded."""
    ads = coverage(args)
    uncovered = ads[ads.layer.isin([NO_COVERAGE, PREFIX]) & (ads.part == "construction")]
    counts = uncovered.norm.value_counts()
    counts = counts[counts.index != ""]
    target = counts.iloc[:args.size]
    # Example = the ad of the title with the longest description (avoids pages that only say
    # the vacancy is no longer available).
    examples = (uncovered.assign(_length=uncovered.description.str.len())
                .sort_values("_length", ascending=False).drop_duplicates("norm").set_index("norm"))
    out = pd.DataFrame({
        "title_norm": target.index,
        "ads": target.values,
        "example_title": examples.title.reindex(target.index).values,
        "example_description": (examples.description.reindex(target.index).str[:400]
                                .str.replace(r"\s+", " ", regex=True).values),
    })
    args.entries.mkdir(parents=True, exist_ok=True)
    path = args.entries / f"batch_{int(args.number):02d}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\nbatch {args.number}: {len(out)} titles, {target.sum()} ads "
          f"({target.sum() / len(ads):.1%} of the census) -> {path.name}")


def apply(args):
    """Write the frozen per-ad table: normalised title, code, layer, area and skill level."""
    ads = coverage(args)
    table = area_map.build_table(args.structure, args.official, args.ladder).set_index("cbo")
    table = table.rename(columns={"title": "occupation_title"})
    out = ads[["vacancy_id", "title", "norm", "cbo", "layer"]].rename(columns={"norm": "title_norm"})
    out = out.join(table[["occupation_title", "area", "skill_level"]], on="cbo")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"saved: {args.output}")


def add_input_arguments(parser):
    """Command-line options shared by the scripts that load the census and the dictionary."""
    parser.add_argument("--census", type=Path, default=paths.CENSUS_ADS,
                        help="ads of the census: vacancy_id, title, description (not shipped)")
    parser.add_argument("--reserved", type=Path, default=RESERVED_IDS,
                        help="CSV with the vacancy_id of the reserved ads")
    parser.add_argument("--entries", type=Path, default=ENTRIES_DIR,
                        help="folder with the entry files entries_v*.csv")
    parser.add_argument("--structure", type=Path, default=area_map.STRUCTURE_DIR,
                        help="folder with the official CBO 2002 structure files")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command")
    for name in ("coverage", "batch", "apply"):
        command = commands.add_parser(name)
        add_input_arguments(command)
        if name == "batch":
            command.add_argument("number", help="number of the batch (used in the file name)")
            command.add_argument("size", type=int, help="how many titles to write")
        if name == "apply":
            command.add_argument("--official", type=Path, default=area_map.OFFICIAL_TABLE)
            command.add_argument("--ladder", type=Path, default=area_map.LADDER)
            command.add_argument("--output", type=Path, default=PER_AD_OUTPUT)
    args = parser.parse_args()
    if args.command == "batch":
        batch(args)
    elif args.command == "apply":
        apply(args)
    elif args.command == "coverage":
        coverage(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
