"""Provisional level of every census ad, from keyword rules, used only to stratify the sample.

The gold standard needs a minimum number of ads in every level of the ladder, otherwise
the rare levels are left without a usable estimate. Stratifying requires a level for
every ad of the frame before anyone has annotated anything, so this module predicts one
from keywords in the title and the description, locally and at no cost.

The prediction does NOT have to be right. It only defines the strata: 100 ads are drawn
from each stratum and every estimate is corrected by the known selection probabilities
(the weights in ``data/gold/strata.md``). An error of the rules costs precision, not
bias, as long as the rules are fixed before the draw. For that reason the four keyword
lists below are frozen exactly as they were when the sample of 500 was drawn; they are
not the classifier of the system and must not be edited.

Rule: an ad receives the highest level whose keyword list matches its text (title and
description, lower case, accents removed); ads with no match receive the lowest level.
The frame keeps ads whose description has more than 200 characters and does not say
that the ad is no longer available.

Backs: paper Section 3.3. On the census of the paper the rules leave 370,719 valid ads
(194,987 / 24,142 / 101,552 / 39,800 / 10,238, from the lowest to the highest level). The
sampling frame of the gold standard is smaller, 370,504 ads (194,900 / 24,128 / 101,496 /
39,758 / 10,222), because the ads already used in two earlier pilot samples were removed
before the draw. Pass their identifiers with ``--exclude`` to print the sizes of the frame.

Inputs:  ``--census``   CSV of the census with the columns ``vacancy_id``, ``title`` and
         ``description`` (not shipped; default ``data/census/ads.csv``).
         ``--exclude``  optional CSV with a ``vacancy_id`` column: ads removed from the
         frame before the draw (not shipped). They stay in the output file and are only
         left out of the printed strata sizes.
Output:  ``--output``   CSV with ``vacancy_id`` and ``provisional_level`` for every valid
         ad (default ``data/census/provisional_strata.csv``); the strata sizes are printed.
Run:     ``python src/sampling/stratify.py --census data/census/ads.csv``
         (about an hour on the census of the paper; ``--table-only`` prints the sizes
         from an output file that already exists).
Paid model API: not used.
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

# The keyword lists are regular expressions over Portuguese text without accents. They
# are written over several lines, and every line already ends in "|" (see compile_rule).

# Development: building or maintaining software, data pipelines or infrastructure
# (programming languages, frameworks, databases, cloud, DevOps, testing, security, RPA).
DEVELOPMENT_KEYWORDS = r"""\bpython\b|\bjava\b(?!script)|\bjavascript\b|\btypescript\b|\bc#\b|\bc\+\+\b|\.net\b|\bphp\b|\bruby\b|\bgolang\b|
\bkotlin\b|\bswift\b|\bscala\b|\bdelphi\b|\bcobol\b|\babap\b|\breact\b|\bangular\b|\bvue\b|\bnode\.?js\b|\bdjango\b|
\blaravel\b|\bspring\b|\bflutter\b|desenvolvimento (web|mobile|de (sistemas|software|aplicac))|programacao|programador|
\bdesenvolvedor|\bdev(ops)?\b|\bfullstack\b|\bfull.?stack\b|\bback.?end\b|\bfront.?end\b|
\bsql\b|\bmysql\b|\bpostgres|\boracle\b|\bmongodb\b|\bsql server\b|banco de dados|modelagem de dados|\betl\b|
\bapis?\b|\brest\b|\bmicrosservic|\bdocker\b|\bkubernetes\b|\baws\b|\bazure\b|\bgcp\b|\bgit\b|\bgithub\b|\bci/?cd\b|
\blinux\b|\bterraform\b|engenharia de (dados|software)|cientista de dados|\bmachine learning\b|aprendizado de maquina|
\bdeep learning\b|rede(s)? neura|\btensorflow\b|\bpytorch\b|\bspark\b|\bhadoop\b|\bairflow\b|\bdbt\b|
testes (automatizados|unitarios)|\bselenium\b|\bcypress\b|\bqa\b|seguranca da informacao|\bpentest\b|\bsoc\b(?= seguranca)|
\brpa\b|\buipath\b|power automate|shell script|\bpowershell\b"""

# Specialised: a specialised technology is required, without building software (BI and
# dashboards, CAD/BIM/GIS, design and video tools, paid media and web analytics,
# industrial automation, networks and IT support, Brazilian tax and court systems, named
# ERP/CRM products, logistics systems and marketplaces).
SPECIALISED_KEYWORDS = r"""power ?bi|\btableau\b|\bqlik\b|looker( studio)?|\bdata ?studio\b|\bbi\b|dashboards?|power query|power pivot|\bvba\b|
\bautocad\b|\bautocad\b|\brevit\b|\bsolidworks\b|\bsketchup\b|\bpromob\b|\bbim\b|\bqgis\b|\bgis\b|\barcgis\b|\bcad\b|\bcnc\b|
\bphotoshop\b|\billustrator\b|\bindesign\b|corel ?draw|\bpremiere\b|after ?effects|\bcapcut\b|\bcanva\b|\bfigma\b|
edicao de (video|imagem)|design grafico|\bux\b|\bui\b|
meta ?ads|google ?ads|facebook ?ads|linkedin ?ads|tiktok ?ads|google analytics|tag manager|\bseo\b|\bsem\b(?= marketing)|
rd ?station|\bmailchimp\b|marketing digital|trafego pago|meta business|
\bclp\b|\bplc\b|\bihm\b|supervisorio|inversor(es)? de frequencia|\bscada\b|\bfanuc\b|\bsiemens\b|automacao industrial|
\bcftv\b|fibra optica|cabeamento estruturado|\bftth\b|\bolt\b|roteador|\bswitch\b|\bfirewall\b|suporte (tecnico|de ti|a usuarios)|
help ?desk|service ?desk|redes de computadores|
\bsped\b|\besocial\b|e-?social|\bdctf\b|dctfweb|\befd\b|\breinf\b|\bnf-?e\b|\bct-?e\b|\bmdf-?e\b|\bnfs-?e\b|\becd\b|\becf\b|
\bdirf\b|\bgia\b|\be-?cac\b|fgts digital|\bpje\b|\beproc\b|\bprojudi\b|\bsei\b(?= processo)|
\bsalesforce\b|\bhubspot\b|\bpipedrive\b|\btotvs\b|\bprotheus\b|\bdatasul\b|\bsankhya\b|\bomie\b|\bbling\b|\blinx\b|
\balterdata\b|\bquestor\b|\bsienge\b|\binvolves\b|\bconsinco\b|\bmicrosiga\b|\bfluig\b|\bsap\b|
\bwms\b|\btms\b|\bmrp\b|\bcmms\b|\bvtex\b|mercado ?livre|\bshopee\b|\bmagalu\b|\bifood\b|marketplace|
dominio (de|do|em) (sistema|erp|crm|excel avancado)|conhecimento essencial em|experiencia comprovada (em|no|na) (sistema|erp|crm)"""

# Office: office suite, spreadsheets and the use of systems in the daily routine.
OFFICE_KEYWORDS = r"""\bexcel\b|pacote office|\boffice\b|\bword\b|\bpowerpoint\b|power ?point|\boutlook\b|\bwindows\b|microsoft 365|
office 365|google (workspace|sheets|planilhas|docs|drive)|\bsharepoint\b|planilhas?|\berp\b|\bcrm\b|\bpdv\b|
informatica (basica|intermediaria|avancada)|nocoes de informatica|\bprocv\b|tabela dinamica|\bmacros?\b|\bdigitacao\b|
\bsistemas?\b|\bsoftwares?\b|\bportal\b|\bplataforma\b|\baplicativos?\b|\bdiscador\b|coletor de dados|
lancar (no|em|nos) sistema|registrar (no|em) sistema|consultar (no|em) sistema"""

# Computer literacy: basic digital communication and devices at work.
LITERACY_KEYWORDS = r"""\be-?mails?\b|\bwhatsapp\b|\bteams\b|\bzoom\b|google meet|\bmeet\b|\bskype\b|\bslack\b|\binternet\b|
reunioes? online|aulas? online|\bremoto\b(?= (atendimento|reuni))|redes sociais|\binstagram\b|\bfacebook\b|
\blinkedin\b|\btiktok\b|\byoutube\b|\bcelular\b|\bsmartphone\b|\btablet\b|\bcomputador\b"""

# Phrase with which the job board replaces the description of a withdrawn ad
# ("is no longer available").
EXPIRED_MARK = "não está mais disponível"
MIN_DESCRIPTION_LENGTH = 200


def compile_rule(keywords):
    """Compile one keyword list into a case-insensitive regular expression.

    The lists are broken over several lines and each line ALREADY ends in ``|``, so the
    lines are concatenated. Joining them with ``|`` would create an empty alternative,
    which matches every text; the final check guards against that.
    """
    raw = "".join(line.strip() for line in keywords.strip().split("\n"))
    raw = re.sub(r"\|{2,}", "|", raw).strip("|")
    rule = re.compile(raw, re.I)
    if rule.search(""):
        raise ValueError("the pattern matches the empty string")
    return rule


# Levels from the highest to the lowest, each with its rule. LEVELS[0] has no rule.
RULES = [
    (paths.LEVELS[4], compile_rule(DEVELOPMENT_KEYWORDS)),
    (paths.LEVELS[3], compile_rule(SPECIALISED_KEYWORDS)),
    (paths.LEVELS[2], compile_rule(OFFICE_KEYWORDS)),
    (paths.LEVELS[1], compile_rule(LITERACY_KEYWORDS)),
]


def strip_accents_lower(text):
    """Lower case and remove accents (the keyword lists are written without accents)."""
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def provisional_level(title, description):
    """Highest level whose keyword list matches the ad; the lowest level if none does."""
    text = strip_accents_lower(f"{title} {description}")
    for level, rule in RULES:
        if rule.search(text):
            return level
    return paths.NO_DIGITAL


def stratify_census(census_file, output_file):
    """Apply the rules to the whole census, in chunks, and write one row per valid ad."""
    total = 0
    first_chunk = True
    output_file.parent.mkdir(parents=True, exist_ok=True)
    chunks = pd.read_csv(census_file, dtype=str, encoding="utf-8-sig", low_memory=False, chunksize=40000,
                         usecols=["vacancy_id", "title", "description"])
    for chunk in chunks:
        chunk = chunk.fillna("")
        long_enough = chunk["description"].str.len() > MIN_DESCRIPTION_LENGTH
        expired = chunk["description"].str.contains(EXPIRED_MARK, case=False)
        chunk = chunk[long_enough & ~expired].copy()
        chunk["provisional_level"] = [provisional_level(title, description)
                                      for title, description in zip(chunk["title"], chunk["description"])]
        chunk[["vacancy_id", "provisional_level"]].to_csv(
            output_file, index=False, encoding="utf-8-sig",
            mode="w" if first_chunk else "a", header=first_chunk)
        first_chunk = False
        total += len(chunk)
        print(f"  {total:,} ads", flush=True)


def strata_sizes(output_file, exclude_file=None):
    """Number of ads per provisional level, without the ads excluded from the frame."""
    strata = pd.read_csv(output_file, dtype=str, encoding="utf-8-sig")
    if exclude_file is not None:
        if not Path(exclude_file).exists():
            raise SystemExit(f"File of excluded ads not found: {exclude_file}")
        excluded = set(pd.read_csv(exclude_file, dtype=str, usecols=["vacancy_id"], encoding="utf-8-sig")["vacancy_id"])
        strata = strata[~strata["vacancy_id"].isin(excluded)]
    sizes = strata["provisional_level"].value_counts().reindex(paths.LEVELS).fillna(0).astype(int)
    return sizes, len(strata)


def main():
    parser = argparse.ArgumentParser(description="Provisional level of each census ad, to stratify the sample.")
    parser.add_argument("--census", type=Path, default=paths.CENSUS_ADS,
                        help="CSV of the census with vacancy_id, title and description (not shipped)")
    parser.add_argument("--output", type=Path, default=paths.DATA / "census" / "provisional_strata.csv",
                        help="where to write vacancy_id and provisional_level")
    parser.add_argument("--exclude", type=Path, default=paths.DATA / "sampling" / "pilot_ids.csv",
                        help="CSV with the vacancy_id of ads removed from the frame before the draw (default: the pilot ads)")
    parser.add_argument("--table-only", action="store_true",
                        help="do not apply the rules; print the strata sizes from an existing output file")
    arguments = parser.parse_args()

    if arguments.table_only:
        if not arguments.output.exists():
            raise SystemExit(f"Output file not found: {arguments.output}. Run without --table-only first.")
    else:
        if not arguments.census.exists():
            raise SystemExit(f"Census file not found: {arguments.census}. It is not shipped; see the README.")
        stratify_census(arguments.census, arguments.output)
        print(f"\nsaved: {arguments.output}")

    sizes, total = strata_sizes(arguments.output, arguments.exclude)
    print(f"\nsampling frame: {total:,} ads")
    table = pd.DataFrame({"ads": sizes, "%": (sizes / total * 100).round(1)})
    print(table.to_string())


if __name__ == "__main__":
    main()
