"""Withheld-technology test: what happens when a technology arrives that the system has never seen?

An LLM cannot be made to forget a technology, so the test is run with the small context
tagger of ``context_tagger.py``, whose training data can be filtered. A whole technology
is removed from everything the tagger and the dictionary know:

* from the dictionary, which then finds none of its terms, by construction (0%);
* from both training stages of the tagger: every training segment whose text contains a
  term of the technology, labelled or not, is discarded.

Then the test measures how many mentions of the withheld technology the "blind" tagger
still marks from context alone, next to the tagger that saw everything, and (for
generative AI) how much is recovered after the unknown terms it marks pass through the
review queue.

RESULTS SIMULATED BY MODELS. The reference mentions are skills returned by an earlier
LLM extraction of the same ads, not human annotation, and the review-queue decisions
(the six accepted terms) were made by language models, not by people. One further limit:
the base checkpoint of the tagger was pre-trained on web text up to 2020, so removing a
technology from the fine-tuning data does not remove it from the pre-training; and the
technologies were chosen by the authors of the test.

Backs paper Section 5.3 and Table S3:

* generative AI, full cycle (``queue`` then ``cycle-measure``): the blind tagger marks
  79.7% (77.3 to 82.1) of 1,142 mentions in 782 ads of September and October 2026, and
  96.1% (94.8 to 97.3) once six terms accepted from the queue of August are searched in
  the text; none of 2,000 control ads without generative AI contains an accepted term.
* hidden groups (``hidden-groups``): programming languages 92.5% without the group
  against 91.5% with it (106 mentions); Brazilian management and tax systems 55.7%
  (51.6 to 59.9) against 75.7% (1,220 mentions); generative AI 80.5% against 97.5%
  (118 mentions, test part).

Commands (run from the repository root):

    python src/robustness/withheld_technology.py train GENAI          # trains; hours on a CPU
    python src/robustness/withheld_technology.py hidden-groups        # Table S3, three groups
    python src/robustness/withheld_technology.py queue --n-ads N      # queue of the blind tagger
    python src/robustness/withheld_technology.py cycle-measure        # before and after the queue (GPU)
    python src/robustness/withheld_technology.py cycle-table          # table from saved predictions

Inputs (none is shipped; pass the paths on the command line):
  ``--census``       census CSV: vacancy_id, title, company, description, published_at.
  ``--mentions``     earlier LLM extraction used as silver labels and as reference in
                     ``hidden-groups`` (see ``context_tagger.py``).
  ``--annotations``  stage-2 training ads (see ``context_tagger.py``); ``train`` only.
  ``--reference``    CSV with ``vacancy_id`` and ``skills``: skills returned for census
                     ads by an earlier LLM run with the codebook prompt; reference of
                     ``cycle-measure``.
  ``--accepted``     text file, one normalised term per line: the queue terms accepted
                     by the (simulated) review.
  ``--models``       folder with the trained taggers (default ``models/``).
  ``--reserved`` / ``--extra-reserved``  ads that never enter (``sampling/partition.py``).
Outputs: ``results/simulated/withheld_technology_groups.csv``,
``results/simulated/withheld_technology_cycle.csv`` and, under ``data/robustness/``, the
queue and the per-mention predictions of the cycle.

Requires torch and transformers. Paid model API: not used.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dictionary  # noqa: E402
import harmonise  # noqa: E402
import paths  # noqa: E402
from robustness import context_tagger as tagger  # noqa: E402
from sampling import partition  # noqa: E402

SIMULATED = "RESULTS SIMULATED BY MODELS: the reference mentions and the queue decisions were produced by language models."

# The three withheld technologies. GENAI is a group of the dictionary. The other two cut
# across its groups, so they are defined by lists of canonical skills.
GROUPS = ("LING", "GENAI", "SISBR")

# LING: programming languages. C, R and Go are left out (single letters and "go" match
# ordinary text), as are SQL (the ladder has its own rule for it) and HTML/CSS (markup).
PROGRAMMING_LANGUAGES = {
    "ABAP", "ADVPL", "Apex (Salesforce)", "C#", "C/C++", "COBOL", "Delphi", "Java", "Kotlin", "MATLAB",
    "PHP", "PL/SQL", "Python", "REXX", "JCL", "Ruby", "Scala", "TL++", "VB.NET", "Visual Basic 6", "JavaScript",
    "TypeScript", "Dart", "Swift", "SAS", "VBA", "Bash"}

# SISBR: Brazilian systems. Every skill of the tax-and-accounting group (FISC) plus the
# national ERPs and management systems below.
BRAZILIAN_MANAGEMENT_SYSTEMS = {
    "TOTVS", "TOTVS Datasul", "TOTVS Protheus", "TOTVS RM", "TOTVS RM Labore", "Configurador de Tributos (Protheus)",
    "Fluig", "Senior", "Sankhya", "Winthor", "Linx", "Omie", "Bling", "Conta Azul", "Tiny ERP", "VHSYS", "eGestor",
    "GestãoClick", "Nasajon", "Mega ERP", "MXM", "CIGAM", "Benner", "Consinco", "Sienge", "UAU", "Tasy", "MV",
    "Gupy", "Sólides", "Ahgora", "PontoMais", "Secullum", "RD Station CRM", "Ploomes", "PipeRun", "Agendor",
    "Superlógica", "Projuris", "Astrea", "Kenlo", "Feegow", "Clinicorp", "Simples Dental", "Trinks", "Datamace",
    "Metadados", "Apdata", "Rodopar", "Bimer", "Syonet", "Syonet CRM", "Teknisa", "Degust", "Nibo", "Asaas",
    "Mercos", "Feedz", "Kenoby", "Pacto", "Avec", "Betha", "Volpe", "Quiver", "Nomus", "WK Radar", "Millennium",
    "Systêxtil", "Sisplan", "Construmanager", "Mobuss", "Vobi", "Zenvia", "Blip", "Movidesk", "Digisac",
    "Omnichat", "Opa Suite", "Talismã", "Fórmula Certa", "Procfit", "Imoview", "SOC (sistema)", "Unico People",
    "Selecty", "Nexti", "Engeman", "Neovero", "ZEEV", "Exact Sales", "Ramper", "Moskit", "Nectar CRM", "CV CRM",
    "Construpoint", "Bluesoft", "Conexos", "Telecontrol", "SIGGA", "Projedata", "Revenda Mais", "NBS", "EMSYS",
    "Rech", "Athenas", "Futura", "Dacta", "Captor", "Gestta", "G-Click", "Informakon", "Mercantis", "Promad",
    "ADVBOX", "EasyJur", "Autojur", "CPJ", "Legal Manager", "Atende Direito", "Clint", "Belle", "Auvo", "Slim"}

MODELS = paths.ROOT / "models"
ROBUSTNESS_DATA = paths.DATA / "robustness"
DEFAULT_REFERENCE = paths.DATA / "census" / "earlier_llm_skills.csv"
DEFAULT_ACCEPTED = ROBUSTNESS_DATA / "withheld_genai_accepted_terms.txt"
DEFAULT_QUEUE = ROBUSTNESS_DATA / "withheld_genai_queue.csv"
DEFAULT_PREDICTIONS = ROBUSTNESS_DATA / "withheld_genai_mentions.csv"
DEFAULT_CONTROLS = ROBUSTNESS_DATA / "withheld_genai_controls.csv"
GROUPS_TABLE = paths.RESULTS / "simulated" / "withheld_technology_groups.csv"
CYCLE_TABLE = paths.RESULTS / "simulated" / "withheld_technology_cycle.csv"

QUEUE_MONTH = "2026-08"                    # the queue is built from ads published in this month
MEASURE_MONTHS = ("2026-09", "2026-10")    # and the recovery is measured on the two following months
QUEUE_SAMPLE_SEED = 20261214
MEASURE_SAMPLE_SEED = 1
MAX_ADS_WITH_MENTION = 800
CONTROL_ADS = 2000


def full_tagger_folder(models):
    return models / "context_tagger"


def stage1_folder(models, group):
    return models / f"context_tagger_stage1_without_{group}"


def blind_tagger_folder(models, group):
    return models / f"context_tagger_without_{group}"


def group_terms(group, entries):
    """Dictionary terms (normalised) that belong to the withheld technology."""
    def belongs(canonical, dictionary_group):
        canonical_parts = canonical.split("|")
        group_parts = dictionary_group.split("|")
        if group == "LING":
            return any(part in PROGRAMMING_LANGUAGES for part in canonical_parts)
        if group == "SISBR":
            return "FISC" in group_parts or any(part in BRAZILIAN_MANAGEMENT_SYSTEMS for part in canonical_parts)
        return group in group_parts

    return {term for term, (canonical, dictionary_group) in entries.items() if belongs(canonical, dictionary_group)}


# --------------------------------------------------------------------------- train

def train(arguments):
    """Train the two stages of the tagger without the segments that contain a term of the group."""
    entries = dictionary.load(evaluation_version=True)
    reserved = partition.reserved_from_arguments(arguments)
    withheld = group_terms(arguments.group, entries)
    print(f"withheld group: {arguments.group} ({len(withheld)} dictionary terms)", flush=True)
    tagger.train(entries, arguments.mentions, arguments.census, arguments.annotations, reserved,
                 stage1_folder(arguments.models, arguments.group), blind_tagger_folder(arguments.models, arguments.group),
                 withheld_terms=frozenset(withheld))


# --------------------------------------------------------------------------- hidden groups (Table S3)

def group_evaluation_data(group, entries, arguments, reserved):
    """Test ads that mention the group, with every digital or unknown reference mention in them."""
    withheld = group_terms(group, entries)
    mentions = tagger.load_mentions(arguments.mentions, reserved, [partition.TEST]).copy()
    mentions["group"] = mentions["term_norm"].map(lambda term: entries.get(term, ("", ""))[1])
    mentions = mentions[mentions["group"].map(tagger.digital_or_unknown)]
    identifiers = set(mentions[mentions["term_norm"].isin(withheld)]["vacancy_id"])
    mentions = mentions[mentions["vacancy_id"].isin(identifiers)]
    ads = tagger.load_ads(arguments.census, identifiers)
    texts = {ad.vacancy_id: f"{ad.title} . {ad.description}" for ad in ads.itertuples()}
    mentions = mentions[mentions["vacancy_id"].isin(texts)].reset_index(drop=True)
    of_group = mentions["term_norm"].isin(withheld).values
    return mentions, texts, of_group


def hidden_groups(arguments):
    """Share of the mentions of each withheld group that the tagger marks, with and without the group.

    "Other mentions" are the digital mentions of other technologies in the same ads; they
    show whether the blind tagger stays as good on everything else. The interval resamples
    ads (2,000 replicates).
    """
    entries = dictionary.load(evaluation_version=True)
    reserved = partition.reserved_from_arguments(arguments)
    rows = []
    for group in arguments.groups:
        tagger.set_seeds()
        mentions, texts, of_group = group_evaluation_data(group, entries, arguments, reserved)
        for name, folder in (("saw the group", full_tagger_folder(arguments.models)),
                             ("without the group", blind_tagger_folder(arguments.models, group))):
            model, tokenizer = tagger.load_tagger(folder)
            marked = {vacancy_id: set(tagger.tagged_spans(text, model, tokenizer)) for vacancy_id, text in texts.items()}
            found = np.array([any(tagger.match(mention.term_norm, span) for span in marked[mention.vacancy_id])
                              for mention in mentions.itertuples()])
            scored = mentions.assign(found=found, of_group=of_group)
            per_ad = [ad[["found", "of_group"]].values.astype(float) for _, ad in scored.groupby("vacancy_id")]
            generator = np.random.default_rng(1)
            replicates = []
            for _ in range(2000):
                sample = np.concatenate([per_ad[i] for i in generator.integers(0, len(per_ad), len(per_ad))])
                replicates.append((sample[sample[:, 1] == 1, 0].mean(), sample[sample[:, 1] == 0, 0].mean()))
            replicates = np.array(replicates) * 100

            def interval(column):
                low = np.nanquantile(replicates[:, column], .025)
                high = np.nanquantile(replicates[:, column], .975)
                return f"{low:.1f} to {high:.1f}"

            rows.append({"group": group, "tagger": name, "ads": len(texts),
                         "group_mentions": int(of_group.sum()),
                         "group_found_pct": round(float(found[of_group].mean()) * 100, 1), "group_ci95": interval(0),
                         "other_mentions": int((~of_group).sum()),
                         "other_found_pct": round(float(found[~of_group].mean()) * 100, 1), "other_ci95": interval(1)})
            print(rows[-1], flush=True)
            if name == "without the group":
                by_term = scored[scored["of_group"]].groupby("term_norm")["found"].agg(["size", "mean"])
                by_term = by_term.query("size >= 5").sort_values("size", ascending=False).round(2).head(15)
                print("  by term (5+ mentions):", by_term.to_dict("index"), flush=True)
    table = pd.DataFrame(rows)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output, index=False, encoding="utf-8-sig")
    print()
    print(SIMULATED)
    print(table.to_string(index=False))
    print(f"saved: {arguments.output}")


# --------------------------------------------------------------------------- generative AI, full cycle

def ad_text(ad):
    return f"{ad.title} . {ad.description}"


def census_of_months(census_file, months, reserved):
    """Valid census ads published in the given months ("YYYY-MM"), outside the reserved set."""
    tagger.require(census_file, "Census file")
    chunks = pd.read_csv(census_file, dtype=str, chunksize=50000,
                         usecols=["vacancy_id", "title", "company", "description", "published_at"])
    census = pd.concat(chunks).fillna("").drop_duplicates("vacancy_id")
    in_months = census["published_at"].str[:7].str.replace("/", "-").isin(months)
    long_enough = census["description"].str.len() > 200
    expired = census["description"].str.contains(tagger.EXPIRED_MARK, case=False)
    census = census[in_months & long_enough & ~expired]
    return census[partition.mark(census, reserved) != partition.RESERVED]


def genai_setup():
    """Terms of generative AI in the dictionary and the dictionary without them."""
    entries = dictionary.load(evaluation_version=True)
    genai_terms = {term for term, (_, group) in entries.items() if "GENAI" in group.split("|")}
    blind_dictionary = {term: value for term, value in entries.items() if term not in genai_terms}
    return genai_terms, blind_dictionary


def queue(arguments):
    """Review queue of the blind system on a random sample of ads of one month.

    A span marked by the blind tagger enters the queue when the dictionary without
    generative AI does not know it: it is not an entry, the scan finds no canonical skill
    in it and leaves a leftover. The queue counts ads per term and keeps the title of the
    first ad as an example. The column ``was_genai_in_dictionary`` is hidden knowledge,
    kept only to read the result; a reviewer would not see it.
    """
    genai_terms, blind_dictionary = genai_setup()
    reserved = partition.reserved_from_arguments(arguments)
    sample = census_of_months(arguments.census, [arguments.month], reserved).sample(
        arguments.n_ads, random_state=QUEUE_SAMPLE_SEED)
    model, tokenizer = tagger.load_tagger(blind_tagger_folder(arguments.models, "GENAI"),
                                          gpu_half_precision=not arguments.cpu)
    counts, example = Counter(), {}
    started = time.time()
    for ad in sample.itertuples():
        for span in {dictionary.normalise(s) for s in tagger.tagged_spans(ad_text(ad), model, tokenizer)}:
            if not span or span in blind_dictionary:
                continue
            canonical_found, leftovers = harmonise.scan(span, blind_dictionary)
            if not canonical_found and leftovers:
                counts[span] += 1
                example.setdefault(span, ad.title)
    table = pd.DataFrame([(term, n, example[term], term in genai_terms) for term, n in counts.most_common()],
                         columns=["term", "ads", "example", "was_genai_in_dictionary"])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output, index=False, encoding="utf-8-sig")
    print(f"{arguments.n_ads} ads in {round(time.time() - started)} s | terms in the queue {len(table)} | "
          f"in 2+ ads {(table['ads'] >= 2).sum()} | in 5+ ads {(table['ads'] >= 5).sum()}")
    print(f"saved: {arguments.output}")


def read_accepted(file):
    tagger.require(file, "File of accepted queue terms")
    return [line.strip() for line in Path(file).read_text(encoding="utf-8").splitlines() if line.strip()]


def cycle_measure(arguments):
    """Recovery of generative-AI mentions before and after the queue, on later months.

    Reference: ads of the two following months in which the earlier LLM run returned a
    term that contains a generative-AI term of the dictionary. ``before`` = the blind
    tagger marks a span that matches the mention. ``after`` = that, or an accepted queue
    term found in the ad text explains the mention. Controls: random ads of the same
    months without generative AI in the reference; an accepted term found in one of them
    would be a false alarm.
    """
    genai_terms, _ = genai_setup()
    reserved = partition.reserved_from_arguments(arguments)
    accepted = read_accepted(arguments.accepted)
    tagger.require(arguments.reference, "Reference file")
    reference = pd.read_csv(arguments.reference, dtype=str, usecols=["vacancy_id", "skills"]).fillna("")

    def genai_mentions(skills):
        normalised = (dictionary.normalise(part) for part in skills.split(";"))
        return [term for term in normalised if term and any(f" {g} " in f" {term} " for g in genai_terms)]

    census = census_of_months(arguments.census, list(MEASURE_MONTHS), reserved).merge(reference, on="vacancy_id")
    census["reference"] = census["skills"].map(genai_mentions)
    has_mention = census["reference"].map(len) > 0
    positives = census[has_mention]
    negatives = census[~has_mention]
    positives = positives.sample(min(MAX_ADS_WITH_MENTION, len(positives)), random_state=MEASURE_SAMPLE_SEED)
    negatives = negatives.sample(CONTROL_ADS, random_state=MEASURE_SAMPLE_SEED)
    print(f"ads of {' and '.join(MEASURE_MONTHS)} with generative AI in the reference: {has_mention.sum()} of {len(census)}")

    model, tokenizer = tagger.load_tagger(blind_tagger_folder(arguments.models, "GENAI"),
                                          gpu_half_precision=not arguments.cpu)
    rows = []
    for ad in positives.itertuples():
        marked = [dictionary.normalise(span) for span in tagger.tagged_spans(ad_text(ad), model, tokenizer)]
        padded_text = f" {dictionary.normalise(ad_text(ad))} "
        accepted_in_text = [term for term in accepted if f" {term} " in padded_text]
        for mention in ad.reference:
            before = any(tagger.match(mention, span) for span in marked)
            explained_by_queue = any(f" {term} " in f" {mention} " for term in accepted_in_text)
            rows.append((ad.vacancy_id, mention, before, before or explained_by_queue, f" {mention} " in padded_text))
    predictions = pd.DataFrame(rows, columns=["vacancy_id", "term", "before", "after", "literal"])
    arguments.predictions.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(arguments.predictions, index=False, encoding="utf-8-sig")

    def has_accepted_term(ad):
        padded_text = f" {dictionary.normalise(ad_text(ad))} "
        return any(f" {term} " in padded_text for term in accepted)

    controls = pd.DataFrame({"vacancy_id": negatives["vacancy_id"].values,
                             "has_accepted_term": [has_accepted_term(ad) for ad in negatives.itertuples()]})
    controls.to_csv(arguments.controls, index=False, encoding="utf-8-sig")
    print(f"saved: {arguments.predictions} and {arguments.controls}")
    cycle_table(arguments)


def cycle_table(arguments):
    """Table of the cycle from the saved per-mention predictions (no model is run)."""
    tagger.require(arguments.predictions, "Predictions file (written by cycle-measure)")
    predictions = pd.read_csv(arguments.predictions, dtype={"vacancy_id": str, "term": str}, encoding="utf-8-sig")
    per_ad = [ad[["before", "after"]].values.astype(float) for _, ad in predictions.groupby("vacancy_id")]
    # Interval: 1,000 resamples of ads, so that mentions of the same ad stay together.
    generator = np.random.default_rng(1)
    replicates = np.array([np.concatenate([per_ad[i] for i in generator.integers(0, len(per_ad), len(per_ad))]).mean(0)
                           for _ in range(1000)]) * 100
    ads_pct = predictions.groupby("vacancy_id")[["before", "after"]].any().mean() * 100
    intervals = [f"{np.quantile(replicates[:, column], .025):.1f} to {np.quantile(replicates[:, column], .975):.1f}"
                 for column in (0, 1)]
    table = pd.DataFrame({
        "phase": ["dictionary without generative AI", "before: blind tagger", "after: blind tagger + queue"],
        "mentions_pct": [0, *predictions[["before", "after"]].mean() * 100],
        "ci95": ["by construction", *intervals],
        "ads_pct": [0, *ads_pct]}).round(1)
    table["n_mentions"] = len(predictions)
    table["n_ads"] = len(per_ad)
    if Path(arguments.controls).exists():
        controls = pd.read_csv(arguments.controls, dtype={"vacancy_id": str}, encoding="utf-8-sig")
        table["controls_with_accepted_term"] = f"{int(controls['has_accepted_term'].sum())} of {len(controls)}"
    else:
        table["controls_with_accepted_term"] = "not available"
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output, index=False, encoding="utf-8-sig")
    print(SIMULATED)
    print(table.to_string(index=False))
    missed = predictions[~predictions["after"]]["term"].value_counts().head(15).to_dict()
    print("mentions still missed after the queue:", missed)
    print(f"saved: {arguments.output}")


# --------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Withheld-technology test (paper Section 5.3, Table S3). " + SIMULATED)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub, census=True, mentions=False):
        sub.add_argument("--models", type=Path, default=MODELS, help="folder with the trained taggers (not shipped)")
        if census:
            sub.add_argument("--census", type=Path, default=paths.CENSUS_ADS, help="census CSV (not shipped)")
            partition.add_arguments(sub)
        if mentions:
            sub.add_argument("--mentions", type=Path, nargs="+", default=[tagger.DEFAULT_MENTIONS],
                             help="earlier LLM extraction: vacancy_id, skills (not shipped)")

    sub = commands.add_parser("train", help="train the tagger without one technology (hours on a CPU)")
    sub.add_argument("group", choices=GROUPS)
    sub.add_argument("--annotations", type=Path, default=tagger.DEFAULT_ANNOTATIONS)
    common(sub, mentions=True)
    sub.set_defaults(run=train)

    sub = commands.add_parser("hidden-groups", help="Table S3: mentions found with and without each group")
    sub.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    sub.add_argument("--output", type=Path, default=GROUPS_TABLE)
    common(sub, mentions=True)
    sub.set_defaults(run=hidden_groups)

    sub = commands.add_parser("queue", help="review queue of the blind tagger on one month of ads")
    sub.add_argument("--n-ads", type=int, required=True, help="number of ads sampled from the month")
    sub.add_argument("--month", default=QUEUE_MONTH)
    sub.add_argument("--output", type=Path, default=DEFAULT_QUEUE)
    sub.add_argument("--cpu", action="store_true", help="run on the CPU in float32 instead of the GPU in half precision")
    common(sub)
    sub.set_defaults(run=queue)

    sub = commands.add_parser("cycle-measure", help="generative AI: recovery before and after the queue")
    sub.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    sub.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    sub.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    sub.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    sub.add_argument("--output", type=Path, default=CYCLE_TABLE)
    sub.add_argument("--cpu", action="store_true", help="run on the CPU in float32 instead of the GPU in half precision")
    common(sub)
    sub.set_defaults(run=cycle_measure)

    sub = commands.add_parser("cycle-table", help="table of the cycle from saved predictions (no model is run)")
    sub.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    sub.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    sub.add_argument("--output", type=Path, default=CYCLE_TABLE)
    sub.set_defaults(run=cycle_table)

    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
