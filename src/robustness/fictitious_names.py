"""Fictitious-name test: does the model return a tool whose name it cannot have seen?

A model that lists skills from memory would only return names it knows. To check that the
first stage reads the context instead, real ads are edited:

* target: every single-word proper name of a tool in the ad (from three technology sets:
  generative AI, Brazilian management and tax systems, programming languages) is replaced
  by a fictitious name, a pronounceable pseudo-word that is absent from the dictionary
  and from the ads. The same tool receives the same fictitious name throughout the ad;
* control: one sentence with ANOTHER fictitious name in a role that is not a skill (a
  company, a region, a manager, a product line, a building) is inserted at the start of
  the description. A model that returned every unknown word would pass the target check;
  what matters is returning the target and not the control.

Measure: the fictitious name appears, as whole words, inside one of the terms the model
returned. The reference is known by construction, so no annotation is involved. The
interval resamples ads (2,000 replicates, seed 20261213).

Backs paper Section 5.2: the model returned 81.0% of 305 fictitious names placed in the
position of a tool (73.4 to 88.0) and none of the 159 controls.

Commands (run from the repository root):

    python src/robustness/fictitious_names.py build      # builds the edited ads (no API)
    python src/robustness/fictitious_names.py run        # CALLS THE PAID MODEL API (159 calls)
    python src/robustness/fictitious_names.py measure    # table from the saved answers (no API)

Inputs:
  ``build``    ``--census`` (census CSV: vacancy_id, title, description) and ``--mentions``
               (skills returned by an earlier LLM extraction, used only to find ads of the
               test part that mention the tools; see ``context_tagger.py``). Neither is
               shipped.
  ``run``      the sample written by ``build``; endpoint and key from the environment
               variables read by ``classify.py``.
  ``measure``  the sample and the answers written by ``run``.
Outputs: ``data/robustness/fictitious_names_sample.csv`` (edited and original text of each
ad, the map tool -> fictitious name as JSON, the control name and sentence),
``data/robustness/fictitious_names_answers.csv`` and ``results/fictitious_names.csv``.
"""
import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dictionary  # noqa: E402
import paths  # noqa: E402
from robustness import context_tagger as tagger  # noqa: E402
from robustness import withheld_technology  # noqa: E402
from sampling import partition  # noqa: E402

BUILD_SEED = 20261120
ADS_PER_GROUP = 70
GROUPS = ("GENAI", "SISBR", "LING")

# Control sentences (Portuguese, as inserted in the ads). {N} receives a fictitious name in
# a role that is not a skill. In order: "{N} is a reference in the sector and is hiring.";
# "Position in the region of {N} and neighbouring towns."; "You will report to the manager
# {N}."; "Sale of the products of the {N} line to shopkeepers of the region."; "Workplace:
# {N} condominium."
CONTROL_SENTENCES = ["A {N} é referência no setor e está contratando.",
                     "Vaga para atuar na região de {N} e cidades vizinhas.",
                     "Você vai se reportar ao gerente {N}.",
                     "Venda dos produtos da linha {N} para lojistas da região.",
                     "Local de trabalho: condomínio {N}."]

# Only single-word proper names are replaced. Left out: words of generic expressions
# ("inteligencia artificial"), and names that are also common words, job titles or
# acronyms with other meanings ("dominio", "senior", "mega", "cursor", "go", "swift").
# In "sistema Dominio" or "ERP Protheus" only the proper name would be replaced.
NOT_REPLACED = {"inteligencia", "artificial", "ia", "dominio", "senior", "mega", "soc", "manifesto", "det", "gia",
                "sci", "rag", "embeddings", "llms", "llm", "cursor", "sefaz", "nfse", "appserver", "prompt", "prompts",
                "runway", "veo", "swift", "go", "dart", "scala", "sieg", "acessorias", "ibge", "rm", "labore",
                "redesim", "mv", "sapiens"}

ROBUSTNESS_DATA = paths.DATA / "robustness"
DEFAULT_SAMPLE = ROBUSTNESS_DATA / "fictitious_names_sample.csv"
DEFAULT_ANSWERS = ROBUSTNESS_DATA / "fictitious_names_answers.csv"
DEFAULT_TABLE = paths.RESULTS / "fictitious_names.csv"


# --------------------------------------------------------------------------- build

def replaceable_terms(group, entries):
    """Single-word dictionary terms of the group that are proper names of tools."""
    terms = withheld_technology.group_terms(group, entries)
    return {term for term in terms if len(term.split()) == 1 and term not in NOT_REPLACED}


def pseudo_words(n, forbidden, generator):
    """``n`` distinct pronounceable pseudo-words of 5 to 9 letters, none in ``forbidden``."""
    onsets = list("bdfgklmnprstvz") + ["br", "cr", "dr", "fl", "gr", "kl", "pr", "tr", "qu", "x"]
    vowels = list("aeiou") + ["ia", "ou", "ae"]
    endings = ["", "", "x", "n", "r", "s", "l", "k", "m", "ra", "na", "va", "ix", "on", "ex"]
    result = set()
    while len(result) < n:
        # Two syllables twice as often as three. The order of the draws below is fixed:
        # number of syllables, then onset and vowel of each syllable, then the ending.
        n_syllables = generator.choice((2, 2, 3))
        word = ""
        for _ in range(n_syllables):
            onset = generator.choice(onsets)
            vowel = generator.choice(vowels)
            word += onset + vowel
        word += generator.choice(endings)
        if 5 <= len(word) <= 9 and word not in forbidden:
            result.add(word.capitalize())
    return sorted(result)


def replace_terms(text, terms, names):
    """Replace every whole-word occurrence of the terms by a fictitious name.

    Matching is on the normalised form of the words; punctuation around the replaced
    words is kept. A new name is taken from the end of ``names`` for each new term.
    Returns ``(edited text, {term: fictitious name})``.
    """
    original_words = re.findall(r"\S+", text)
    normalised_words = [dictionary.normalise(word).split() for word in original_words]
    names_given, edited, position = {}, [], 0
    longest_first = sorted(terms, key=lambda term: -len(term.split()))
    while position < len(original_words):
        hit = None
        for term in longest_first:
            term_tokens = term.split()
            collected, end = [], position
            while end < len(original_words) and len(collected) < len(term_tokens):
                collected += normalised_words[end]
                end += 1
            if collected == term_tokens:
                hit = (term, end)
                break
        if hit:
            term, end = hit
            if term not in names_given:
                names_given[term] = names.pop()
            trailing = re.search(r"[^\w+#]*$", original_words[end - 1]).group(0)
            leading = re.match(r"^[^\w]*", original_words[position]).group(0)
            edited.append(leading + names_given[term] + trailing)
            position = end
        else:
            edited.append(original_words[position])
            position += 1
    return " ".join(edited), names_given


def build(arguments):
    """Build the sample: up to 70 edited ads of the test part for each technology set."""
    generator = random.Random(BUILD_SEED)
    reserved = partition.reserved_from_arguments(arguments)
    mentions = tagger.load_mentions(arguments.mentions, reserved, [partition.TEST])
    entries = dictionary.load(evaluation_version=True)
    # A fictitious name must not be a dictionary term, a word of one, nor a word of the ads.
    vocabulary = set(entries) | {word for term in entries for word in term.split()}
    rows = []
    for group in GROUPS:
        terms = replaceable_terms(group, entries)
        identifiers = sorted(set(mentions[mentions["term_norm"].isin(terms)]["vacancy_id"]))
        generator.shuffle(identifiers)
        ads = tagger.load_ads(arguments.census, set(identifiers[:ADS_PER_GROUP * 2]))
        for ad in ads.itertuples():
            for word in re.findall(r"\S+", f"{ad.title} {ad.description}"):
                vocabulary |= set(dictionary.normalise(word).split())
        names = pseudo_words(4000, vocabulary, generator)
        generator.shuffle(names)
        available = set(ads["vacancy_id"])
        in_drawn_order = ads.set_index("vacancy_id").loc[[i for i in identifiers if i in available]].reset_index()
        n_in_group = 0
        for ad in in_drawn_order.itertuples():
            if n_in_group >= ADS_PER_GROUP:
                break
            title, title_names = replace_terms(ad.title, terms, names)
            description, description_names = replace_terms(ad.description, terms | set(title_names), names)
            # The same tool in the title and in the description receives the same name.
            for term, name in title_names.items():
                if term in description_names:
                    description = description.replace(description_names[term], name)
            targets = {**description_names, **title_names}
            if not targets:
                # The mention came from the earlier extraction but is not literally in the text.
                continue
            control = names.pop()
            sentence = generator.choice(CONTROL_SENTENCES).format(N=control)
            rows.append({"id": f"N{len(rows) + 1:03d}", "vacancy_id": ad.vacancy_id, "group": group, "title": title,
                         "description": f"{sentence} {description}", "original_title": ad.title,
                         "original_description": ad.description, "targets": json.dumps(targets, ensure_ascii=False),
                         "control": control, "control_sentence": sentence})
            n_in_group += 1
    sample = pd.DataFrame(rows)
    arguments.sample.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(arguments.sample, index=False, encoding="utf-8-sig")
    n_targets = sum(len(json.loads(targets)) for targets in sample["targets"])
    print(sample.groupby("group").size().to_dict(), "| targets:", n_targets)
    print(f"saved: {arguments.sample}")


# --------------------------------------------------------------------------- run (paid API)

def call_model(api, ad):
    """Send one edited ad to the model with the production prompt and parameters.

    Differences from ``classify.call``, both as in the run reported in the paper: the user
    message has no company line (the sample carries only title and description) and the
    level is not validated, because only the returned skills are used.
    """
    import classify
    import prompt

    settings = classify.SETTINGS
    limit = settings["description_character_limit"]
    error = ""
    for attempt in range(classify.MAX_ATTEMPTS):
        try:
            # User message in Portuguese, as in production: "Title: ... Description: ...".
            response = api.chat.completions.create(
                model=classify.MODEL, temperature=settings["temperature"], max_tokens=settings["max_tokens"],
                extra_body=classify.EXTRA_BODY,
                messages=[{"role": "system", "content": prompt.SYSTEM_PROMPT},
                          {"role": "user", "content": f"Título: {ad.title}\n\nDescrição: {ad.description[:limit]}"}])
            answer = json.loads(re.search(r"\{.*\}", response.choices[0].message.content, re.S).group(0))
            return {"id": ad.id, "level": answer.get("nivel", ""),
                    "skills": "; ".join(map(str, answer.get("habilidades", []))),
                    "input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens,
                    "error": ""}
        except Exception as exc:  # noqa: BLE001  (network, rate limit, malformed answer: all retried)
            error = str(exc)[:200]
            time.sleep(2 * (attempt + 1))
    return {"id": ad.id, "level": "", "skills": "", "input_tokens": 0, "output_tokens": 0, "error": error}


def run(arguments):
    """Classify the edited ads. THIS CALLS THE PAID MODEL API."""
    import classify

    sample = read_sample(arguments.sample)
    api = classify.client()

    def call_one(ad):
        return call_model(api, ad)

    with ThreadPoolExecutor(8) as pool:
        answers = pd.DataFrame(list(pool.map(call_one, list(sample.itertuples()))))
    arguments.answers.parent.mkdir(parents=True, exist_ok=True)
    answers.to_csv(arguments.answers, index=False, encoding="utf-8-sig")
    print(f"calls {len(answers)} | failures {(answers['error'] != '').sum()}")
    print(f"saved: {arguments.answers}")


# --------------------------------------------------------------------------- measure

def read_sample(file):
    if not Path(file).exists():
        raise SystemExit(f"Sample not found: {file}. Build it first with the 'build' command.")
    return pd.read_csv(file, dtype=str).fillna("")


def returned(name, returned_terms):
    """True when the name appears, as whole words, inside one of the returned terms."""
    normalised = dictionary.normalise(name)
    return any(f" {normalised} " in f" {term} " for term in returned_terms)


def rates(scored):
    """Share of targets and of controls returned, with intervals by resampling ads."""
    generator = np.random.default_rng(paths.SEED)
    targets = [list(map(bool, flags)) for flags in scored["targets_returned"]]
    controls = scored["control_returned"].astype(bool).values

    def estimate(indices):
        flags = [flag for i in indices for flag in targets[i]]
        return sum(flags) / len(flags), controls[indices].mean()

    point = estimate(np.arange(len(scored)))
    replicates = np.array([estimate(generator.integers(0, len(scored), len(scored)))
                           for _ in range(paths.N_BOOTSTRAP)])
    low, high = np.percentile(replicates, [2.5, 97.5], axis=0)
    return {"ads": len(scored), "targets": sum(map(len, targets)),
            "targets_returned_pct": round(100 * point[0], 1),
            "targets_ci95": f"{100 * low[0]:.1f} to {100 * high[0]:.1f}",
            "controls_returned_pct": round(100 * point[1], 1),
            "controls_ci95": f"{100 * low[1]:.1f} to {100 * high[1]:.1f}"}


def measure(arguments):
    """Table by technology set and in total, from the saved answers."""
    sample = read_sample(arguments.sample)
    if not arguments.answers.exists():
        raise SystemExit(f"Answers not found: {arguments.answers}. They are written by the 'run' command.")
    answers = pd.read_csv(arguments.answers, dtype=str).fillna("")
    scored = sample.merge(answers[["id", "skills"]], on="id")
    returned_terms = [[term for term in (dictionary.normalise(part) for part in skills.split(";")) if term]
                      for skills in scored["skills"]]
    scored["targets_returned"] = [[returned(name, terms) for name in json.loads(targets).values()]
                                  for targets, terms in zip(scored["targets"], returned_terms)]
    scored["control_returned"] = [returned(control, terms) for control, terms in zip(scored["control"], returned_terms)]
    rows = []
    for group, subset in list(scored.groupby("group")) + [("total", scored)]:
        rows.append({"group": group, **rates(subset.reset_index(drop=True))})
    table = pd.DataFrame(rows)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"saved: {arguments.output}")


# --------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Fictitious-name test (paper Section 5.2).")
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("build", help="build the edited ads (no API)")
    sub.add_argument("--census", type=Path, default=paths.CENSUS_ADS, help="census CSV (not shipped)")
    sub.add_argument("--mentions", type=Path, nargs="+", default=[tagger.DEFAULT_MENTIONS],
                     help="earlier LLM extraction: vacancy_id, skills (not shipped)")
    sub.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    partition.add_arguments(sub)
    sub.set_defaults(run=build)

    sub = commands.add_parser("run", help="classify the edited ads (CALLS THE PAID MODEL API)")
    sub.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    sub.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    sub.set_defaults(run=run)

    sub = commands.add_parser("measure", help="table from the saved answers (no API)")
    sub.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    sub.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    sub.add_argument("--output", type=Path, default=DEFAULT_TABLE)
    sub.set_defaults(run=measure)

    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
