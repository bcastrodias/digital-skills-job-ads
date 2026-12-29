"""The LLM asked for the occupation directly, on the 500 gold ads, against the frozen coder.

Backs Section 5.4 of the paper and Online Resource Table S4. Two separate requests per ad,
with the same model, pinned provider and parameters as the first stage (temperature 0,
reasoning disabled):
  form  the general rules of the codebook plus Questions 3 and 4 (IT function and
        occupational area), that is, the question the annotators answered;
  code  the six-digit code of the Brazilian Classification of Occupations (CBO 2002), from
        memory, with no list of occupations in the prompt. The code is converted to area and
        IT function by the same fixed table the coder uses (area_map.py). When the model
        returns an existing four-digit family, the area is derived from the family.

The evaluation compares each instrument with the adjudicated area and IT function of the
gold standard: accuracy, accuracy weighted by the sampling weights, Cohen's kappa, and
percentile intervals from a stratified bootstrap (2,000 resamples, seed in paths.py). It also
reports the agreement between the two annotators and the paired differences coder - LLM.

The slice "code kept by the coder" holds the ads for which the coder file keeps a code in the column
``cbo``: the title dictionary resolved the title or, for a title it left open, an auxiliary
family classifier that is not part of this release returned the same four-digit family as
the bi-encoder. The other ads are evaluated with the nearest occupation of the bi-encoder
(``cbo_biencoder``); their IT function counts as "nao", because no code was kept.

Inputs
  --gold       data/gold/gold_standard_500.csv (shipped).
  --ads        ads sent to the model: vacancy_id, title, description and, optionally, company.
               Default: data/gold/gold_ads_500.csv. The run reported in the paper also sent
               the company name of each ad; without a ``company`` column that line is sent empty.
  --answers    saved answers of the model. Default: data/gold/llm_occupation_500.csv
               (columns vacancy_id, it_function, area, cbo, cbo_title, input_tokens,
               output_tokens, error).
  --coder      output of the frozen coder on the same ads. Default:
               data/gold/coder_output_500.csv (columns vacancy_id, cbo, cbo_biencoder).
  --structure  folder with the official CBO 2002 structure files (see area_map.py).
Output
  --output     aggregate table. Default: results/occupation_llm_direct.csv.

Run from the repository root:
  python src/occupation/llm_direct.py run [--limit N]   CALLS THE PAID MODEL API (1,000 requests)
  python src/occupation/llm_direct.py evaluate          reads the saved answers; no API call
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import area_map  # noqa: E402

ANSWERS = paths.DATA / "gold" / "llm_occupation_500.csv"
CODER_OUTPUT = paths.DATA / "gold" / "coder_output_500.csv"
OUTPUT = paths.RESULTS / "occupation_llm_direct.csv"

FORM_AREAS = area_map.AREAS + [area_map.UNIDENTIFIABLE]   # the ten options of Question 4
MAX_ATTEMPTS = 4
MAX_TOKENS = 300
DESCRIPTION_CHARS = 8000
WORKERS = 8

# System prompt of the second request. It says: "You classify Brazilian job ads in the
# Brazilian Classification of Occupations (CBO 2002). Read the title and the description and
# name the CBO occupation that best matches the work the hired person will do. The occupation
# follows the function, not the sector of the firm. Answer ONLY with a JSON: {cbo: <six-digit
# code, digits only>, titulo_cbo: <official title of the occupation>}."
CODE_PROMPT = (
    "Você classifica anúncios de vaga brasileiros na Classificação Brasileira de Ocupações (CBO 2002). Leia o título e a "
    "descrição e indique a ocupação da CBO que melhor corresponde ao trabalho que a pessoa contratada vai fazer. "
    "A ocupação segue a função, não o setor da empresa.\n\n"
    'Responda SÓ com um JSON: {"cbo": "<código de 6 dígitos, só números>", "titulo_cbo": "<título oficial da ocupação>"}.')


def general_rules(codebook):
    """General rules of the codebook, without the two instructions that only fit a person.

    Same edits as in the first-stage prompt (prompt.py): the rule "annotate alone" is removed
    and "record the doubt in the comment" is cut from the rule on doubts.
    """
    rules = codebook[codebook.index("Regras gerais:"):codebook.index("## Pergunta 1")]
    rules = rules.replace(
        "- **Anote sozinho.** Não consulte outras pessoas, modelos de IA nem anotações já feitas.\n", "")
    rules = rules.replace(
        "- **Na dúvida, decida pela regra mais próxima** e registre a dúvida na observação.",
        "- **Na dúvida, decida pela regra mais próxima.**")
    return rules


def build_form_prompt():
    """System prompt of the first request: general rules + Questions 3 and 4 of the codebook.

    Opening line: "You annotate Brazilian job ads as a human annotator would, reading only the
    title and the description, and you follow this codebook." Output schema: "Answer ONLY with
    a JSON: {ti: sim or nao, area: <exact name of one of the ten areas>}."
    """
    codebook = paths.CODEBOOK.read_text(encoding="utf-8")
    questions_3_and_4 = codebook[codebook.index("## Pergunta 3"):codebook.index("## Casos de fronteira")]
    prompt = ("Você anota anúncios de vaga brasileiros como um anotador humano, lendo só o título e a descrição, "
              "e segue este codebook.\n\n"
              + general_rules(codebook) + "\n" + questions_3_and_4
              + '\n\nResponda SÓ com um JSON: {"ti": "sim" ou "nao", "area": "<nome exato de uma das dez áreas>"}.')
    assert "Pergunta 4" in prompt and "Pergunta 1" not in prompt and "Casos de fronteira" not in prompt
    return prompt


def user_message(ad):
    """Text of one ad as sent to the model: title, company and description (truncated)."""
    company = getattr(ad, "company", "")
    return f"Título: {ad.title}\nEmpresa: {company}\n\nDescrição: {ad.description[:DESCRIPTION_CHARS]}"


def validate_form(answer):
    """Check the answer to the form question; raise ValueError so that the request is retried."""
    it_function = str(answer.get("ti", "")).strip().lower().replace("ã", "a")
    if it_function not in ("sim", "nao") or answer.get("area") not in FORM_AREAS:
        raise ValueError(f"invalid answer: {answer}")
    return {"it_function": it_function, "area": answer["area"]}


def validate_code(answer):
    """Keep the digits of the returned code; accept six digits or a four-digit family.

    The model sometimes returns only the family; the area is derived from it all the same.
    """
    code = re.sub(r"\D", "", str(answer.get("cbo", "")))
    if len(code) not in (4, 6):
        raise ValueError(f"invalid code: {answer.get('cbo')}")
    return {"cbo": code, "cbo_title": str(answer.get("titulo_cbo", ""))[:120]}


def ask(api, system_prompt, ad, validate):
    """One request, retried up to four times with a growing pause.

    Returns (validated fields, input tokens, output tokens, last error).
    """
    import classify   # shared configuration of the model call (model name, pinned provider)

    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = api.chat.completions.create(
                model=classify.MODEL, temperature=0.0, max_tokens=MAX_TOKENS, extra_body=classify.EXTRA_BODY,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_message(ad)}])
            answer = json.loads(re.search(r"\{.*\}", response.choices[0].message.content, re.S).group(0))
            return validate(answer), response.usage.prompt_tokens, response.usage.completion_tokens, ""
        except Exception as exc:  # noqa: BLE001  (network, rate limit, malformed answer: all retried)
            error = str(exc)[:200]
            time.sleep(2 * (attempt + 1))
    return {}, 0, 0, error


def ask_both(api, form_prompt, ad):
    """The two requests for one ad, merged in one record."""
    form, form_in, form_out, form_error = ask(api, form_prompt, ad, validate_form)
    code, code_in, code_out, code_error = ask(api, CODE_PROMPT, ad, validate_code)
    record = {"vacancy_id": ad.vacancy_id, "it_function": "", "area": "", "cbo": "", "cbo_title": ""}
    record.update(form)
    record.update(code)
    record["input_tokens"] = form_in + code_in
    record["output_tokens"] = form_out + code_out
    record["error"] = " | ".join(filter(None, (form_error, code_error)))
    return record


def read_gold_ads(ads_path, gold_path):
    """Ads of the gold standard, with empty strings for missing text."""
    gold_ids = set(pd.read_csv(gold_path, dtype=str, encoding="utf-8-sig").vacancy_id)
    ads = pd.read_csv(ads_path, dtype=str, encoding="utf-8-sig").fillna("")
    ads = ads[ads.vacancy_id.isin(gold_ids)].drop_duplicates("vacancy_id")
    assert len(ads) == len(gold_ids), "the ads file does not hold every ad of the gold standard"
    return ads


def run(args):
    """Send the two requests for every gold ad and save the answers. CALLS THE PAID API."""
    import classify

    ads = read_gold_ads(args.ads, args.gold)
    complete = args.limit is None
    if not complete:
        ads = ads.head(args.limit)
    api = classify.client()
    form_prompt = build_form_prompt()

    def ask_one(ad):
        return ask_both(api, form_prompt, ad)

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = pd.DataFrame(list(pool.map(ask_one, list(ads.itertuples()))))
    if complete:   # a trial with --limit is printed, never saved
        args.answers.parent.mkdir(parents=True, exist_ok=True)
        answers.to_csv(args.answers, index=False, encoding="utf-8-sig")
    print(f"ads: {len(answers)} | with a failed request: {(answers.error != '').sum()} | "
          f"tokens in/out: {answers.input_tokens.sum()}/{answers.output_tokens.sum()}")
    print(answers.area.value_counts().to_dict())
    print(answers.error[answers.error != ""].head(3).tolist())


def kappa(first, second):
    """Cohen's kappa between two label sequences."""
    first, second = np.asarray(first), np.asarray(second)
    observed = (first == second).mean()
    categories = set(first) | set(second)
    expected = sum((first == category).mean() * (second == category).mean() for category in categories)
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def read_table(path, what):
    """Read a CSV as text, with a clear message when it is missing."""
    if not Path(path).exists():
        sys.exit(f"{what} not found: {path}\nSee the module docstring; pass its location on the command line.")
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")


def load_gold_with_coder(args):
    """Gold standard joined with the coder's output, in the order of the gold file.

    Adds: coder_cbo, coder_biencoder, coder_area, coder_it and the boolean ``covered``.
    Returns (frame, occupations table indexed by code).
    """
    gold = read_table(args.gold, "Gold standard")
    gold["weight"] = gold.weight.astype(float)
    coder = read_table(args.coder, "Output of the frozen coder on the gold ads")
    coder = coder[["vacancy_id", "cbo", "cbo_biencoder"]].rename(
        columns={"cbo": "coder_cbo", "cbo_biencoder": "coder_biencoder"})
    occupations = area_map.load_occupations(args.structure).set_index("cbo")
    frame = gold.merge(coder, on="vacancy_id")
    assert len(frame) == len(gold) == 500

    kept_area = frame.coder_cbo.map(occupations.area).fillna("")
    biencoder_area = frame.coder_biencoder.map(occupations.area).fillna("")
    # The coder's area: from the code it kept; otherwise from the bi-encoder's nearest occupation.
    frame["coder_area"] = [kept if kept else nearest for kept, nearest in zip(kept_area, biencoder_area)]
    frame["coder_area"] = frame.coder_area.replace("", area_map.NO_AREA)
    frame["covered"] = (kept_area != "").values
    # The IT function is taken from the kept code only.
    kept_it = frame.coder_cbo.map(occupations.it_occupation).fillna(False).astype(bool)
    frame["coder_it"] = kept_it.map({True: "sim", False: "nao"})
    return frame, occupations


def bootstrap_samples(frame):
    """Row indices of the stratified bootstrap: each stratum is resampled with its own size.

    The same resamples serve every line of the table, so the differences are paired.
    """
    rng = np.random.default_rng(paths.SEED)
    strata = [np.flatnonzero((frame.stratum == stratum).values) for stratum in sorted(frame.stratum.unique())]
    return [np.concatenate([rng.choice(rows, len(rows)) for rows in strata]) for _ in range(paths.N_BOOTSTRAP)]


def summarise(values, mask, weights, samples):
    """Mean of ``values`` inside ``mask``, unweighted and weighted, in percentage points,
    with the 2.5 and 97.5 percentiles of the bootstrap."""

    def estimate(rows):
        rows = rows[mask[rows]]
        return values[rows].mean(), (values[rows] * weights[rows]).sum() / weights[rows].sum()

    point = estimate(np.arange(len(values)))
    replicates = np.array([estimate(rows) for rows in samples])
    low, high = np.percentile(replicates, [2.5, 97.5], axis=0)
    return {"n": int(mask.sum()),
            "accuracy": round(100 * point[0], 1), "accuracy_ci": f"{100 * low[0]:.1f} to {100 * high[0]:.1f}",
            "weighted": round(100 * point[1], 1), "weighted_ci": f"{100 * low[1]:.1f} to {100 * high[1]:.1f}"}


def evaluate(args):
    """Build the aggregate table from the saved answers (no API call)."""
    frame, occupations = load_gold_with_coder(args)
    answers = read_table(args.answers, "Saved answers of the model")
    answers = answers[["vacancy_id", "it_function", "area", "cbo"]].rename(
        columns={"it_function": "llm_it", "area": "llm_form_area", "cbo": "llm_cbo"})
    frame = frame.merge(answers, on="vacancy_id")
    assert len(frame) == 500

    official_codes = set(occupations.index)
    families = set(occupations.family)
    frame["llm_area"] = frame.llm_form_area.replace("", area_map.NO_AREA)
    # Code from memory: an official code counts; if only its four-digit family exists, the
    # area is derived from the family; otherwise the ad gets no area.
    frame["code_exists"] = frame.llm_cbo.isin(official_codes)
    frame["family_exists"] = frame.llm_cbo.str[:4].isin(families)
    frame["llm_code_area"] = [area_map.area_of(code) if exists else area_map.NO_AREA
                              for code, exists in zip(frame.llm_cbo, frame.family_exists)]
    frame["llm_code_it"] = [("sim" if area_map.is_it(code) else "nao") if exists else "nao"
                            for code, exists in zip(frame.llm_cbo, frame.family_exists)]

    samples = bootstrap_samples(frame)
    weights = frame.weight.values

    def right(reference, column):
        return (frame[reference].values == frame[column].values).astype(float)

    def agreement(reference, column, mask):
        row = summarise(right(reference, column), mask, weights, samples)
        row["kappa"] = round(kappa(frame[reference][mask], frame[column][mask]), 3)
        return row

    def difference(reference, first, second, mask):
        row = summarise(right(reference, first) - right(reference, second), mask, weights, samples)
        row["kappa"] = ""
        return row

    everything = np.ones(len(frame), bool)
    covered = frame.covered.values
    rows = []
    for slice_name, mask in (("all", everything), ("code kept by the coder", covered),
                             ("code not kept (bi-encoder only)", ~covered)):
        for label, column in (("Frozen coder", "coder_area"), ("LLM, codebook question", "llm_area"),
                              ("LLM, CBO code from memory", "llm_code_area")):
            rows.append({"measure": "area", "slice": slice_name, "instrument": label,
                         **agreement("area", column, mask)})
        rows.append({"measure": "area", "slice": slice_name, "instrument": "Annotator x annotator",
                     **agreement("area_1", "area_2", mask)})
        for label, column in (("Coder - LLM (codebook)", "llm_area"), ("Coder - LLM (CBO code)", "llm_code_area")):
            rows.append({"measure": "area, paired difference", "slice": slice_name, "instrument": label,
                         **difference("area", "coder_area", column, mask)})
    for label, column in (("Frozen coder", "coder_it"), ("LLM, codebook question", "llm_it"),
                          ("LLM, CBO code from memory", "llm_code_it")):
        rows.append({"measure": "IT function", "slice": "all", "instrument": label,
                     **agreement("it_function", column, everything)})
    rows.append({"measure": "IT function", "slice": "all", "instrument": "Annotator x annotator",
                 **agreement("it_function_1", "it_function_2", everything)})
    rows.append({"measure": "IT function, paired difference", "slice": "all", "instrument": "Coder - LLM (codebook)",
                 **difference("it_function", "coder_it", "llm_it", everything)})

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")
    sys.stdout.reconfigure(encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nCBO code from memory: official code in {int(frame.code_exists.sum())} of 500; "
          f"existing family in {int(frame.family_exists.sum())}; no answer {int((frame.llm_cbo == '').sum())}")
    print(f"LLM marked '{area_map.UNIDENTIFIABLE}': {int((frame.llm_form_area == area_map.UNIDENTIFIABLE).sum())} | "
          f"no answer to the codebook question: {int((frame.llm_form_area == '').sum())}")
    print(f"saved: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--gold", type=Path, default=paths.GOLD)
        command.add_argument("--answers", type=Path, default=ANSWERS)
        if name == "run":
            command.add_argument("--ads", type=Path, default=paths.GOLD_ADS)
            command.add_argument("--limit", type=int, default=None,
                                 help="trial with the first N ads; nothing is saved")
        else:
            command.add_argument("--coder", type=Path, default=CODER_OUTPUT)
            command.add_argument("--structure", type=Path, default=area_map.STRUCTURE_DIR)
            command.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
