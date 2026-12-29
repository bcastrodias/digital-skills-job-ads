"""The LLM chooses the occupation among the coder's 20 nearest candidates, on the 500 gold ads.

Backs Section 5.4 of the paper and Online Resource Table S4. Question: can the LLM replace
the bi-encoder and still deliver an official code (CBO 2002)? For each ad the frozen
bi-encoder (biencoder.py, the one used in production) supplies its 20 most similar distinct
occupations. The LLM receives the ad and the list (code, title, family) and must return one
code of the list. Inference only: nothing is trained, and the candidate texts of the
bi-encoder still exclude the reserved ads.

The evaluation uses the same rule as llm_direct.py: adjudicated area and IT function of the
gold standard as reference, area and IT function derived from the code by the fixed table
(area_map.py), accuracy with and without sampling weights, and a stratified bootstrap with
the same seed and resamples, so the differences from the frozen coder are paired. The slice
"code kept by the coder" is defined in llm_direct.py.

Inputs
  --gold        data/gold/gold_standard_500.csv (shipped).
  --ads         ads sent to the model (see llm_direct.py). Default: data/gold/gold_ads_500.csv.
  --candidates  candidate codes of each ad, separated by ";", nearest first (columns
                vacancy_id, candidates). Default: data/gold/llm_occupation_candidates_500.csv.
  --answers     saved choices of the model (columns vacancy_id, cbo, position, input_tokens,
                output_tokens, error). Default: data/gold/llm_occupation_choice_500.csv.
  --form-answers  saved answers of llm_direct.py. Default: data/gold/llm_occupation_500.csv.
  --coder       output of the frozen coder. Default: data/gold/coder_output_500.csv.
  --structure   folder with the official CBO 2002 structure files (see area_map.py).
  The command ``candidates`` also needs the census, the title dictionary and the fine-tuned
  model, which are not shipped (see biencoder.py).
Output
  --output      aggregate table. Default: results/occupation_llm_candidates.csv.

Run from the repository root:
  python src/occupation/llm_candidates.py candidates        bi-encoder on CPU; no API call
  python src/occupation/llm_candidates.py run [--limit N]   CALLS THE PAID MODEL API (500 requests)
  python src/occupation/llm_candidates.py evaluate          reads the saved answers; no API call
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
import biencoder  # noqa: E402
import llm_direct  # noqa: E402

N_CANDIDATES = 20
CANDIDATES = paths.DATA / "gold" / "llm_occupation_candidates_500.csv"
ANSWERS = paths.DATA / "gold" / "llm_occupation_choice_500.csv"
OUTPUT = paths.RESULTS / "occupation_llm_candidates.csv"
MAX_ATTEMPTS = 4
MAX_TOKENS = 100
WORKERS = 8

# System prompt. It says: "You classify Brazilian job ads in the Brazilian Classification of
# Occupations (CBO 2002). Read the title and the description and choose, in the list of
# candidate occupations, the one that best matches the work the hired person will do. The
# occupation follows the function, not the sector of the firm. Always choose an occupation of
# the list. Answer ONLY with a JSON: {cbo: <six-digit code of one of the candidates>}."
SYSTEM_PROMPT = (
    "Você classifica anúncios de vaga brasileiros na Classificação Brasileira de Ocupações (CBO 2002). Leia o título e a "
    "descrição e escolha, na lista de ocupações candidatas, a que melhor corresponde ao trabalho que a pessoa contratada "
    "vai fazer. A ocupação segue a função, não o setor da empresa. Escolha sempre uma ocupação da lista.\n\n"
    'Responda SÓ com um JSON: {"cbo": "<código de 6 dígitos de uma das candidatas>"}.')


def generate_candidates(args):
    """Write the 20 nearest distinct occupations of each gold ad, according to the bi-encoder."""
    biencoder.fix_seeds(args.threads)
    gold_ids = set(llm_direct.read_table(args.gold, "Gold standard").vacancy_id)
    ads, labelled, test_titles = biencoder.coded_census(args)
    ads = ads[ads.vacancy_id.isin(gold_ids)].drop_duplicates("vacancy_id").reset_index(drop=True)
    assert len(ads) == 500
    model = biencoder.load_model(args.model)
    codes, texts = biencoder.candidate_passages(labelled, test_titles, args.structure)
    candidate_embeddings = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                                        show_progress_bar=False)
    similarity = biencoder.encode_ads(ads, model) @ candidate_embeddings.T
    codes = np.array(codes)
    rows = []
    for position in range(len(ads)):
        # Several candidate texts point to the same occupation (official text and dictionary
        # titles): walk down the ranking and keep each code once.
        seen = []
        for index in np.argsort(-similarity[position]):
            if codes[index] not in seen:
                seen.append(codes[index])
                if len(seen) == N_CANDIDATES:
                    break
        rows.append({"vacancy_id": ads.vacancy_id[position], "candidates": ";".join(seen)})
    args.candidates.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.candidates, index=False, encoding="utf-8-sig")
    print("candidate lists written:", len(rows))


def ask(api, ad, occupations):
    """One request for one ad, retried up to four times; the code must be in the list."""
    import classify   # shared configuration of the model call (model name, pinned provider)

    listed = ad.candidates.split(";")
    lines = "\n".join(f"{code} | {occupations.title[code]} | Família: {occupations.family_title[code]}"
                      for code in listed)
    # The list is appended to the ad under the heading "Candidate occupations (code | title | family)".
    message = llm_direct.user_message(ad) + f"\n\nOcupações candidatas (código | título | família):\n{lines}"
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = api.chat.completions.create(
                model=classify.MODEL, temperature=0.0, max_tokens=MAX_TOKENS, extra_body=classify.EXTRA_BODY,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": message}])
            answer = json.loads(re.search(r"\{.*?\}", response.choices[0].message.content, re.S).group(0))
            code = re.sub(r"\D", "", str(answer.get("cbo", "")))
            if code not in listed:
                raise ValueError(f"code outside the list: {answer.get('cbo')}")
            return {"vacancy_id": ad.vacancy_id, "cbo": code, "position": listed.index(code) + 1,
                    "input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens,
                    "error": ""}
        except Exception as exc:  # noqa: BLE001  (network, rate limit, malformed answer: all retried)
            error = str(exc)[:200]
            time.sleep(2 * (attempt + 1))
    return {"vacancy_id": ad.vacancy_id, "cbo": "", "position": 0, "input_tokens": 0, "output_tokens": 0,
            "error": error}


def run(args):
    """Ask the model to choose for every gold ad and save the choices. CALLS THE PAID API."""
    import classify

    candidates = llm_direct.read_table(args.candidates, "Candidate lists")
    ads = llm_direct.read_gold_ads(args.ads, args.gold).merge(candidates, on="vacancy_id")
    assert len(ads) == 500
    complete = args.limit is None
    if not complete:
        ads = ads.head(args.limit)
    occupations = area_map.load_occupations(args.structure).set_index("cbo")
    api = classify.client()

    def ask_one(ad):
        return ask(api, ad, occupations)

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = pd.DataFrame(list(pool.map(ask_one, list(ads.itertuples()))))
    if complete:   # a trial with --limit is printed, never saved
        args.answers.parent.mkdir(parents=True, exist_ok=True)
        answers.to_csv(args.answers, index=False, encoding="utf-8-sig")
    print(f"ads: {len(answers)} | with a failed request: {(answers.error != '').sum()} | "
          f"tokens in/out: {answers.input_tokens.sum()}/{answers.output_tokens.sum()}")
    print("position chosen:", answers.position.astype(int).value_counts().sort_index().to_dict())
    print(answers.error[answers.error != ""].head(3).tolist())


def evaluate(args):
    """Build the aggregate table from the saved choices (no API call)."""
    frame, occupations = llm_direct.load_gold_with_coder(args)
    choices = llm_direct.read_table(args.answers, "Saved choices of the model")
    choices = choices[["vacancy_id", "cbo", "position"]].rename(columns={"cbo": "list_cbo"})
    candidates = llm_direct.read_table(args.candidates, "Candidate lists")
    form = llm_direct.read_table(args.form_answers, "Saved answers of llm_direct.py")
    form = form[["vacancy_id", "area"]].rename(columns={"area": "llm_form_area"})
    frame = frame.merge(choices, on="vacancy_id").merge(candidates, on="vacancy_id").merge(form, on="vacancy_id")
    assert len(frame) == 500

    covered = frame.covered.values
    frame["list_area"] = frame.list_cbo.map(occupations.area).fillna(area_map.NO_AREA)
    # Hybrid: the coder where the title is covered; the LLM with the list for the rest.
    frame["hybrid_area"] = np.where(covered, frame.coder_area, frame.list_area)
    # Ceiling: could any choice from the list have given the right area?
    frame["ceiling_area"] = [
        area if area in {occupations.area[code] for code in listed.split(";")} else area_map.NO_AREA
        for area, listed in zip(frame.area, frame.candidates)]
    frame["first_candidate_area"] = frame.candidates.str[:6].map(occupations.area)
    coder_code = np.where(frame.coder_cbo != "", frame.coder_cbo, frame.coder_biencoder)
    list_it = frame.list_cbo.map(occupations.it_occupation).fillna(False).astype(bool)
    frame["list_it"] = list_it.map({True: "sim", False: "nao"})
    frame["hybrid_it"] = np.where(covered, frame.coder_it, frame.list_it)

    samples = llm_direct.bootstrap_samples(frame)
    weights = frame.weight.values

    def right(reference, column):
        return (frame[reference].values == frame[column].values).astype(float)

    def line(values, mask):
        return llm_direct.summarise(values, mask, weights, samples)

    everything = np.ones(len(frame), bool)
    rows = []
    for slice_name, mask in (("all", everything), ("code kept by the coder", covered),
                             ("code not kept (bi-encoder only)", ~covered)):
        for label, column in (("Frozen coder", "coder_area"),
                              ("LLM with list of candidates", "list_area"),
                              ("Dictionary + LLM with list", "hybrid_area"),
                              ("LLM, codebook question (no code)", "llm_form_area"),
                              ("First candidate of the bi-encoder", "first_candidate_area"),
                              ("Ceiling: right area among the candidates", "ceiling_area")):
            rows.append({"measure": "area", "slice": slice_name, "instrument": label,
                         **line(right("area", column), mask)})
        for label, column in (("LLM with list - coder", "list_area"),
                              ("Dictionary + LLM with list - coder", "hybrid_area")):
            rows.append({"measure": "area, paired difference", "slice": slice_name, "instrument": label,
                         **line(right("area", column) - right("area", "coder_area"), mask)})
    for label, column in (("Frozen coder", "coder_it"), ("LLM with list of candidates", "list_it"),
                          ("Dictionary + LLM with list", "hybrid_it")):
        rows.append({"measure": "IT function", "slice": "all", "instrument": label,
                     **line(right("it_function", column), everything)})

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8-sig")
    sys.stdout.reconfigure(encoding="utf-8")
    print(table.to_string(index=False))
    same_family = frame.list_cbo.str[:4] == pd.Series(coder_code).str[:4]
    first = (frame.position == "1").values
    print(f"\nno valid answer: {int((frame.list_cbo == '').sum())} | same code as the coder: "
          f"{int((frame.list_cbo == coder_code).sum())} of 500; same family: {int(same_family.sum())}")
    print(f"chose the first candidate: {int(first.sum())} | among the titles not covered: "
          f"{int((first & ~covered).sum())} of {int((~covered).sum())}")
    print(f"saved: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("candidates", "run", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--gold", type=Path, default=paths.GOLD)
        command.add_argument("--candidates", type=Path, default=CANDIDATES)
        if name == "candidates":
            biencoder.add_model_arguments(command)
            continue
        command.add_argument("--structure", type=Path, default=area_map.STRUCTURE_DIR)
        command.add_argument("--answers", type=Path, default=ANSWERS)
        if name == "run":
            command.add_argument("--ads", type=Path, default=paths.GOLD_ADS)
            command.add_argument("--limit", type=int, default=None,
                                 help="trial with the first N ads; nothing is saved")
        else:
            command.add_argument("--form-answers", type=Path, default=llm_direct.ANSWERS)
            command.add_argument("--coder", type=Path, default=llm_direct.CODER_OUTPUT)
            command.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"candidates": generate_candidates, "run": run, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
