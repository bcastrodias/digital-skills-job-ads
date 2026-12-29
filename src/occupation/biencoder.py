"""Fine-tuned bi-encoder: ad (title + start of the description) -> occupation (CBO 2002).

Second step of the occupation coder (Section 4.4 of the paper). Titles that the dictionary
(title_dictionary.py) does not resolve are compared with the official text of ALL 2,725
occupations of the CBO (title, synonyms and family), so the coder can return occupations
that are rare or absent from the training examples. The ad receives the occupation of the
most similar candidate text.

Base model: intfloat/multilingual-e5-base, fine-tuned with MultipleNegativesRankingLoss on
pairs (ad, official text of its occupation), with no two equal occupations in one batch.
The training labels are the exact matches of the title dictionary on the construction part
of the census; the dictionary entries were coded by LLM agents, so the labels are NOT human
annotation. A fixed list of test titles is held out of training and of the candidate texts.
Reserved ads (the samples of human annotation) never enter training. After training the
weights are frozen and inference runs on CPU with fixed seeds.

Inputs (none of them shipped in the repository)
  --census, --reserved, --entries, --structure   see title_dictionary.py
  --test-titles  held-out normalised titles, one per line.
                 Default: data/occupation/test_titles.txt.
  --model        folder of the fine-tuned model. Default: models/occupation_biencoder/.

Run from the repository root:
  python src/occupation/biencoder.py train
      fine-tunes the model (hours on CPU) and then runs ``evaluate``
  python src/occupation/biencoder.py evaluate
      accuracy on the held-out titles and the similarity cut-off that keeps family accuracy
      at 90% or more. The reference labels come from the title dictionary: the result is
      SIMULATED BY MODELS, not measured against human annotation
  python src/occupation/biencoder.py predict --ids data/gold/gold_standard_500.csv --output FILE
      runs the coder (dictionary first, bi-encoder for the rest) on the listed ads of the census
Does not call the model API.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import area_map  # noqa: E402
import title_dictionary as td  # noqa: E402

MODEL_DIR = paths.ROOT / "models" / "occupation_biencoder"
TEST_TITLES = area_map.OCCUPATION_DATA / "test_titles.txt"
BASE_MODEL = "intfloat/multilingual-e5-base"

SEED = 20261117             # seed of training, shuffles and inference
MAX_LENGTH = 128            # tokens read from each text
BATCH_SIZE = 64
EPOCHS = 2
LEARNING_RATE = 2e-5
PER_OCCUPATION = 40         # at most this many training ads per occupation
DESCRIPTION_CHARS = 500     # characters of the description appended to the title
MAX_SYNONYMS = 10           # official synonyms written in the text of an occupation
DEFAULT_THREADS = 16


def fix_seeds(threads=DEFAULT_THREADS):
    """Make training and inference repeatable on CPU."""
    import torch   # imported here so that scripts that only need the constants stay light

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


def query_text(title, description):
    """Text of an ad as the model reads it. "query: " is the prefix the E5 models expect."""
    return f"query: {title} | {str(description)[:DESCRIPTION_CHARS]}"


def occupation_passages(structure_dir=area_map.STRUCTURE_DIR):
    """Official text of every occupation: title, up to ten synonyms and the family title.

    Returns (codes, texts) in the order of the official occupation file. The texts are in
    Portuguese ("Sinônimos" = synonyms, "Família" = family) because the ads are.
    """
    occupations = area_map.load_occupations(structure_dir)
    synonyms = area_map.read_structure("Sinonimo", structure_dir)
    synonyms.columns = ["cbo", "synonym"]
    synonyms_of = (synonyms.assign(synonym=synonyms.synonym.str.strip())
                   .groupby("cbo").synonym.agg(lambda values: "; ".join(list(values)[:MAX_SYNONYMS])))
    texts = [f"passage: {title}. Sinônimos: {synonyms_of.get(code, '')}. Família: {family}"
             for code, title, family in zip(occupations.cbo, occupations.title, occupations.family_title)]
    return list(occupations.cbo), texts


def candidate_passages(labelled, test_titles, structure_dir=area_map.STRUCTURE_DIR):
    """Texts an ad is compared with: every occupation plus the dictionary titles.

    The dictionary titles come from the construction part only and exclude the held-out test
    titles. Each one carries the code the dictionary gives it, so several candidate texts may
    point to the same occupation. Returns (codes, texts).
    """
    codes, texts = occupation_passages(structure_dir)
    occupations = area_map.load_occupations(structure_dir).set_index("cbo")
    usable = (~labelled.norm.isin(test_titles) & (labelled.part == "construction")
              & labelled.cbo.isin(occupations.index))
    titles = labelled[usable].drop_duplicates("norm")
    title_texts = [f"passage: {norm}. Família: {occupations.family_title[code]}"
                   for norm, code in zip(titles.norm, titles.cbo)]
    return codes + list(titles.cbo), texts + title_texts


def read_test_titles(path=TEST_TITLES):
    """The held-out normalised titles (one per line)."""
    td.require(path, "List of held-out test titles")
    return set(Path(path).read_text(encoding="utf-8").split("\n"))


def coded_census(args):
    """Census with the dictionary applied.

    Returns (ads, labelled, test_titles): all ads with the columns part, norm, cbo and layer;
    the ads outside the reserved part whose title the dictionary resolves exactly to a code
    (the labelled examples); and the held-out titles.
    """
    ads, lexicon, entries, _ = td.load_census(args.census, args.reserved, args.structure, args.entries)
    ads = td.code_ads(ads, lexicon, entries)
    exact = ads.layer.isin(td.EXACT_LAYERS) & (ads.cbo != td.GENERIC) & (ads.cbo != "")
    labelled = ads[(ads.part != "reserved") & exact].copy()   # samples of human annotation never enter
    return ads, labelled, read_test_titles(args.test_titles)


def load_model(model_dir):
    """Load the fine-tuned model on CPU."""
    from sentence_transformers import SentenceTransformer
    td.require(model_dir, "Fine-tuned bi-encoder")
    return SentenceTransformer(str(model_dir), device="cpu")


def train(args):
    """Fine-tune the base model on the labelled ads of the construction part."""
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    try:
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:   # location of the class in other releases of the library
        from sentence_transformers.training_args import BatchSamplers

    fix_seeds(args.threads)
    _, labelled, test_titles = coded_census(args)
    codes, texts = occupation_passages(args.structure)
    text_of = dict(zip(codes, texts))
    usable = ~labelled.norm.isin(test_titles) & labelled.cbo.isin(text_of) & (labelled.part == "construction")
    pairs = labelled[usable].sample(frac=1, random_state=SEED)
    # Frequent occupations would dominate the batches: keep at most PER_OCCUPATION ads of each.
    pairs = pairs[pairs.groupby("cbo").cumcount() < PER_OCCUPATION]
    print(f"training: {len(pairs)} pairs, {pairs.cbo.nunique()} occupations, {pairs.norm.nunique()} titles",
          flush=True)
    dataset = Dataset.from_dict({
        "anchor": [query_text(title, description) for title, description in zip(pairs.title, pairs.description)],
        "positive": [text_of[code] for code in pairs.cbo],
    })
    model = SentenceTransformer(BASE_MODEL, device="cpu")
    model.max_seq_length = MAX_LENGTH
    # NO_DUPLICATES keeps two ads of the same occupation out of one batch: with in-batch
    # negatives, the text of the same occupation would otherwise count as a wrong answer.
    # warmup_steps is written as a fraction (0.06), as in the run reported in the paper.
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.model / "_checkpoints"), num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, warmup_steps=0.06,
        seed=SEED, data_seed=SEED, use_cpu=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=25, save_strategy="no", report_to=[])
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=dataset,
                                         loss=losses.MultipleNegativesRankingLoss(model))
    trainer.train()
    model.save(str(args.model))
    evaluate(args)


def encode_ads(ads, model, batch_size=128):
    """Normalised embeddings of the ads (title + start of the description)."""
    queries = [query_text(title, description) for title, description in zip(ads.title, ads.description)]
    return model.encode(queries, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                        show_progress_bar=False)


def predict_frame(ads, model, candidate_embeddings, codes, batch_size=128):
    """Nearest candidate of each ad.

    Returns (code of the nearest candidate, its cosine similarity, margin over the second).
    """
    similarity = encode_ads(ads, model, batch_size) @ candidate_embeddings.T
    top_two = np.argsort(-similarity, 1)[:, :2]
    rows = np.arange(len(similarity))
    first = similarity[rows, top_two[:, 0]]
    second = similarity[rows, top_two[:, 1]]
    return [codes[index] for index in top_two[:, 0]], first, first - second


def accuracy_curve(test, score, name, table):
    """Print accuracy and the lowest cut-off of ``score`` with family accuracy of 90% or more.

    The 90% rule was fixed before looking at the result.
    """
    table = table.set_index("cbo")
    family_right = test.predicted.str[:4] == test.cbo.str[:4]
    print(f"[{name}] n={len(test)} | occupation {(test.predicted == test.cbo).mean():.1%} | "
          f"family {family_right.mean():.1%} | "
          f"area {(test.predicted.map(table.area) == test.cbo.map(table.area)).mean():.1%} | "
          f"skill level {(test.predicted.map(table.skill_level) == test.cbo.map(table.skill_level)).mean():.1%}")
    order = np.argsort(-test[score].values)
    running_accuracy = np.cumsum(family_right.values[order]) / np.arange(1, len(test) + 1)
    acceptable = np.where(running_accuracy >= 0.90)[0]
    if len(acceptable):
        last = acceptable.max()
        print(f"  cut-off with family >= 90%: {score} >= {test[score].values[order][last]:.3f} "
              f"-> covers {(last + 1) / len(test):.0%}")
    else:
        print("  no cut-off reaches family >= 90%")


def evaluate(args):
    """Accuracy on ads whose title was held out (at most three ads per title)."""
    fix_seeds(args.threads)
    model = load_model(args.model)
    _, labelled, test_titles = coded_census(args)
    codes, texts = candidate_passages(labelled, test_titles, args.structure)
    candidate_embeddings = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    test = labelled[labelled.norm.isin(test_titles)].sample(frac=1, random_state=SEED)
    test = test[test.groupby("norm").cumcount() < 3].copy()
    test["predicted"], test["similarity"], test["margin"] = predict_frame(test, model, candidate_embeddings, codes)
    print("Reference labels are the codes of the title dictionary: SIMULATED BY MODELS.")
    table = area_map.build_table(args.structure, args.official, args.ladder)
    accuracy_curve(test, "similarity", "held-out titles; candidates = official text + dictionary titles", table)
    test.to_csv(args.model / "test_predictions.csv", index=False, encoding="utf-8-sig")


def predict(args):
    """Run the coder on the ads listed in ``--ids``: dictionary first, bi-encoder for the rest.

    Output columns: vacancy_id, title, part, title_norm, layer, cbo (code of the dictionary,
    empty when the title is not resolved exactly or is GENERICO), cbo_biencoder (nearest
    occupation, only for the ads the dictionary leaves open), similarity, margin, and the
    title, area and IT function of the code the coder returns (cbo, else cbo_biencoder).
    """
    fix_seeds(args.threads)
    td.require(args.ids, "List of ads to code")
    wanted = set(pd.read_csv(args.ids, dtype=str, usecols=["vacancy_id"]).vacancy_id)
    model = load_model(args.model)
    ads, labelled, test_titles = coded_census(args)
    codes, texts = candidate_passages(labelled, test_titles, args.structure)
    candidate_embeddings = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)

    out = ads[ads.vacancy_id.isin(wanted)].drop_duplicates("vacancy_id").reset_index(drop=True)
    open_title = (~out.layer.isin(td.EXACT_LAYERS) | (out.cbo == td.GENERIC)).values
    print(f"ads: {len(out)} | resolved by the dictionary or an official title: {(~open_title).sum()} | "
          f"sent to the bi-encoder: {open_title.sum()}", flush=True)
    out.loc[open_title, "cbo"] = ""
    out["cbo_biencoder"] = ""
    out["similarity"] = np.nan
    out["margin"] = np.nan
    if open_title.any():
        nearest, similarity, margin = predict_frame(out[open_title], model, candidate_embeddings, codes)
        out.loc[open_title, "cbo_biencoder"] = nearest
        out.loc[open_title, "similarity"] = similarity
        out.loc[open_title, "margin"] = margin

    occupations = area_map.load_occupations(args.structure).set_index("cbo")
    returned = out.cbo.where(out.cbo != "", out.cbo_biencoder)
    out["occupation_title"] = returned.map(occupations.title).fillna("")
    out["area"] = returned.map(occupations.area).fillna("")
    out["it_occupation"] = returned.map(occupations.it_occupation).fillna(False)
    out = out.drop(columns=["description"]).rename(columns={"norm": "title_norm"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"saved: {args.output}")


def add_model_arguments(parser):
    """Command-line options shared by the scripts that use the fine-tuned model."""
    td.add_input_arguments(parser)
    parser.add_argument("--test-titles", type=Path, default=TEST_TITLES,
                        help="held-out normalised titles, one per line")
    parser.add_argument("--model", type=Path, default=MODEL_DIR, help="folder of the fine-tuned model")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads used by torch")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "predict"):
        command = commands.add_parser(name)
        add_model_arguments(command)
        if name in ("train", "evaluate"):
            command.add_argument("--official", type=Path, default=area_map.OFFICIAL_TABLE)
            command.add_argument("--ladder", type=Path, default=area_map.LADDER)
        if name == "predict":
            command.add_argument("--ids", type=Path, required=True,
                                 help="CSV with the vacancy_id of the ads to code")
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
