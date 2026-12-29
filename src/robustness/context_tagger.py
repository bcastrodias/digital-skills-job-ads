"""Context tagger: a small token-classification model that marks digital-skill spans in an ad.

The tagger is NOT part of the production system, which uses the LLM of ``classify.py``.
It exists for one robustness test (``withheld_technology.py``, paper Section 5.3 and
Table S3). That test asks what happens when a technology appears that the system has
never seen. An LLM cannot be made to forget a technology, but a small model trained from
scratch on controlled data can simply never be shown it. The tagger is that small model:
it reads the context around each word, as the LLM does, and its training data can be
filtered.

Specification
-------------
* Architecture: BERT-base encoder with a token-classification head, three labels
  (O, B-SKILL, I-SKILL). Only the first word piece of each word is labelled.
* Base checkpoint: ``neuralmind/bert-base-portuguese-cased`` (BERTimbau base, pre-trained
  on Brazilian web text collected up to 2020).
* Unit: a segment of up to 45 consecutive words of "title . description", at most 96
  word pieces.
* Stage 1, silver labels from an earlier LLM extraction. Source: skill terms that an LLM
  had extracted from census ads in an earlier phase of the project, located back in the
  text of the same ad as whole words. A term is a positive unless the dictionary marks
  it as not digital. 12,000 ads of the construction part (9,000 with at least one
  mention and 3,000 without); all 13,133 segments with a mention plus the same number
  without (up to 70% "hard" negatives, i.e. segments that contain a dictionary term
  nobody extracted): 26,266 segments. (Counts of the tagger used in the paper. The
  dictionary decides which extracted terms are not digital; with the later version
  shipped here the same recipe selects 13,172 + 13,172.) 2 epochs, batch 32, AdamW,
  learning rate 4e-5, weight decay 0.01, linear warm-up over 6% of the steps then linear decay, gradient
  clipping at 1.0, seed 20261117.
* Stage 2, adjustment to the codebook. Source: 1,500 ads of the construction part
  annotated in the format of the annotators' codebook by language-model agents, 20% of
  them (by hash) held out. Starting from the stage-1 weights: 2,962 segments of 1,168
  ads (1,185 with an annotated term, 1.5 negatives per positive, hard ones first).
  3 epochs, learning rate 3e-5, seed 20261119, other settings as in stage 1.

None of the training labels is human annotation: both sources were produced by language
models. Ads of the reserved part (gold standard and pilot samples) and of the test part
never enter the training (``sampling/partition.py``).

Inputs (none is shipped in the repository):
  ``--census``       CSV of the census: vacancy_id, title, description
                     (default ``data/census/ads.csv``).
  ``--mentions``     one or more CSVs with ``vacancy_id`` and ``skills`` (``;``-separated
                     terms returned by the earlier LLM extraction, empty when none). When
                     an ad is in several files the first file wins
                     (default ``data/tagger/silver_mentions.csv``).
  ``--annotations``  CSV with ``vacancy_id, title, description, skills``: the 1,500 ads
                     annotated in the codebook format by model agents
                     (default ``data/tagger/codebook_format_annotations.csv``).
  ``--reserved`` / ``--extra-reserved``  reserved ads, see ``sampling/partition.py``.
Outputs: two model folders, ``models/context_tagger_stage1`` and ``models/context_tagger``.

Run, from the repository root (several hours on a CPU; nothing is moved to a GPU):

    python src/robustness/context_tagger.py train

Requires torch and transformers. Paid model API: not used.
"""
import argparse
import hashlib
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dictionary  # noqa: E402
import paths  # noqa: E402
from sampling import partition  # noqa: E402

BASE_CHECKPOINT = "neuralmind/bert-base-portuguese-cased"

# Stage 1.
SEED = 20261117
MAX_WORD_PIECES = 96
BATCH_SIZE = 32
STAGE1_EPOCHS = 2
STAGE1_LEARNING_RATE = 4e-5
SEGMENT_WORDS = 45
ADS_WITH_MENTION = 9000          # construction ads with a mention; a third as many without
NEGATIVES_PER_POSITIVE = 1.0
HARD_NEGATIVE_SHARE = 0.7
TEST_SHARE = 0.15                # test ads selected alongside, as a share of ADS_WITH_MENTION

# Stage 2.
STAGE2_SEED = 20261119
STAGE2_EPOCHS = 3
STAGE2_LEARNING_RATE = 3e-5
STAGE2_NEGATIVES_PER_POSITIVE = 1.5

MAX_TERM_WORDS = 6
EXPIRED_MARK = "não está mais disponível"   # "is no longer available": the ad page had expired

MODELS = paths.ROOT / "models"
DEFAULT_STAGE1 = MODELS / "context_tagger_stage1"
DEFAULT_TAGGER = MODELS / "context_tagger"
DEFAULT_MENTIONS = paths.DATA / "tagger" / "silver_mentions.csv"
DEFAULT_ANNOTATIONS = paths.DATA / "tagger" / "codebook_format_annotations.csv"


def require(file, what):
    """Stop with a clear message when an input that is not shipped is missing."""
    if not Path(file).exists():
        raise SystemExit(f"{what} not found: {file}. It is not shipped in the repository; see the module docstring.")


def set_seeds():
    """Fix every random generator and ask torch for deterministic algorithms."""
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    # The number of threads can change the last digits of floating-point sums.
    torch.set_num_threads(int(os.environ.get("NTHREADS", "16")))


# --------------------------------------------------------------------------- text and labels

def words(text):
    """Words of the original text, each with its normalised form (a list of tokens).

    The normalisation is the one of the dictionary, so a word such as "Node.js," and the
    dictionary term "node.js" meet. Words that normalise to nothing are dropped.
    """
    result = []
    for word in re.findall(r"\S+", text):
        normalised = dictionary.normalise(word)
        if normalised:
            result.append((word, normalised.split()))
    return result


def tag_words(word_list, terms):
    """Label of each word (0 = O, 1 = B, 2 = I) for the normalised terms present.

    Longer terms are placed first and a word already labelled is never relabelled, so
    "power bi" wins over "bi".
    """
    sequence, owner = [], []
    for position, (_, normalised_tokens) in enumerate(word_list):
        sequence += normalised_tokens
        owner += [position] * len(normalised_tokens)
    tags = [0] * len(word_list)
    for term in sorted({t for t in terms if t}, key=lambda t: -len(t.split())):
        term_tokens = term.split()
        for start in range(len(sequence) - len(term_tokens) + 1):
            if sequence[start:start + len(term_tokens)] == term_tokens:
                covered = sorted(set(owner[start:start + len(term_tokens)]))
                if all(tags[w] == 0 for w in covered):
                    tags[covered[0]] = 1
                    for w in covered[1:]:
                        tags[w] = 2
    return tags


def segments(vacancy_id, text, terms, index):
    """Cut one ad into training segments of up to SEGMENT_WORDS words.

    ``hard`` marks a segment that contains a single word known to the dictionary: when
    such a segment has no positive label it is a hard negative (a known term in a context
    where it was not listed as a skill).
    """
    word_list = words(text)
    tags = tag_words(word_list, terms)
    for start in range(0, len(word_list), SEGMENT_WORDS):
        piece = word_list[start:start + SEGMENT_WORDS]
        piece_tags = tags[start:start + SEGMENT_WORDS]
        hard = any(" ".join(normalised_tokens) in index for _, normalised_tokens in piece)
        yield {"vacancy_id": vacancy_id, "words": [word for word, _ in piece], "tags": piece_tags,
               "positive": any(piece_tags), "hard": hard}


def contains_any(segment, terms):
    """True when the normalised text of the segment contains one of the terms as whole words."""
    text = " " + " ".join(token for word in segment["words"] for token in dictionary.normalise(word).split()) + " "
    return any(f" {term} " in text for term in terms)


def match(a, b):
    """Two normalised terms match when one contains the other as whole words."""
    return f" {a} " in f" {b} " or f" {b} " in f" {a} "


def digital_or_unknown(group):
    """True for a term with no dictionary entry or with at least one group that is digital."""
    return group == "" or any(part != paths.NOT_DIGITAL for part in group.split("|"))


# --------------------------------------------------------------------------- data

def dictionary_index(entries):
    """Dictionary entries of up to six words, used to flag hard negatives."""
    return {term: value for term, value in entries.items() if len(term.split()) <= MAX_TERM_WORDS}


def load_ads(census_file, identifiers=None):
    """Census ads (vacancy_id, title, description), one row per ad, without expired pages."""
    require(census_file, "Census file")
    census = pd.read_csv(census_file, usecols=["vacancy_id", "title", "description"], dtype=str).fillna("")
    census = census.drop_duplicates("vacancy_id")
    if identifiers is not None:
        census = census[census["vacancy_id"].isin(identifiers)]
    return census[~census["description"].str.contains(EXPIRED_MARK, regex=False)]


def ads_with_extraction(mention_files):
    """Identifiers of every ad the earlier LLM extraction processed, with or without skills."""
    identifiers = set()
    for file in mention_files:
        require(file, "Mentions file")
        identifiers |= set(pd.read_csv(file, usecols=["vacancy_id"], dtype=str)["vacancy_id"])
    return identifiers


def load_mentions(mention_files, reserved, parts):
    """One row per (ad, term) of the earlier LLM extraction, for ads of the given parts.

    These mentions are a provisional reference produced by a language model: the model
    also errs and omits. Ads of the reserved part never enter.
    """
    seen, frames = set(), []
    for file in mention_files:
        require(file, "Mentions file")
        frame = pd.read_csv(file, usecols=["vacancy_id", "skills"], dtype=str).dropna()
        frame = frame[~frame["vacancy_id"].isin(seen)].drop_duplicates("vacancy_id")
        seen |= set(frame["vacancy_id"])
        frames.append(frame)
    mentions = pd.concat(frames)
    mentions = mentions.assign(term=mentions["skills"].str.split(";")).explode("term")
    mentions["term"] = mentions["term"].str.strip()
    mentions["term_norm"] = mentions["term"].map(dictionary.normalise)
    mentions = mentions[mentions["term_norm"] != ""].drop_duplicates(["vacancy_id", "term_norm"])
    mentions = mentions[partition.mark(mentions, reserved).isin(parts)]
    return mentions[["vacancy_id", "term", "term_norm"]].reset_index(drop=True)


def stage1_data(entries, mention_files, census_file, reserved):
    """Ads and silver labels of stage 1.

    Returns ``(ads, terms per ad, dictionary index, identifiers of the test ads)``. The
    ads are 9,000 of the construction part with a mention and 3,000 without, plus 1,350
    and 450 of the test part, which are selected here only so that they are never used
    for training.
    """
    index = dictionary_index(entries)
    mentions = load_mentions(mention_files, reserved, [partition.CONSTRUCTION, partition.TEST])
    groups = mentions["term_norm"].map(lambda term: entries.get(term, ("", ""))[1])
    mentions = mentions[groups.map(digital_or_unknown)]
    terms_per_ad = mentions.groupby("vacancy_id")["term_norm"].agg(set)
    ads = load_ads(census_file, ads_with_extraction(mention_files))
    ads = ads.assign(part=partition.mark(ads, reserved))
    generator = np.random.default_rng(SEED)
    selected = []
    for part_name, n in ((partition.CONSTRUCTION, ADS_WITH_MENTION), (partition.TEST, int(ADS_WITH_MENTION * TEST_SHARE))):
        in_part = ads[ads["part"] == part_name]
        with_mention = in_part[in_part["vacancy_id"].isin(terms_per_ad.index)]
        without_mention = in_part[~in_part["vacancy_id"].isin(terms_per_ad.index)]
        selected.append(with_mention.iloc[generator.permutation(len(with_mention))[:n]])
        selected.append(without_mention.iloc[generator.permutation(len(without_mention))[:n // 3]])
    ads = pd.concat(selected)
    test_ids = set(ads[ads["part"] == partition.TEST]["vacancy_id"])
    return ads, terms_per_ad, index, test_ids


def in_validation(vacancy_id):
    """Fixed 20% of the stage-2 ads (by hash) that are held out of the training."""
    digest = hashlib.sha256(f"{STAGE2_SEED}:conf:{vacancy_id}".encode()).hexdigest()
    return int(digest[:8], 16) % 5 == 0


def stage2_ads(annotations_file, reserved):
    """The ads annotated in the codebook format by model agents, with their normalised terms."""
    require(annotations_file, "Annotations file")
    ads = pd.read_csv(annotations_file, dtype=str).fillna("")
    if not (partition.mark(ads, reserved) == partition.CONSTRUCTION).all():
        raise ValueError("every stage-2 ad must belong to the construction part")
    ads["reference"] = ads["skills"].map(
        lambda skills: [term for term in (dictionary.normalise(part) for part in skills.split(";")) if term])
    ads["validation"] = ads["vacancy_id"].map(in_validation)
    return ads


def stage2_segments(ads, index):
    """Segments of the stage-2 ads, labelled with the terms the annotating agents copied."""
    result, located, total = [], 0, 0
    for ad in ads.itertuples():
        text = f"{ad.title} . {ad.description}"
        word_list = words(text)
        sequence = " " + " ".join(token for _, tokens in word_list for token in tokens) + " "
        for term in ad.reference:
            total += 1
            located += f" {term} " in sequence
        result += list(segments(ad.vacancy_id, text, set(ad.reference), index))
    print(f"annotated terms located in the text: {located}/{total} ({located / max(total, 1):.1%})", flush=True)
    return result


# --------------------------------------------------------------------------- training

def train_token_classifier(training_segments, base, output, epochs, learning_rate, seed, label):
    """Fine-tune ``base`` on the segments and save model and tokenizer to ``output``."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForTokenClassification.from_pretrained(base, num_labels=3)
    inputs = tokenizer([s["words"] for s in training_segments], is_split_into_words=True, truncation=True,
                       max_length=MAX_WORD_PIECES, padding="max_length", return_tensors="pt")
    # -100 is ignored by the loss: only the first word piece of each word carries a label.
    labels = torch.full(inputs["input_ids"].shape, -100)
    for row, segment in enumerate(training_segments):
        previous_word = None
        for column, word in enumerate(inputs.word_ids(row)):
            if word is not None and word != previous_word:
                labels[row, column] = segment["tags"][word]
            previous_word = word
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = epochs * ((len(training_segments) + BATCH_SIZE - 1) // BATCH_SIZE)

    def schedule(step):
        """Linear warm-up over the first 6% of the steps, then linear decay to zero."""
        warm_up = min(1.0, (step + 1) / (0.06 * total_steps))
        decay = max(0.0, (total_steps - step) / total_steps)
        return warm_up * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule)
    model.train()
    step, started = 0, time.time()
    for epoch in range(epochs):
        # The order of each epoch has its own generator, so it does not depend on dropout draws.
        order = torch.randperm(len(training_segments), generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, len(training_segments), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            output_batch = model(input_ids=inputs["input_ids"][batch], attention_mask=inputs["attention_mask"][batch],
                                 labels=labels[batch])
            output_batch.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            optimiser.zero_grad()
            step += 1
            if step % 50 == 0:
                minutes = (time.time() - started) / 60
                print(f"[{label}] epoch {epoch + 1} step {step}/{total_steps} loss {output_batch.loss.item():.3f} "
                      f"({minutes:.0f} min)", flush=True)
    Path(output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)


def train(entries, mention_files, census_file, annotations_file, reserved, stage1_output, stage2_output,
          withheld_terms=frozenset()):
    """Train the two stages. ``entries`` is the evaluation version of the dictionary.

    With ``withheld_terms`` every segment whose text contains one of those terms, labelled
    or not, is discarded from both stages: the model never sees the terms, neither as a
    positive nor as a negative. Everything else is the same recipe, with the same seeds.
    """
    # Stage 1: silver labels from the earlier LLM extraction.
    set_seeds()
    ads, terms_per_ad, index, test_ids = stage1_data(entries, mention_files, census_file, reserved)
    all_segments = [segment
                    for vacancy_id, title, description in zip(ads["vacancy_id"], ads["title"], ads["description"])
                    if vacancy_id not in test_ids
                    for segment in segments(vacancy_id, f"{title} . {description}", terms_per_ad.get(vacancy_id, set()), index)]
    n_before = len(all_segments)
    if withheld_terms:
        all_segments = [segment for segment in all_segments if not contains_any(segment, withheld_terms)]
        print(f"stage 1: {n_before - len(all_segments)} of {n_before} segments discarded for containing a withheld term",
              flush=True)
    positives = [s for s in all_segments if s["positive"]]
    negatives = [s for s in all_segments if not s["positive"]]
    hard = [s for s in negatives if s["hard"]]
    random.shuffle(hard)
    easy = [s for s in negatives if not s["hard"]]
    random.shuffle(easy)
    n_negatives = int(len(positives) * NEGATIVES_PER_POSITIVE)
    n_hard = int(n_negatives * HARD_NEGATIVE_SHARE)
    training = positives + hard[:n_hard] + easy[:n_negatives - min(len(hard), n_hard)]
    random.shuffle(training)
    print(f"stage 1: training on {len(training)} segments ({len(positives)} with a mention) "
          f"from {len(ads) - len(test_ids)} ads", flush=True)
    train_token_classifier(training, BASE_CHECKPOINT, stage1_output, STAGE1_EPOCHS, STAGE1_LEARNING_RATE, SEED, "stage 1")

    # Stage 2: adjustment to the codebook, starting from the stage-1 weights.
    set_seeds()
    random.seed(STAGE2_SEED)
    annotated = stage2_ads(annotations_file, reserved)
    all_segments = stage2_segments(annotated[~annotated["validation"]], index)
    n_before = len(all_segments)
    if withheld_terms:
        all_segments = [segment for segment in all_segments if not contains_any(segment, withheld_terms)]
        print(f"stage 2: {n_before - len(all_segments)} of {n_before} segments discarded", flush=True)
    positives = [s for s in all_segments if s["positive"]]
    negatives = [s for s in all_segments if not s["positive"]]
    random.shuffle(negatives)
    hard = [s for s in negatives if s["hard"]]
    easy = [s for s in negatives if not s["hard"]]
    # Negatives: the hard ones first (a dictionary term that the annotation did not copy), then easy ones.
    n_negatives = int(len(positives) * STAGE2_NEGATIVES_PER_POSITIVE)
    training = positives + hard[:n_negatives] + easy[:max(0, n_negatives - len(hard))]
    random.shuffle(training)
    print(f"stage 2: training on {len(training)} segments ({len(positives)} with an annotated term) "
          f"from {(~annotated['validation']).sum()} ads", flush=True)
    train_token_classifier(training, stage1_output, stage2_output, STAGE2_EPOCHS, STAGE2_LEARNING_RATE, STAGE2_SEED,
                           "stage 2")


# --------------------------------------------------------------------------- inference

class HalfPrecisionGpuModel:
    """Run a model on the GPU in half precision and hand the logits back in float32 on the CPU."""

    def __init__(self, model):
        self.model = model.eval().cuda().half()

    def __call__(self, **inputs):
        output = self.model(**{name: tensor.cuda() for name, tensor in inputs.items()})
        output.logits = output.logits.float().cpu()
        return output


def load_tagger(folder, gpu_half_precision=False):
    """Load a trained tagger. Returns ``(model, tokenizer)``."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    if not Path(folder).exists():
        raise SystemExit(f"Tagger not found: {folder}. Model weights are not shipped; train them first.")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForTokenClassification.from_pretrained(folder).eval()
    if gpu_half_precision:
        model = HalfPrecisionGpuModel(model)
    return model, tokenizer


def tagged_spans(text, model, tokenizer, batch_size=64):
    """Normalised spans that the tagger marks as a skill in the text, in order of appearance."""
    import torch

    word_list = words(text)
    blocks = [word_list[start:start + SEGMENT_WORDS] for start in range(0, len(word_list), SEGMENT_WORDS)]
    result = []
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            batch = blocks[start:start + batch_size]
            inputs = tokenizer([[word for word, _ in block] for block in batch], is_split_into_words=True,
                               truncation=True, max_length=MAX_WORD_PIECES, padding=True, return_tensors="pt")
            predictions = model(**inputs).logits.argmax(-1)
            for row, block in enumerate(batch):
                # Label of each word = prediction on its first word piece.
                word_tags, previous_word = {}, None
                for column, word in enumerate(inputs.word_ids(row)):
                    if word is not None and word != previous_word:
                        word_tags[word] = int(predictions[row, column])
                    previous_word = word
                # Join B/I runs into spans. An I with no open span starts one; the extra
                # iteration past the last word closes a span that reaches the end.
                current = []
                for position in range(len(block) + 1):
                    tag = word_tags.get(position, 0) if position < len(block) else 0
                    if tag == 2 and current:
                        current += block[position][1]
                        continue
                    if current:
                        result.append(" ".join(current))
                        current = []
                    if tag in (1, 2):
                        current = list(block[position][1])
    return result


def main():
    parser = argparse.ArgumentParser(description="Train the context tagger (two stages).")
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--census", type=Path, default=paths.CENSUS_ADS)
    parser.add_argument("--mentions", type=Path, nargs="+", default=[DEFAULT_MENTIONS])
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--stage1-output", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--output", type=Path, default=DEFAULT_TAGGER)
    partition.add_arguments(parser)
    arguments = parser.parse_args()
    for file, what in ((arguments.census, "Census file"), (arguments.annotations, "Annotations file")):
        require(file, what)
    for file in arguments.mentions:
        require(file, "Mentions file")

    reserved = partition.reserved_from_arguments(arguments)
    entries = dictionary.load(evaluation_version=True)
    train(entries, arguments.mentions, arguments.census, arguments.annotations, reserved,
          arguments.stage1_output, arguments.output)


if __name__ == "__main__":
    main()
