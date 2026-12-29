# LabourDrift: code, gold standard and dictionary

Replication material for *LabourDrift, a system whose skill taxonomy is updated from the texts it classifies:
measuring digital skill demand in Brazilian job advertisements*.

LabourDrift measures the demand for digital skills in online job ads in two stages.

1. **Reading in context.** An open-weights large language model reads each ad with the
   annotators' codebook as its prompt. It returns a level on a five-level ladder and the
   digital skills copied as they are written in the ad.
2. **Updating the dictionary.** The returned terms are looked up in a versioned, two-layer
   dictionary (surface term → canonical skill → group). Terms that the dictionary does not
   know are counted and sent to a review queue; accepted terms enter a new version of the
   dictionary, and past data are reprocessed without reading the ads again.

Three further components keep the results comparable: a frozen occupation coder that
returns an official code, a fixed model configuration, and a reserved sample annotated by
people, which is used to correct the aggregate shares.

The resources built for the evaluation (the gold standard, the dictionary and the result
tables) are referred to as **LabourDrift-BR**. The system has been evaluated on Brazilian
Portuguese only.

Labels are in Brazilian Portuguese, as annotated. The five levels are
`Sem exigência digital` (no digital requirement), `Letramento computacional` (computer
literacy), `Escritório` (office), `Especializado` (specialised) and `Desenvolvimento`
(development).

## Layout

| Path | Content |
|---|---|
| `codebook/codebook_pt.md` | The codebook given to the annotators. The prompt of the model is built from it. |
| `config/model.json` | Model and request parameters of the first stage. |
| `config/system_prompt_pt.txt` | The exact system prompt used in every run of the paper (output of `src/prompt.py`). |
| `data/gold/gold_standard_500.csv` | Gold standard: 500 ads, each labelled by two of four annotators (letters A to D) and adjudicated blind. Level, IT function, occupational area and skills, per annotator and final; sampling stratum and weight. |
| `data/gold/gold_ads_500.csv` | Title, company name, description and publication date of the 500 gold-standard ads, as sent to the model. The company is empty in 51 ads. |
| `data/gold/gold_skill_strings.csv` | The 1,451 strings that name a digital skill in the final labels. |
| `data/gold/model_output_500.csv` | Output of the first stage on the 500 gold-standard ads. |
| `data/dictionary/terms.csv` | Dictionary, first layer: surface term → canonical skill, the version in which the term entered, and whether it belongs to the evaluation version. |
| `data/dictionary/canonical_groups.csv` | Dictionary, second layer: canonical skill → group. |
| `data/dictionary/groups_v04.json` | The 23 groups, with the definition used to code the entries (Portuguese). |
| `data/queue/queue_terms.csv` | The review queue: the 301 unknown terms returned by the model in ten ads or more. |
| `data/queue/simulated/` | Two sets of decisions on the queue. **Simulated by models**, not made by people. |
| `data/gold/coder_output_500.csv`, `data/gold/llm_occupation_*.csv` | Occupation codes of the 500 gold-standard ads: frozen coder, LLM answering directly, candidate lists and LLM choice. |
| `data/occupation/title_dictionary/`, `data/occupation/cbo2002_structure/` | Title dictionary of the occupation coder (normalised title → CBO code, coded by LLM agents) and the official structure files of the CBO 2002. |
| `data/occupation/cbo2002_prefix_isco88.csv` | CBO prefix → ISCO-88, from the R package ocupacoesBR 0.8.2 (MIT licence). |
| `data/occupation/reserved_ids.csv`, `data/sampling/pilot_ids.csv` | Identifiers of the ads kept out of dictionary building, and of the pilot ads removed from the sampling frame. |
| `data/robustness/` | Inputs and saved model answers of the robustness tests (fictitious names, repeatability, withheld technology). |
| `data/census/level_counts.csv` | Number of census ads at each level, as assigned by the model. |
| `data/esco/`, `data/occupation/` | ESCO "Digital" collection in Portuguese; official conversion table CBO 2002 – ISCO-88. |
| `results/` | Result tables behind the numbers of the paper (see `results/README.md`). |
| `src/` | The code (below). |

## Code

Run every script from the repository root. Each file starts with a description of what it
does, which part of the paper it backs, its inputs and outputs, and whether it calls the
model API.

| Script | What it does | Needs |
|---|---|---|
| `src/prompt.py` | Builds the system prompt from the codebook. | repository only |
| `src/classify.py` | First stage: sends ads to the model, writes level and skills. | **paid API** |
| `src/dictionary.py` | Loads the two-layer dictionary; prints its size by group. | repository only |
| `src/harmonise.py` | Maps copied skill strings to canonical skills; isolates unknown terms. | repository only |
| `src/unknown_terms.py` | Second stage: counts unknown terms on the census and builds the queue. | census output |
| `src/dictionary_update.py` | Second stage: effect of one review round on the census and on the gold standard. | census output |
| `src/annotator_agreement.py` | Agreement between annotators (level, IT function, area, skills). | repository only |
| `src/evaluate_gold.py` | Level accuracy, confusion matrix, corrected shares, skill extraction. | repository only |
| `src/esco_coverage.py`, `src/download_esco.py`, `src/text_cleaning.py` | Comparison with the ESCO "Digital" collection. | repository only |
| `src/occupation/` | Frozen occupation coder (title dictionary, fine-tuned retrieval model), the LLM as an alternative coder, conversion to ISCO-88. | see each file |
| `src/robustness/` | Repeatability over runs and days, fictitious tool names, a technology withheld on purpose. | see each file |
| `src/sampling/` | Keyword rules that form the sampling strata; fixed partition of the ads. | census ads |

### Reproducing the tables that need only this repository

```
pip install -r requirements.txt
python src/annotator_agreement.py      # Section 3.5, Appendix A, Table S2
python src/evaluate_gold.py            # Sections 5.1 and 5.6
python src/dictionary.py               # Appendix B, Table B2
python src/prompt.py                   # prints the prompt and checks it against the frozen copy
python -m spacy download pt_core_news_sm
python -c "import nltk; nltk.download('stopwords')"
python src/esco_coverage.py            # ESCO comparison in Section 5.1
```

Expected headline values: the model assigns the adjudicated level to 89.6% of the 500 ads
(86.8 to 92.2; 91.9% weighted; kappa 0.85), where two annotators agree in 73.6%; skill
extraction has precision 91.3%, recall 73.2% and F1 81.2; the share of ads with a digital
requirement is 38.2% raw, 35.0% corrected (32.9 to 37.0) and 34.9% in the human sample
alone.

### Running the first stage

`src/classify.py` works with any OpenAI-compatible endpoint that serves the model named in
`config/model.json`. Copy `.env.example` to `.env` and fill in the endpoint and the key.
The runs of the paper used a commercial routing API with a single inference provider
pinned and fallback disabled, at temperature 0 and with reasoning disabled.

```
python src/classify.py data/gold/gold_ads_500.csv my_run_500.jsonl --max-usd 1
```

The answers of a new run will not be identical to `data/gold/model_output_500.csv`: the
configuration is not deterministic (see `src/robustness/repeatability.py`).

## What is not here

- **The ad texts of the census.** The repository ships the output of the model on the
  367,685 ads (`data/census/model_output.jsonl`: level and skills as copied by the model)
  and their publication dates (`data/census/ad_dates.csv`), which are enough to rebuild the
  review queue and the tables on the census. The texts themselves are not shipped, because
  they carry contact details of recruiters that could not be reviewed by hand; they are
  available from the corresponding author on request. Scripts that need the texts read
  `data/census/ads.csv` (`vacancy_id, title, company, description, published_at`) or take
  the path on the command line.
- **Inputs of the training scripts.** The silver labels and the model-made annotations on
  which the context tagger was trained (`data/tagger/`), an earlier LLM extraction of skills
  on the census (`data/census/earlier_llm_skills.csv`) and the occupation codes of the
  census (`data/census/coder_output.csv`). Each script names its inputs in its docstring.
- **Model weights** of the occupation coder and of the context tagger used in one
  robustness test. The training scripts are in `src/occupation/` and `src/robustness/`.
- The free-text comments of the adjudicator and of the coordination of the study. The
  column `coordination_correction` of the gold standard marks the four ads that the
  coordination revised after adjudication under rules already written in the codebook.

## Known limits of the code

The scripts reproduce the tables of the paper as they were computed, including three
choices that a new application may want to change: `src/harmonise.py` matches terms of at
most six words, so eight longer dictionary terms are never matched; the three canonical
skills joined by `|` are compared as one string; and the queue orders terms with the same
number of ads in the order in which they were read.

## Results simulated by models

The saved inputs of the withheld-technology test (`data/robustness/withheld_genai_*`) also
come from models: the tagger was trained on model-made labels and the six accepted terms
were decided by models.


Two results use reference decisions produced by language models and not by people: the
review round of the queue (`results/simulated/dictionary_update_round.csv`) and the queue
step of the withheld-technology test. They are labelled **SIMULATED BY MODELS** wherever
they appear. The dictionary entries themselves were coded by LLM agents, without human
review of each entry.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The labels, the codebook,
the dictionary, the model output and the result tables, all produced by the authors, are
released under CC BY 4.0 (`LICENSE-DATA.md`). That file also lists the third-party material
(CBO 2002, the CBO–ISCO-88 correspondence of the R package ocupacoesBR and the ESCO "Digital"
collection) and its terms. The ad texts were written by the employers: they are provided so
that the results can be verified and are not covered by the CC BY licence.

E-mail addresses, telephone numbers, names of recruiters and personal links in the ad
texts were replaced by `[EMAIL]`, `[PHONE]`, `[NAME]` and `[LINK]`. Seven advertisers that are
natural persons, or whose name ends with the name of a recruiter, have `[NAME]` in the
company column. The model read the original texts; the replacement does not touch any label.

The preprint is available at https://doi.org/10.5281/zenodo.25771688. To cite this repository,
use `CITATION.cff`. An English translation of the annotation
codebook is in `codebook/codebook_en.md`; the Portuguese text is the one the annotators and
the model received.
