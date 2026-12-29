# Result tables

Each table is written by one script of `src/`. Unless a note says otherwise, a table can be rebuilt from the files of this repository alone.

| Table | Script | Content |
|---|---|---|
| `agreement_questions.csv` | `annotator_agreement.py` | Agreement between two annotators on each question of the codebook. |
| `agreement_by_pair.csv` | `annotator_agreement.py` | Level agreement for each of the six pairs of annotators. |
| `agreement_level_pairs.csv` | `annotator_agreement.py` | Level disagreements by pair of levels. |
| `agreement_skills.csv` | `annotator_agreement.py` | Agreement between two annotators on the skills. |
| `level_accuracy.csv` | `evaluate_gold.py` | Level accuracy of the model against the gold standard. |
| `level_confusion.csv` | `evaluate_gold.py` | Confusion matrix of the level. |
| `level_by_annotator.csv` | `evaluate_gold.py` | Model against the labels of each annotator. |
| `level_shares.csv` | `evaluate_gold.py` | Raw, corrected and human share of each level. |
| `level_shares_checks.csv` | `evaluate_gold.py` | Split-half check of the correction. |
| `level_shares_one_annotator.csv` | `evaluate_gold.py` | Correction with the labels of a single annotator. |
| `skills_extraction.csv` | `evaluate_gold.py` | Precision, recall and F1 of the extracted skills. |
| `unknown_terms_by_term.csv`, `unknown_terms_summary.csv` | `unknown_terms.py` | Terms returned by the model that the dictionary does not hold. Needs the census output. |
| `occupation_llm_direct.csv` | `occupation/llm_direct.py` | Frozen occupation coder and the LLM answering directly. |
| `occupation_llm_candidates.csv` | `occupation/llm_candidates.py` | LLM choosing among candidate occupations. |
| `fictitious_names.csv` | `robustness/fictitious_names.py` | Skills with fictitious names placed in real ads. |
| `repeatability.csv` | `robustness/repeatability.py` | Variation of the answers over repeated runs and two days. |
| `p18_cbo_isco88.csv` | `occupation/cbo_to_isco88.py` | Share of ads whose occupation code converts to ISCO-88 (Portuguese headers). Needs the census. |
| `t17_esco.csv`, `t18_esco_por_nivel.csv`, `t32_esco_casador_justo.csv` | `esco_coverage.py` | Comparison with the ESCO "Digital" collection (Portuguese headers). |

## Results simulated by models

The tables in `simulated/` depend on decisions or labels that were produced by language models, not by people. They show how the procedure works and are not evidence of what human reviewers would decide.

| Table | Script | Content |
|---|---|---|
| `simulated/dictionary_update_round.csv` | `dictionary_update.py` | Effect of one review round of the queue. |
| `simulated/withheld_technology_cycle.csv` | `robustness/withheld_technology.py` | Recovery of a technology removed from the dictionary and from the tagger, before and after the queue. |
| `simulated/p14_simulacao_r2_modelos.csv` | not shipped | Second annotation round with models in the place of annotators (Portuguese headers). |
