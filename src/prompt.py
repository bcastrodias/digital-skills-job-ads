"""System prompt of the first stage, built from the annotators' codebook (paper Section 4.2).

The model receives the same instructions as the human annotators: the general rules, the
question on the level, the question on the skills and the boundary cases of
``codebook/codebook_pt.md``. Three things are left out because they do not apply to a model
or are not asked of it:

* the rule "annotate alone" and the instruction to write doubts in a comment field;
* Question 3 (is the main function an IT function?) and Question 4 (occupational area),
  which the system derives from the official occupation code, not from the LLM.

The prompt is in Brazilian Portuguese because the codebook and the ads are. It ends with
the output schema: a JSON object with the exact name of one of the five levels and the
list of skills copied exactly as they appear in the ad (empty list when there is none).

``python src/prompt.py`` prints the prompt and checks it against the frozen copy in
``config/system_prompt_pt.txt``, which is the text used in every run reported in the paper.
"""
import re

import paths


def build_system_prompt():
    codebook = paths.CODEBOOK.read_text(encoding="utf-8")
    sections = re.split(r"\n(?=## )", codebook)
    kept = [s for s in sections if s.startswith(("## Pergunta 1", "## Pergunta 2", "## Casos de fronteira"))]

    general_rules = codebook[codebook.index("Regras gerais:"):codebook.index("## Pergunta 1")]
    # Rule that only makes sense for a person: "Annotate alone. Do not consult other people,
    # AI models or annotations already made."
    general_rules = general_rules.replace(
        "- **Anote sozinho.** Não consulte outras pessoas, modelos de IA nem anotações já feitas.\n", "")
    # "When in doubt, decide by the closest rule and record the doubt in the comment":
    # the model has no comment field, so only the first half is kept.
    general_rules = general_rules.replace(
        "- **Na dúvida, decida pela regra mais próxima** e registre a dúvida na observação.",
        "- **Na dúvida, decida pela regra mais próxima.**")

    # Opening line: "You annotate Brazilian job ads as a human annotator would, reading only
    # the title and the description, and you follow this codebook."
    opening = ("Você anota anúncios de vaga brasileiros como um anotador humano, lendo só o título e a descrição, "
               "e segue este codebook.\n\n")
    # Output schema: "Answer ONLY with a JSON: {level: <exact name of one of the five options>,
    # skills: [<term copied exactly as it appears in the ad>, ...]}. Empty list if there is none."
    output_schema = ('\n\nResponda SÓ com um JSON: {"nivel": "<nome exato de uma das cinco opções>", "habilidades": '
                     '["<termo copiado exatamente como aparece no anúncio>", ...]}. Lista vazia se não houver.')
    prompt = opening + general_rules + "\n" + "\n".join(kept) + output_schema
    assert "Pergunta 3" not in prompt and "Pergunta 4" not in prompt and "Casos de fronteira" in prompt
    return prompt


SYSTEM_PROMPT = build_system_prompt()


def user_message(title, company, description, character_limit=8000):
    """Text of one ad as sent to the model: title, company and description (truncated)."""
    return f"Título: {title}\nEmpresa: {company}\n\nDescrição: {str(description)[:character_limit]}"


if __name__ == "__main__":
    frozen = paths.CONFIG / "system_prompt_pt.txt"
    print(SYSTEM_PROMPT)
    if frozen.exists():
        same = frozen.read_text(encoding="utf-8") == SYSTEM_PROMPT
        print(f"\n[{len(SYSTEM_PROMPT):,} characters; identical to {frozen.name}: {same}]")
