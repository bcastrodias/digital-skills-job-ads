# Licence of the data, the codebook and the result tables

The MIT licence in `LICENSE` covers the code in `src/` and the files in `config/`.

Everything else that the authors produced is licensed under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). This covers the files in `codebook/`,
`results/` and `data/`, except the third-party material and the ad texts described below. Reuse requires
credit to the authors (see `CITATION.cff`) and an indication of any change made.

## Third-party material

| Files | Source | Terms |
| --- | --- | --- |
| `data/occupation/cbo2002_structure/` | Classificação Brasileira de Ocupações (CBO 2002), Ministério do Trabalho e Emprego, Brazil | Official public classification, reproduced unchanged |
| `data/occupation/cbo2002_cbo94_isco88_official.csv` | Official conversion table CBO 2002 – CBO 94 – CIUO 88 (ISCO-88), Ministério do Trabalho e Emprego, Brazil, as distributed in the R package ocupacoesBR, version 0.8.2 | Official public table, values unchanged |
| `data/occupation/cbo2002_family_isco88.csv`, `data/occupation/cbo2002_prefix_isco88.csv` | Tables derived from the official conversion table in the R package ocupacoesBR, version 0.8.2 (Peixoto, 2026) | MIT licence; copyright of the package author |
| `data/esco/` | ESCO v1.2.0, "Digital" collection in Portuguese, European Commission | Reuse authorised with attribution under Commission Decision 2011/833/EU |

This work uses the ESCO classification of the European Commission.

## Ad texts

The ad texts in `data/gold/` and `data/robustness/`, and the strings that the annotators
copied from them, were written by the employers that posted the ads on a public job board.
They are not covered by the CC BY 4.0 licence above and no licence over them is granted
here: they are provided so that the results of the paper can be verified. E-mail addresses,
telephone numbers, names of recruiters and personal links were replaced by `[EMAIL]`,
`[PHONE]`, `[NAME]` and `[LINK]`. Files in `data/robustness/` and `results/simulated/` that
come from models are identified as such in the README.
