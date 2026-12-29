# Licence of the data, the codebook and the result tables

The MIT licence in `LICENSE` covers the code in `src/` and the files in `config/`.

Everything else that the authors produced is licensed under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). This covers the files in `codebook/`,
`results/` and `data/`, except the third-party material listed below. Reuse requires
credit to the authors (see `CITATION.cff`) and an indication of any change made.

## Third-party material

| Files | Source | Terms |
| --- | --- | --- |
| `data/occupation/cbo2002_structure/` | Classificação Brasileira de Ocupações (CBO 2002), Ministério do Trabalho e Emprego, Brazil | Official public classification, reproduced unchanged |
| `data/occupation/cbo2002_prefix_isco88.csv` | Correspondence table of the R package ocupacoesBR, version 0.8.2 | MIT licence; copyright of the package authors |
| `data/esco/` | ESCO v1.2.0, "Digital" collection in Portuguese, European Commission | Reuse authorised with attribution under Commission Decision 2011/833/EU |

This work uses the ESCO classification of the European Commission.

## Ad texts

The ad texts in `data/gold/` and `data/robustness/` were written by the employers that
posted them on a public job board. E-mail addresses, telephone numbers, names of recruiters and
personal links were replaced by `[EMAIL]`, `[PHONE]`, `[NAME]` and `[LINK]`. Files in `data/robustness/` and `results/simulated/` that come
from models are identified as such in the README.
