# Data

The raw competition data is **not** committed to this repository (Zindi terms +
file size). Download the four CSVs from the competition data page and place them
in this directory:

```
data/
├── Train.csv            # 29,815 rows — ID, input, output, subset
├── Val.csv              #  6,686 rows — ID, input, output, subset (labelled)
├── Test.csv             #  2,618 rows — ID, input, subset (no output)
└── SampleSubmission.csv # 2,618 rows — ID, TargetRLF1, TargetR1F1, TargetLLM
```

Competition: **Multilingual Health Question Answering in Low-Resource African
Languages** (ITU / HASH, hosted on Zindi).

### Optional external data

`data/hash_sti_dataverse.xlsx` — the HASH crowdsourced STI Q&A dataset (the source
corpus behind the Ugandan subsets), published on Harvard Dataverse
(`doi:10.7910/DVN/5SWM5U`, CC-BY-NC). It is consumed by `train_matcher_v2.py` to
add intent-paraphrase pairs. The script wraps it in `try/except`, so training
works without it — it only slightly enriches the matcher.

## Columns

| File | Columns |
|---|---|
| `Train.csv` / `Val.csv` | `ID, input, output, subset` |
| `Test.csv` | `ID, input, subset` |
| `SampleSubmission.csv` | `ID, TargetRLF1, TargetR1F1, TargetLLM` |

`input` = the health question, `output` = the reference answer (same language as
the question), `subset` = `<Lang>_<Country>` — one of:

```
Eng_Uga  Lug_Uga  Swa_Ken  Eng_Ken  Eng_Eth   ← retrieval ("pool") subsets
Aka_Gha  Eng_Gha  Amh_Eth                      ← generative subsets
```

## Metric

`LB = 0.37 · ROUGE-1 F1 + 0.37 · ROUGE-L F1 + 0.26 · LLM-Judge`

ROUGE uses **whitespace tokenization, no stemmer** (see `scripts/score.py` for an
exact offline reimplementation of the ROUGE part). The submission repeats the
same predicted answer in all three target columns.
