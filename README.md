# ITU — Multilingual Health QA in Low-Resource African Languages

Solution code for the Zindi competition **Multilingual Health Question Answering
in Low-Resource African Languages** (ITU / HASH).

Given a maternal / sexual / reproductive-health question in one of eight
`language × country` subsets, the system produces an answer in the **same
language**. The final approach (**v18**) reaches **public LB 0.700511**.

```
LB = 0.37 · ROUGE-1 F1  +  0.37 · ROUGE-L F1  +  0.26 · LLM-Judge
```

ROUGE is computed with whitespace tokenization and **no stemmer** — see
`scripts/score.py` for an exact offline reimplementation of the ROUGE part.

---

## Key insight: the task splits into two regimes

The 8 subsets behave very differently because their reference answers come from
different deployed chatbots:

| Regime | Subsets (test rows) | Nature | Strategy |
|---|---|---|---|
| **Pool / retrieval** | Eng_Uga (744), Lug_Uga (374), Swa_Ken (229), Eng_Ken (167), Eng_Eth (60) | answers reuse a closed bank of canonical FAQ replies (high paraphrase duplication) | **retrieve** the closest pooled answer |
| **Generative** | Aka_Gha (492), Eng_Gha (491), Amh_Eth (61) | ~98–99% unique answers (LLM-generated chatbots) — nothing to retrieve | **generate** with a fine-tuned LLM |

So ~60% of the test set is really a paraphrase-**matching** problem (a verbatim
correct answer scores ROUGE ≈ 1.0), and ~40% is genuine generation. v18 is a
per-subset **router** that sends each subset to its best-performing component.

## The v18 router

`scripts/build_v18.py` assembles one prediction per row, choosing the source by
subset:

| Subset(s) | Source | Model | Post-processing |
|---|---|---|---|
| Eng_Uga, Lug_Uga, Swa_Ken, Eng_Ken, Eng_Eth | embedding-soup retrieval (top-1) | `bge-m3-ft-tv` + `afroxlmr-ft-tv` | — |
| Aka_Gha | generation, **beam=4, length_penalty=0.7** | `afrique-gha` (AfriqueGemma-12B QLoRA) | `clean` + `snap_trim(120)` |
| Eng_Gha | generation, **RAFT** (k=3 retrieved Q-A context) | `afrique-raft` (AfriqueGemma-12B QLoRA) | `clean` |
| Amh_Eth | generation | `gemma4-tv` (gemma-4-12B-it QLoRA) | `clean` |

**Retrieval matcher (pool subsets).** An embedding *model-soup*: L2-normalize the
embeddings of two fine-tuned encoders, average them
(`norm(0.7·bge-m3-ft-tv + 0.3·afroxlmr-ft-tv)`), renormalize, then take the
top-1 pooled answer by cosine. The pool is `Train + Val`. `Eng_Ken` uses pure
bge (averaging hurt it). See `scripts/retrieve_embavg.py`.

**Generators.** All are 4-bit QLoRA fine-tunes on `Train + Val`:
- `afrique-gha` / `afrique-raft` are built on **McGill-NLP/AfriqueGemma-12B**
  (Gemma-3-12B with African continued-pretraining) — empirically the best open
  base for matching the Ghanaian chatbot answer style.
- `gemma4-tv` is built on **google/gemma-4-12B-it**, used for Amharic (its
  fuller answers score better on the LLM judge than the terse source style).

**The v18 lever — Akan beam decoding.** Greedy decoding degenerated (repetition
loops) on ~42% of Akan rows. Switching Aka to `num_beams=4, length_penalty=0.7`
(`scripts/gen_aka_beam.py`) is leak-free and lifted **all three** metric
components (R1 +0.0009, RL +0.0021, Judge +0.0016) → v14 0.698985 → **v18
0.700511**. This was the single largest leak-free improvement in the final phase.

## Models

Base models are pulled from Hugging Face; this repo only contains the **code** to
produce the adapters/matchers (the trained weights are multi-GB and are
`.gitignore`d). Train them with `run_v18.sh` (stages A–C).

| Artifact (`models/…`) | Base | Role | Training script |
|---|---|---|---|
| `bge-m3-ft-tv` | BAAI/bge-m3 | retrieval matcher | `train_matcher_v2 → v3 → trainval` |
| `afroxlmr-ft-tv` | Davlan/afro-xlmr-large-76L | retrieval soup component (Luganda) | `train_matcher_afroxlmr.py` |
| `afrique-gha` | McGill-NLP/AfriqueGemma-12B | Akan generation | `train_qlora_afrique.py` |
| `afrique-raft` | McGill-NLP/AfriqueGemma-12B | Eng_Gha RAFT generation | `train_raft_afrique.py` |
| `gemma4-tv` | google/gemma-4-12B-it | Amharic generation | `train_qlora_gemma4.py` |

> `McGill-NLP/AfriqueGemma-12B` is not gated. `google/gemma-4-12B-it` requires a
> Hugging Face token / license acceptance.

## Reproduce

```bash
pip install -r requirements.txt          # Python 3.12, CUDA (developed on L40S 46GB)
# place the competition CSVs in data/ — see data/README.md
bash run_v18.sh                          # stages A–E: train → cache emb → infer → build
```

The stages are seeded (42). Stages A–C train the five models, stage D runs
inference (one source per subset), stage E assembles `build_v18.py` and writes
`submissions/submission_v18.csv` via `build_submission.py` (three identical
target columns, format-validated against `SampleSubmission.csv`).

The reference output of the full run (public LB **0.700511**) is committed at
`submissions/submission_v18.csv`.

## Repository layout

```
.
├── run_v18.sh                 # end-to-end pipeline (train → infer → submit)
├── requirements.txt           # frozen environment
├── data/                      # (gitignored) competition CSVs — see data/README.md
├── submissions/
│   └── submission_v18.csv     # final submission, public LB 0.700511
└── scripts/
    ├── score.py               # offline ROUGE scorer (whitespace, no stemmer)
    ├── afrique_common.py      # AfriqueGemma (gemma3) prompt/completion format
    ├── gemma4_common.py       # gemma-4 prompt/completion format
    ├── cache_emb.py           # cache train/val/test question embeddings -> outputs/emb_*.npz
    ├── train_matcher_v2.py    # bge-m3  -> bge-m3-ft   (Q-Q + Q-A + HASH paraphrases)
    ├── train_matcher_v3.py    # bge-m3-ft -> bge-m3-ft-v3 (hard-negative mining)
    ├── train_matcher_trainval.py  # bge-m3-ft-v3 -> bge-m3-ft-tv (train+val + cross-lingual Ken)
    ├── train_matcher_afroxlmr.py  # afro-xlmr-76L -> afroxlmr-ft-tv (soup component)
    ├── train_qlora_afrique.py # AfriqueGemma -> afrique-gha (Akan)
    ├── train_raft_afrique.py  # AfriqueGemma -> afrique-raft (Eng_Gha RAFT)
    ├── train_qlora_gemma4.py  # gemma-4-12b-it -> gemma4-tv (Amharic)
    ├── retrieve_embavg.py     # embedding-soup top-1 retrieval (pool subsets)
    ├── gen_afrique.py         # AfriqueGemma generation (greedy)
    ├── gen_aka_beam.py        # AfriqueGemma generation, beam4 lp0.7 (Aka, v18)
    ├── gen_raft_afrique.py    # AfriqueGemma + RAFT generation (Eng_Gha)
    ├── gen_gemma4.py          # gemma-4 generation (Amharic)
    ├── build_v18.py           # the v18 router  -> outputs/router_v18_test.csv
    ├── build_v13.py           # the v13 hedge router (final pair: v18 + v13)
    └── build_submission.py    # router csv -> Zindi 3-column submission (validated)
```

## Results (public LB)

| Submission | Description | LB |
|---|---|---|
| **v18** | v14 + Akan beam4 lp0.7 decoding (leak-free) | **0.700511** |
| v14 | router: retrieval soup + AfriqueGemma Ghana (RAFT Eng_Gha) + gemma-4 Amh | 0.698985 |
| v13 | v14 with plain (non-RAFT) Eng_Gha — used as the decorrelated hedge | 0.697729 |

Final selected pair for the private leaderboard: **v18 + v13** (they differ only
on the Eng_Gha generation axis, the single largest source of variance).

## What did *not* help (verified empirically)

A long list of plausible levers was tried and rejected — kept here so reviewers
don't re-walk dead ends:

- **Rerankers** over the retrieval pool (learned or off-the-shelf), consensus /
  medoid / length selectors, even an LLM picking among top-3 — all *lose* vs
  top-1 cosine. The top-1 → oracle@10 gap is real (~+0.034) but is a **paraphrase
  lottery** with no reference-free structure: ROUGE rewards the one specific
  pooled paraphrase that happens to share words with the held-out reference.
- **Swapping the generator base** (Aya-101, AfriqueQwen-14B, plain gemma-4) — all
  worse than AfriqueGemma at matching the source chatbots' answer style; benchmark
  capability ≠ corpus-mimicry.
- **ROUGE "hacks"** (word-stuffing, concatenation, centroid answers, case /
  punctuation normalization) — destroy the pool subsets; net-negative after the
  judge even where they nudge ROUGE up.
- **Paraphrase augmentation, MBR, RRF encoder ensembles, cross-lingual pooling,
  translate-then-match** — neutral or negative.
- **Higher-rank / harder fine-tunes on train+val** inflate the *val* score via
  memorization but give ~0 test ROUGE — trust the LB, not leaky val gains.

The remaining gap to the leaderboard top is attributable to a larger / different
**source corpus** (a bigger answer pool yields a better top-1), not to method.
