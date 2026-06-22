#!/usr/bin/env bash
# Reproduce the v18 submission end-to-end (public LB 0.700511).
#
# Run from the repository root:  bash run_v18.sh
#
# Requirements: a single CUDA GPU with >=46 GB (developed on an NVIDIA L40S),
# Python 3.12, and `pip install -r requirements.txt`. All randomness is seeded (42).
#
# Stages A–C train the models and need the GPU. Stages D–E run inference + assembly.
# If you already have the trained weights in models/ and the embeddings in outputs/,
# you can skip straight to stage D. If you only want to re-assemble the submission
# from committed prediction CSVs, just run stage E.
set -euo pipefail

# Bare `from afrique_common import ...` / `from score import ...` resolve via this.
export PYTHONPATH="scripts:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p models outputs submissions logs

PY=python

echo "=== Stage A: train the retrieval matchers ==="
# bge-m3 contrastive chain: base -> v2 -> v3 -> tv (train+val + cross-lingual Ken)
$PY scripts/train_matcher_v2.py        BAAI/bge-m3            models/bge-m3-ft     3
$PY scripts/train_matcher_v3.py        models/bge-m3-ft      models/bge-m3-ft-v3  2
$PY scripts/train_matcher_trainval.py  models/bge-m3-ft-v3   models/bge-m3-ft-tv  2
# afro-xlmr matcher (soup component, carries the Luganda signal)
$PY scripts/train_matcher_afroxlmr.py  Davlan/afro-xlmr-large-76L  models/afroxlmr-ft-tv  3

echo "=== Stage B: cache question embeddings (train/val/test) ==="
$PY scripts/cache_emb.py  models/bge-m3-ft-tv     bge-m3-ft-tv
$PY scripts/cache_emb.py  models/afroxlmr-ft-tv   afroxlmr-ft-tv

echo "=== Stage C: train the generators (QLoRA on AfriqueGemma / gemma-4) ==="
# Akan generator (AfriqueGemma-12B, Ghana pairs train+val)
$PY scripts/train_qlora_afrique.py  models/afrique-gha   3
# Eng_Gha RAFT generator (AfriqueGemma-12B + retrieved Q-A context; needs emb_bge-m3-ft-tv.npz)
$PY scripts/train_raft_afrique.py   models/afrique-raft  3  3
# Amharic generator (gemma-4-12B-it, all subsets train+val)
$PY scripts/train_qlora_gemma4.py   models/gemma4-tv     2  all  --with-val

echo "=== Stage D: inference (one source per subset, the v18 router) ==="
# Pool subsets (Eng_Uga, Lug_Uga, Swa_Ken, Eng_Ken, Eng_Eth): embedding-soup retrieval
$PY scripts/retrieve_embavg.py 0.3
# Aka_Gha: AfriqueGemma generation, beam=4 length_penalty=0.7 (decode winner, the v18 change)
$PY scripts/gen_aka_beam.py
# Eng_Gha: AfriqueGemma + RAFT, k=3 context from train+val pool
$PY scripts/gen_raft_afrique.py  test  models/afrique-raft/final  Eng_Gha  3  12  both
# Amh_Eth: gemma-4 generation (file also covers Aka/Eng_Gha for the v13 hedge; v18 uses only Amh)
$PY scripts/gen_gemma4.py  test  models/gemma4-tv/final  Aka_Gha,Eng_Gha,Amh_Eth

echo "=== Stage E: assemble the router and build the Zindi submission ==="
$PY scripts/build_v18.py
$PY scripts/build_submission.py  outputs/router_v18_test.csv  submissions/submission_v18.csv

echo "=== done -> submissions/submission_v18.csv ==="
