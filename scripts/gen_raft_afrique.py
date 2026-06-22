"""Инференс AfriqueGemma+RAFT: генерация с retrieved Q-A контекстом (afrique формат).

Запуск: python gen_raft_afrique.py <val|test> <adapter> <субсеты> [k_ctx] [batch] [ctx_pool: both|train]
"""
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from afrique_common import build_prompt

MODEL = 'McGill-NLP/AfriqueGemma-12B'
target = sys.argv[1]
ADAPTER = sys.argv[2]
SUBSETS = sys.argv[3].split(',')
K_CTX = int(sys.argv[4]) if len(sys.argv) > 4 else 3
BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 12
CTX_POOL = sys.argv[6] if len(sys.argv) > 6 else 'both'

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
emb = np.load('outputs/emb_bge-m3-ft-tv.npz')
if CTX_POOL == 'train':
    both = tr.reset_index(drop=True); E_both = emb['train']
else:
    both = pd.concat([tr, vl], ignore_index=True); E_both = np.vstack([emb['train'], emb['val']])
E_q = {'val': emb['val'], 'test': emb['test']}[target]
qdf = vl if target == 'val' else pd.read_csv('data/Test.csv')

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16,
                                             device_map='auto', attn_implementation='eager')
model = PeftModel.from_pretrained(model, ADAPTER); model.eval()
eot = tok.convert_tokens_to_ids('<end_of_turn>')
eos_ids = [tok.eos_token_id, eot]

rows = []
for sub in SUBSETS:
    pmask = (both.subset == sub).values
    p_idx = np.where(pmask)[0]
    p = both[pmask].reset_index(drop=True)
    E_p = E_both[p_idx]
    qi = qdf.index[qdf.subset == sub]
    qsub = qdf.loc[qi]
    E_qs = E_q[(qdf.subset == sub).values]
    S = E_qs @ E_p.T
    top = np.argsort(-S, axis=1)[:, :K_CTX]
    prompts, ids = [], []
    for n, (_, r) in enumerate(qsub.iterrows()):
        retrieved = [(str(p.input.iloc[j]), str(p.output.iloc[j])) for j in top[n]]
        prompts.append(build_prompt(sub, r.input, retrieved=retrieved)); ids.append(r.ID)
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=400, do_sample=False, eos_token_id=eos_ids,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen = out[:, enc['input_ids'].shape[1]:]
        for j, rid in enumerate(ids[i:i + BATCH]):
            t = tok.decode(gen[j], skip_special_tokens=True).split('<end_of_turn>')[0].strip()
            rows.append({'ID': rid, 'pred': t})
    print(f'{sub}: {len(qi)} done', flush=True)

pool_tag = '' if CTX_POOL == 'both' else '_train'
pd.DataFrame(rows).to_csv(f'outputs/gen_raft_afrique_{target}{pool_tag}.csv', index=False)
print('saved', f'outputs/gen_raft_afrique_{target}{pool_tag}.csv', flush=True)
