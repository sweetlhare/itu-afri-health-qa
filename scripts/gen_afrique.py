"""Генерация AfriqueGemma (gemma3) для val/test. afrique_common формат, stop <end_of_turn>.

Запуск: python gen_afrique.py <val|test> <adapter> <субсеты> [n_per] [max_new] [batch]
"""
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from afrique_common import build_prompt

MODEL = 'McGill-NLP/AfriqueGemma-12B'
target = sys.argv[1]
ADAPTER = sys.argv[2]
SUBSETS = sys.argv[3].split(',')
n_per = int(sys.argv[4]) if len(sys.argv) > 4 else 0
max_new = int(sys.argv[5]) if len(sys.argv) > 5 else 400
batch = int(sys.argv[6]) if len(sys.argv) > 6 else 24

df = pd.read_csv(f"data/{'Val' if target == 'val' else 'Test'}.csv")
df = df[df.subset.isin(SUBSETS)]
if n_per > 0:
    df = pd.concat([g.sample(min(n_per, len(g)), random_state=0) for _, g in df.groupby('subset')])
df = df.reset_index(drop=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16,
                                             device_map='auto', attn_implementation='eager')
model = PeftModel.from_pretrained(model, ADAPTER); model.eval()
eot = tok.convert_tokens_to_ids('<end_of_turn>')
eos_ids = [tok.eos_token_id, eot]

rows = []
for i in range(0, len(df), batch):
    chunk = df.iloc[i:i + batch]
    prompts = [build_prompt(r.subset, r.input) for r in chunk.itertuples()]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=eos_ids, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out[:, enc['input_ids'].shape[1]:]
    for j, rid in enumerate(chunk.ID):
        t = tok.decode(gen[j], skip_special_tokens=True)
        t = t.split('<end_of_turn>')[0].strip()
        rows.append({'ID': rid, 'pred': t})
    print(f'{min(i + batch, len(df))}/{len(df)}', flush=True)

tag = ADAPTER.replace('/', '_')
sub_tag = '-'.join(SUBSETS)
out = f'outputs/gen_afrique_{sub_tag}_{target}.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('saved', out)
