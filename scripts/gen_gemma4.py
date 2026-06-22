"""Батч-генерация ответов gemma-4 (+опц. LoRA-адаптер) для val/test. Прямой prompt без thought.

Запуск: python gen_gemma4.py <val|test> [adapter|none] [subsets|all] [n_per] [max_new] [batch]
"""
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from gemma4_common import build_prompt

MODEL = 'google/gemma-4-12B-it'
target = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != 'none' else None
subsets = sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] != 'all' else None
n_per = int(sys.argv[4]) if len(sys.argv) > 4 else 0
max_new = int(sys.argv[5]) if len(sys.argv) > 5 else 400
batch = int(sys.argv[6]) if len(sys.argv) > 6 else 16
rep_penalty = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
no_repeat = int(sys.argv[8]) if len(sys.argv) > 8 else 0

df = pd.read_csv(f"data/{'Val' if target == 'val' else 'Test'}.csv")
if subsets:
    df = df[df.subset.isin(subsets)]
if n_per > 0:
    parts = [g.sample(min(n_per, len(g)), random_state=0) for _, g in df.groupby('subset')]
    df = pd.concat(parts)
df = df.reset_index(drop=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, dtype=torch.bfloat16, device_map='auto')
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

# стоп по <turn|> через eos: id токена-границы
turn_end_ids = tok('<turn|>', add_special_tokens=False)['input_ids']
eos_ids = [tok.eos_token_id] + ([turn_end_ids[0]] if len(turn_end_ids) == 1 else [])

rows = []
for i in range(0, len(df), batch):
    chunk = df.iloc[i:i + batch]
    prompts = [build_prompt(r.subset, r.input) for r in chunk.itertuples()]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
    gen_kw = dict(max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids,
                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if rep_penalty != 1.0:
        gen_kw['repetition_penalty'] = rep_penalty
    if no_repeat > 0:
        gen_kw['no_repeat_ngram_size'] = no_repeat
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw)
    gen = out[:, enc['input_ids'].shape[1]:]
    for j, rid in enumerate(chunk.ID):
        text = tok.decode(gen[j], skip_special_tokens=True)
        for s in ['<turn|>', '<|turn>']:
            text = text.split(s)[0]
        rows.append({'ID': rid, 'pred': text.strip()})
    print(f'{min(i + batch, len(df))}/{len(df)}', flush=True)

tag = (adapter or 'base').replace('/', '_')
sub_tag = '-'.join(subsets) if subsets else 'all'
rp_tag = f'_rp{rep_penalty}nr{no_repeat}' if (rep_penalty != 1.0 or no_repeat > 0) else ''
out_path = f'outputs/gen_gemma4_{tag}_{sub_tag}_{target}{rp_tag}.csv'
pd.DataFrame(rows).to_csv(out_path, index=False)
print('saved', out_path)
