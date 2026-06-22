"""Генерация Aka_Gha TEST с beam4 length_penalty=0.7 (decode-winner, leak-free) для v18."""
import sys, pandas as pd, torch
sys.path.insert(0, 'scripts')
from afrique_common import build_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
M = 'McGill-NLP/AfriqueGemma-12B'
ts = pd.read_csv('data/Test.csv'); v = ts[ts.subset == 'Aka_Gha'].reset_index(drop=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = 'left'
base = AutoModelForCausalLM.from_pretrained(M, quantization_config=bnb, dtype=torch.bfloat16, device_map='auto', attn_implementation='eager')
model = PeftModel.from_pretrained(base, 'models/afrique-gha/final'); model.eval()
eot = tok.convert_tokens_to_ids('<end_of_turn>'); eos = [tok.eos_token_id, eot]
prompts = [build_prompt('Aka_Gha', q) for q in v.input]; ids = list(v.ID)
rows = []
for i in range(0, len(prompts), 6):
    enc = tok(prompts[i:i+6], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=400, do_sample=False, num_beams=4, length_penalty=0.7,
                           eos_token_id=eos, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    g = g[:, enc['input_ids'].shape[1]:]
    for j, rid in enumerate(ids[i:i+6]):
        rows.append({'ID': rid, 'pred': tok.decode(g[j], skip_special_tokens=True).split('<end_of_turn>')[0].strip()})
    print(f'{i+len(rows)-len(rows)}..{i+g.shape[0]}/{len(prompts)}', flush=True)
pd.DataFrame(rows).to_csv('outputs/gen_afrique_aka_beam_test.csv', index=False)
print('saved outputs/gen_afrique_aka_beam_test.csv', len(rows), flush=True)
