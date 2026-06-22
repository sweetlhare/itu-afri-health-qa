"""AfriqueGemma + RAFT: дообучение AfriqueGemma-12B с retrieved-контекстом на Ганских парах train+val.

Комбо двух работающих рычагов: лучшая база (африканский CPT) + RAFT (учится копировать из контекста).
"""
import random
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from afrique_common import build_completion, build_prompt

MODEL = 'McGill-NLP/AfriqueGemma-12B'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'models/afrique-raft'
EPOCHS = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
K_CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 3
GHANA = ['Aka_Gha', 'Eng_Gha']
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
both = pd.concat([tr, vl], ignore_index=True)
emb = np.load('outputs/emb_bge-m3-ft-tv.npz')
E_both = np.vstack([emb['train'], emb['val']])

rows = {'prompt': [], 'completion': []}
for sub in GHANA:
    mask = (both.subset == sub).values
    idx = np.where(mask)[0]
    sub_df = both[mask].reset_index(drop=True)
    E = E_both[idx]
    S = E @ E.T
    np.fill_diagonal(S, -1)
    order = np.argsort(-S, axis=1)
    answers = sub_df.output.astype(str).values
    questions = sub_df.input.astype(str).values
    for i in range(len(sub_df)):
        ctx_idx = list(order[i, :K_CTX - 1])
        far = order[i, len(order[i]) // 2 + random.randint(0, 100) % max(1, len(order[i]) // 2)]
        ctx_idx.append(int(far))
        random.shuffle(ctx_idx)
        retrieved = [(questions[j], answers[j]) for j in ctx_idx]
        rows['prompt'].append(build_prompt(sub, questions[i], retrieved=retrieved))
        rows['completion'].append(build_completion(answers[i]))

train_ds = Dataset.from_dict(rows).shuffle(seed=SEED)
print('AfriqueGemma-RAFT примеров:', len(train_ds), flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16,
                                             device_map='auto', attn_implementation='eager')
model.config.use_cache = False
peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules='all-linear', task_type='CAUSAL_LM')

cfg = SFTConfig(
    output_dir=OUT, num_train_epochs=EPOCHS, per_device_train_batch_size=2, gradient_accumulation_steps=8,
    learning_rate=1e-4, lr_scheduler_type='cosine', warmup_ratio=0.03, bf16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
    max_length=2048, completion_only_loss=True, dataset_kwargs={'add_special_tokens': False},
    logging_steps=20, save_strategy='epoch', save_total_limit=1, seed=SEED, report_to=[])
trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, peft_config=peft_config, processing_class=tokenizer)
trainer.train()
trainer.save_model(OUT + '/final')
print('saved', OUT + '/final', flush=True)
