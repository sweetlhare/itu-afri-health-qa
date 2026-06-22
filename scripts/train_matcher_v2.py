"""Контрастивный матчер v2 (CUDA): question↔question (один канонический ответ) + question→answer пары.

База: BAAI/bge-m3 (или другая через argv). CachedMNRL, большой эффективный батч, NO_DUPLICATES.
Дополнительно: парафраз-пары из HASH-интентов (Eng_Uga).
"""
import random
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'BAAI/bge-m3'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'models/bge-m3-ft'
EPOCHS = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

tr = pd.read_csv('data/Train.csv')

pairs = []
# 1) вопрос ↔ вопрос с тем же каноническим ответом (внутри субсета)
for sub, g in tr.groupby('subset'):
    for qs in g.groupby('output')['input'].apply(list):
        if len(qs) < 2:
            continue
        random.shuffle(qs)
        for a, b in zip(qs, qs[1:]):
            pairs.append((str(a), str(b)))

# 2) вопрос → его ответ (учит со-локацию вопросов и текста ответа)
sample = tr.sample(frac=0.5, random_state=SEED)
for q, a in zip(sample.input, sample.output):
    pairs.append((str(q), str(a)))

# 3) HASH-интенты: парафразы одного интента (Eng_Uga источник)
try:
    xl = pd.ExcelFile('data/hash_sti_dataverse.xlsx')
    for sh in xl.sheet_names:
        df = xl.parse(sh)
        df.columns = ['intent', 'u1', 'q_crowd', 'q_para', 'ans_simple', 'ans_long'][:len(df.columns)]
        df['intent'] = df['intent'].ffill()
        for _, grp in df.groupby('intent'):
            qs = []
            for c in ['q_crowd', 'q_para']:
                qs += [str(x).strip() for x in grp[c].dropna() if str(x).strip()]
            qs = list(dict.fromkeys(qs))
            random.shuffle(qs)
            for a, b in zip(qs, qs[1:]):
                pairs.append((a, b))
except Exception as e:
    print('HASH пары пропущены:', e)

random.shuffle(pairs)
print('всего пар:', len(pairs))

ds = Dataset.from_dict({'anchor': [p[0] for p in pairs], 'positive': [p[1] for p in pairs]})

model = SentenceTransformer(MODEL, device='cuda')
model.max_seq_length = 160

loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)

args = SentenceTransformerTrainingArguments(
    output_dir=OUT + '-ckpt',
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=256,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    bf16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy='epoch',
    save_total_limit=1,
    logging_steps=20,
    seed=SEED,
    report_to=[],
)

trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
trainer.train()
model.save_pretrained(OUT)
print('saved', OUT)
