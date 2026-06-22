"""Финальный матчер на TRAIN+VAL: hard-negative mining + cross-lingual Ken Q-Q пары.

Рецепт v3 (hard-neg) расширен: (1) anchor-positive из train+VAL, (2) cross-lingual Eng_Ken↔Swa_Ken
пары того же интента (через answer_alignment), (3) hard-negative mining дообученным v3.

ВНИМАНИЕ: val в обучении → оценка на val теперь лик. Реальная проверка только через сабмит.
"""
import json
import random
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.util import mine_hard_negatives

BASE = sys.argv[1] if len(sys.argv) > 1 else 'models/bge-m3-ft-v3'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'models/bge-m3-ft-tv'
EPOCHS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
both = pd.concat([tr, vl], ignore_index=True)

anchors, positives = [], []
# 1) anchor-positive из train+val (вопросы с одним каноническим ответом, внутри субсета)
for sub, g in both.groupby('subset'):
    for qs in g.groupby('output')['input'].apply(list):
        if len(qs) < 2:
            continue
        random.shuffle(qs)
        for a, b in zip(qs, qs[1:]):
            anchors.append(str(a)); positives.append(str(b))

# 2) cross-lingual Eng_Ken↔Swa_Ken того же интента (через выравнивание ответов)
try:
    align = json.load(open('outputs/answer_alignment.json'))
    amap = align.get('Swa_Ken|Eng_Ken', {})  # swa-ответ -> eng-ответ
    swa = both[both.subset == 'Swa_Ken']
    eng = both[both.subset == 'Eng_Ken']
    eng_by_ans = eng.groupby('output')['input'].apply(list).to_dict()
    swa_by_ans = swa.groupby('output')['input'].apply(list).to_dict()
    n_cl = 0
    for swa_ans, eng_ans in amap.items():
        sq = swa_by_ans.get(swa_ans, [])
        eq = eng_by_ans.get(eng_ans, [])
        for s in sq:
            for e in eq[:2]:
                anchors.append(str(s)); positives.append(str(e)); n_cl += 1
    print('cross-lingual Ken пар:', n_cl)
except Exception as e:
    print('cross-lingual пропущено:', e)

ds = Dataset.from_dict({'anchor': anchors, 'positive': positives})
print('всего пар:', len(ds), flush=True)

model = SentenceTransformer(BASE, device='cuda')
model.max_seq_length = 160

ds_hn = mine_hard_negatives(ds, model, anchor_column_name='anchor', positive_column_name='positive',
                            num_negatives=5, range_min=10, range_max=60, max_score=0.95,
                            relative_margin=0.05, sampling_strategy='top', batch_size=256, use_faiss=True)

loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)
args = SentenceTransformerTrainingArguments(
    output_dir=OUT + '-ckpt', num_train_epochs=EPOCHS, per_device_train_batch_size=128,
    learning_rate=1e-5, warmup_ratio=0.1, bf16=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy='no', logging_steps=20, seed=SEED, report_to=[])
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds_hn, loss=loss)
trainer.train()
model.save_pretrained(OUT)
print('saved', OUT, flush=True)
