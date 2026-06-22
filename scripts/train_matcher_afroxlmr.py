"""Матчер на afro-xlmr-large-76L (единственная база с реальным Luganda) — контрастив на train+val.

afro-xlmr — raw MLM, нужен mean pooling + контрастив. Цель: поднять Lug_Uga (BGE-M3 луганду не видел).
Рецепт как bge-m3-ft-tv: anchor-positive пары (вопросы с одним ответом) + hard-neg mining.
"""
import random
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, models)
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.util import mine_hard_negatives

BASE = sys.argv[1] if len(sys.argv) > 1 else 'Davlan/afro-xlmr-large-76L'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'models/afroxlmr-ft-tv'
EPOCHS = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
both = pd.concat([tr, vl], ignore_index=True)

anchors, positives = [], []
for sub, g in both.groupby('subset'):
    for qs in g.groupby('output')['input'].apply(list):
        if len(qs) < 2:
            continue
        random.shuffle(qs)
        for a, b in zip(qs, qs[1:]):
            anchors.append(str(a)); positives.append(str(b))
ds = Dataset.from_dict({'anchor': anchors, 'positive': positives})
print('пар:', len(ds), flush=True)

# собираем sentence-transformer из raw MLM: transformer + mean pooling
word = models.Transformer(BASE, max_seq_length=160)
pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode='mean')
model = SentenceTransformer(modules=[word, pool], device='cuda')

# БЕЗ hard-neg mining: raw afro-xlmr эмбеддинги не разделяют, mining отсекает всё.
# Контрастив с in-batch негативами (MNRL) обучает с нуля.
loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)
args = SentenceTransformerTrainingArguments(
    output_dir=OUT + '-ckpt', num_train_epochs=EPOCHS, per_device_train_batch_size=96,
    learning_rate=2e-5, warmup_ratio=0.1, bf16=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy='no', logging_steps=50, seed=SEED, report_to=[])
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
trainer.train()
model.save_pretrained(OUT)
print('saved', OUT, flush=True)
