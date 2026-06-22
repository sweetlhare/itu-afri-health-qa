"""Кэширует эмбеддинги вопросов train/val/test в outputs/emb_<tag>.npz (CUDA/CPU автоопределение)."""
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

model_name = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else model_name.rstrip('/').split('/')[-1]

device = 'cuda' if torch.cuda.is_available() else 'cpu'
tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
ts = pd.read_csv('data/Test.csv')

model = SentenceTransformer(model_name, device=device)

out = {}
for name, df in [('train', tr), ('val', vl), ('test', ts)]:
    E = model.encode(df['input'].astype(str).tolist(), batch_size=128,
                     normalize_embeddings=True, show_progress_bar=True)
    out[name] = E.astype(np.float32)

np.savez_compressed(f'outputs/emb_{tag}.npz', **out)
print('saved', f'outputs/emb_{tag}.npz')
