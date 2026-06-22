"""Ретрив с embedding-averaging (model-soup) на test для pool-субсетов.

Для каждого субсета: усреднение L2-norm эмбеддингов bge-m3-ft-tv + afroxlmr-ft-tv с весом W,
kNN top-1 (или per-subset конфиг). Eng_Ken — чистый bge (avg вредит). Пул = train+val.
Выход: outputs/retr_embavg_test.csv
"""
import sys

import numpy as np
import pandas as pd

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
ts = pd.read_csv('data/Test.csv')
e_bge = np.load('outputs/emb_bge-m3-ft-tv.npz')
e_afr = np.load('outputs/emb_afroxlmr-ft-tv.npz')
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
PURE_BGE = {'Eng_Ken'}  # где avg вредит — чистый bge

pool_df = pd.concat([tr, vl], ignore_index=True)


def norm(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


# объединённые эмбеддинги пула (train+val)
def pool_emb(e):
    return np.vstack([e['train'], e['val']])


preds = pd.Series(index=ts.index, dtype=object)
for sub in ts.subset.unique():
    pmask = (pool_df.subset == sub).values
    qmask = (ts.subset == sub).values
    answers = pool_df[pmask].output.astype(str).values

    Pb = norm(pool_emb(e_bge)[pmask]); Qb = norm(e_bge['test'][qmask])
    if sub in PURE_BGE:
        S = Qb @ Pb.T
    else:
        Pa = norm(pool_emb(e_afr)[pmask]); Qa = norm(e_afr['test'][qmask])
        Pavg = norm((1 - W) * Pb + W * Pa)
        Qavg = norm((1 - W) * Qb + W * Qa)
        S = Qavg @ Pavg.T
    best = S.argmax(1)
    preds.loc[ts.index[qmask]] = answers[best]
    print(f'{sub}: {qmask.sum()} ({"pure-bge" if sub in PURE_BGE else "avg"})', flush=True)

out = ts[['ID']].copy()
out['pred'] = preds.values
out.to_csv('outputs/retr_embavg_test.csv', index=False)
print('saved outputs/retr_embavg_test.csv')
