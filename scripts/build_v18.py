"""v18 = v14, но Aka из beam4_lp0.7 генерации (decode-winner). Eng_Gha/Amh/POOL = v14."""
import re, pandas as pd
tr = pd.read_csv('data/Train.csv'); ts = pd.read_csv('data/Test.csv'); vl = pd.read_csv('data/Val.csv')
embavg = pd.read_csv('outputs/retr_embavg_test.csv').set_index('ID')['pred']
afbeam = pd.read_csv('outputs/gen_afrique_aka_beam_test.csv').set_index('ID')['pred']  # <-- Aka beam
raft = pd.read_csv('outputs/gen_raft_afrique_test.csv').set_index('ID')['pred']
gtv = pd.read_csv('outputs/gen_gemma4_models_gemma4-tv_final_Aka_Gha-Eng_Gha-Amh_Eth_test.csv').set_index('ID')['pred']
POOL = {'Lug_Uga', 'Eng_Uga', 'Eng_Ken', 'Swa_Ken', 'Eng_Eth'}
URL = re.compile(r'\(?https?://[^\s)]*\)?')
def clean(t):
    t = URL.sub('', str(t)); t = re.sub(r'\s{2,}', ' ', t).strip()
    ss = re.split(r'(?<=[.!?])\s+', t); o = []; s = set()
    for x in ss:
        k = x.strip().lower()
        if k and k not in s: o.append(x); s.add(k)
    return ' '.join(o).strip()
def snap_trim(t, T):
    ss = re.split(r'(?<=[.!?])\s+', t); cum = 0; best = t; bd = 1e9; acc = []
    for s in ss:
        acc.append(s); cum += len(s.split()); d = abs(cum - T)
        if d < bd: bd = d; best = ' '.join(acc)
        if cum >= T: break
    return best.strip()
def pred_for(r):
    if r.subset in POOL: return str(embavg.get(r.ID, ''))
    if r.subset == 'Aka_Gha': return snap_trim(clean(str(afbeam.get(r.ID, ''))), 120)  # beam
    if r.subset == 'Eng_Gha': return clean(str(raft.get(r.ID, '')))
    if r.subset == 'Amh_Eth': return clean(str(gtv.get(r.ID, '')))
    return str(embavg.get(r.ID, ''))
rows = [{'ID': r.ID, 'pred': pred_for(r)} for r in ts.itertuples()]
out = pd.DataFrame(rows); out.to_csv('outputs/router_v18_test.csv', index=False)
miss = sum(1 for r in ts.itertuples() if r.subset == 'Aka_Gha' and not str(afbeam.get(r.ID, '')).strip())
print('Aka без beam-предсказания:', miss, '| строк:', len(out), '| пустых:', (out.pred.astype(str).str.strip() == '').sum())
