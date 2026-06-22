import re, numpy as np, pandas as pd, sys
sys.path.insert(0,"scripts")
from score import rouge_pair, score_frame
tr=pd.read_csv("data/Train.csv"); ts=pd.read_csv("data/Test.csv"); vl=pd.read_csv("data/Val.csv")
embavg=pd.read_csv("outputs/retr_embavg_test.csv").set_index("ID")["pred"]
af=pd.read_csv("outputs/gen_afrique_Aka_Gha-Eng_Gha_test.csv").set_index("ID")["pred"]
gtv=pd.read_csv("outputs/gen_gemma4_models_gemma4-tv_final_Aka_Gha-Eng_Gha-Amh_Eth_test.csv").set_index("ID")["pred"]
POOL={"Lug_Uga","Eng_Uga","Eng_Ken","Swa_Ken","Eng_Eth"}
URL=re.compile(r"\(?https?://[^\s)]*\)?")
def clean(t):
    t=URL.sub("",t); t=re.sub(r"\s{2,}"," ",t).strip()
    sents=re.split(r"(?<=[.!?])\s+",t); out=[]; seen=set()
    for s in sents:
        k=s.strip().lower()
        if k and k not in seen: out.append(s); seen.add(k)
    return " ".join(out).strip()
def snap_trim(t,T):
    sents=re.split(r"(?<=[.!?])\s+",t)
    cum=0; best=t; bestd=1e9; acc=[]
    for s in sents:
        acc.append(s); cum+=len(s.split()); d=abs(cum-T)
        if d<bestd: bestd=d; best=" ".join(acc)
        if cum>=T: break
    return best.strip()

def pred_for(r):
    if r.subset in POOL: return str(embavg.get(r.ID,""))
    if r.subset=="Aka_Gha": return snap_trim(clean(str(af.get(r.ID,""))),120)
    if r.subset=="Eng_Gha": return clean(str(af.get(r.ID,"")))
    if r.subset=="Amh_Eth": return clean(str(gtv.get(r.ID,"")))
    return str(embavg.get(r.ID,""))

rows=[{"ID":r.ID,"pred":pred_for(r)} for r in ts.itertuples()]
pd.DataFrame(rows).to_csv("outputs/router_v13_test.csv",index=False)
print("saved outputs/router_v13_test.csv")

# val-оценка того же рецепта (генерация из val-файлов, pool — нативный embavg недоступен на val тут; оценим только ген-субсеты)
genv=pd.read_csv("outputs/gen_afrique_Aka_Gha-Eng_Gha_val.csv").set_index("ID")["pred"]
amhv=pd.read_csv("outputs/gen_gemma4_models_gemma4-tv_final_Aka_Gha-Eng_Gha-Amh_Eth_val.csv").set_index("ID")["pred"]
def vpred(r):
    if r.subset=="Aka_Gha": return snap_trim(clean(str(genv.get(r.ID,""))),120)
    if r.subset=="Eng_Gha": return clean(str(genv.get(r.ID,"")))
    if r.subset=="Amh_Eth": return clean(str(amhv.get(r.ID,"")))
    return None
for sub in ["Aka_Gha","Eng_Gha","Amh_Eth"]:
    g=vl[vl.subset==sub]; sc=np.mean([sum(rouge_pair(vpred(r),o))/2 for r,o in zip(g.itertuples(),g.output.astype(str))])
    print("val %s v13-recipe = %.4f" % (sub, sc))
