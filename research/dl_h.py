import json,os,time,glob,pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
from net import *
T0=int(pd.Timestamp("2025-06-20").timestamp()*1000); T1=int(pd.Timestamp("2026-12-27").timestamp()*1000)
hl={x["name"] for x in json.load(open("hl_meta.json"))}; V={}
for f in glob.glob("as/*.json"):
    s=f[3:-5]; b=s[:-4]; b="k"+b[4:] if b.startswith("1000") else b
    k=json.load(open(f))["k"]
    if b in hl and k: V[s]=pd.Series([float(x[7]) for x in k],index=pd.to_datetime([x[0] for x in k],unit="ms"))
v=pd.DataFrame(V).sort_index().rolling(30,min_periods=30).mean(); r=v.rank(axis=1,ascending=False).loc["2025-06-25":"2026-12-26"]
need=[c for c in r if (r[c]<=30).any()]; json.dump(need,open("need.json","w")); print(len(need),"simboli",flush=True)
def one(s):
    f=f"h1/{s}.json"
    if os.path.exists(f): return
    out=[];t=T0
    while t<T1:
        q=get(f"{AS}klines?symbol={s}&interval=1h&limit=1500&startTime={t}&endTime={T1-1}")
        if not q: break
        out+=[x[:5] for x in q]; t=q[-1][0]+3600000; time.sleep(.6)
        if len(q)<1500: break
    json.dump(out,open(f,"w"))
with ThreadPoolExecutor(3) as e: list(e.map(one,need))
print("FINE",flush=True)
