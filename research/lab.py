"""Uso: lab.py            -> solo periodo di ricerca
      lab.py open NOME  -> apre il periodo finale, per una sola regola"""
import sys,json,glob,os
sys.path.insert(0,'/home/user/webapp')
import numpy as np,pandas as pd
from indicators import add_indicators
HOLD=pd.Timestamp("2025-12-27"); START=pd.Timestamp("2021-01-01"); COST=.001; TV=.20
def load(opened):
    P={}
    for f in glob.glob("hl/*.json"):
        r=json.load(open(f))
        if len(r)<150: continue
        d=pd.DataFrame({k:[float(x[k]) for x in r] for k in "ohlcv"},index=pd.to_datetime([x["t"] for x in r],unit="ms").normalize())
        P[f[3:-5]]=d[~d.index.duplicated()]
    g=lambda k:pd.DataFrame({c:d[k] for c,d in P.items()}).sort_index()
    X={k:g(k) for k in "ohlcv"}
    F={}
    for f in glob.glob("as/*.json"):
        c=f[3:-9]; c="k"+c[4:] if c.startswith("1000") else c
        fr=json.load(open(f))["f"]
        if c in P and fr:
            s=pd.Series([float(a[1]) for a in fr],index=pd.to_datetime([a[0] for a in fr],unit="ms").normalize()); F[c]=s.groupby(level=0).sum()
    fu=pd.DataFrame(F).reindex(X["c"].index).reindex(columns=X["c"].columns)
    last=pd.Timestamp("2026-12-26") if opened else HOLD-pd.Timedelta(days=1)
    return {k:v.loc[:last] for k,v in X.items()},fu.loc[:last]
def universe(X):
    c,v=X["c"],X["v"]; ok=c.notna()&(c.notna().rolling(120).sum()>=120)&(c.pct_change(fill_method=None).rolling(10).std()>0)
    dv=(c*v).rolling(30).mean().where(ok); rk=dv.rank(axis=1,ascending=False)
    live=(dv>0).sum(axis=1)>=30   # da quando Hyperliquid ha volumi: solo le 30 più scambiate
    return ok.where(~live,(rk<=30)&(dv>0))
def signals(X,fu,U):
    c=X["c"]; r=c.pct_change(fill_method=None); S={}
    ts=lambda n:np.sign(c/c.shift(n)-1)
    S["trend30"]=ts(30); S["trend90"]=ts(90); S["trend_mix"]=(ts(20)+ts(60)+ts(120))/3
    hi,lo=c.rolling(50).max(),c.rolling(50).min(); xl,xh=c.rolling(25).min(),c.rolling(25).max()
    def don(a,b): 
        s=pd.DataFrame(np.nan,index=c.index,columns=c.columns); s[b]=0.; s[a]=1.; return s.ffill()
    S["canale50"]=don(c>=hi,c<=xl)-don(c<=lo,c>=xh)
    for k in list(S): S[k+"_solo_long"]=S[k].clip(lower=0)
    def xs(sig,every,q=.2):
        p=sig.where(U).rank(axis=1,pct=True); s=(p>1-q).astype(float)-(p<=q).astype(float)
        keep=pd.Series(np.arange(len(s))%every==0,index=s.index); return s.where(keep,axis=0).ffill()
    S["relativo14"]=xs(c/c.shift(14)-1,7); S["relativo30"]=xs(c/c.shift(30)-1,7)
    S["rimbalzo3"]=xs(-(c/c.shift(3)-1),3); S["funding7"]=xs(-fu.rolling(7,min_periods=5).mean(),7)
    sc=pd.DataFrame({k:add_indicators(pd.DataFrame({"Open":X["o"][k],"High":X["h"][k],"Low":X["l"][k],"Close":c[k]}))["Score"] for k in c}).reindex(c.index)
    S["app_attuale"]=(sc>=65).astype(float)-(sc<=35).astype(float)
    S["compra_tieni"]=c.notna().astype(float); b=c*0.; b["BTC"]=1.; S["solo_BTC"]=b
    return S
def run(sig,X,fu,U,cost=COST,lag=0):
    r=X["c"].pct_change(fill_method=None); vol=r.rolling(30,min_periods=20).std()
    w=(sig.where(U,0)/vol.clip(lower=.01)).replace([np.inf,-np.inf],np.nan).fillna(0)
    w=w.div((1/vol.clip(lower=.01)).where(U).sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    R=r.fillna(0).to_numpy(); W=w.to_numpy(); L=np.zeros(len(W))
    for i in range(60,len(W)):   # volatilità attesa del portafoglio, esposizione massima 1x
        g=np.abs(W[i]).sum()
        if g: L[i]=min(TV/max((R[i-59:i+1]@W[i]).std()*365**.5,1e-6),1/g)
    w=pd.DataFrame(W*L[:,None],w.index,w.columns).shift(1+lag).fillna(0)
    pnl=(w*r.fillna(0)).sum(axis=1)-(w*fu.fillna(0)).sum(axis=1)-w.diff().abs().sum(axis=1).fillna(0)*cost
    return pnl.loc[START:],w.loc[START:]
def st(p):
    if len(p)<30 or p.std()==0: return dict(ann=np.nan,sh=np.nan,dd=np.nan)
    e=(1+p).cumprod(); return dict(ann=100*(e.iloc[-1]**(365/len(p))-1),sh=p.mean()/p.std()*365**.5,dd=100*(e/e.cummax()-1).min())
def ci(p,n=2000,b=20):
    x=p.to_numpy(); g=np.random.default_rng(0); k=len(x)//b+1; o=[]
    for _ in range(n):
        y=x[((g.integers(0,len(x),k)[:,None]+np.arange(b))%len(x)).ravel()[:len(x)]]; o.append(y.mean()/y.std()*365**.5)
    return np.percentile(o,[2.5,97.5]).round(2)
if __name__=="__main__":
    op=len(sys.argv)>2; X,fu=load(op); U=universe(X); S=signals(X,fu,U)
    print("coin",X["c"].shape[1],"date",X["c"].index[0].date(),X["c"].index[-1].date(),"| universo medio per anno",U.sum(axis=1).groupby(U.index.year).mean().round().to_dict(),"| funding coin",fu.notna().any().sum())
    if not op:
        mid=pd.Timestamp("2023-07-01"); rows=[]
        for k,s in S.items():
            p,w=run(s,X,fu,U)
            if k=="funding7": p=p.loc["2023-01-01":];w=w.loc["2023-01-01":]
            a=st(p); rows.append(dict(regola=k,**a,sh_1=st(p[:mid])["sh"],sh_2=st(p[mid:])["sh"],sh_costi2x=st(run(s,X,fu,U,2*COST)[0])["sh"],sh_ritardo1g=st(run(s,X,fu,U,lag=1)[0])["sh"],giro_annuo=w.diff().abs().sum(axis=1).mean()*365))
        print(pd.DataFrame(rows).set_index("regola").round(2).to_string())
    else:
        for k in [sys.argv[2],"compra_tieni","solo_BTC","app_attuale"]:
            p=run(S[k],X,fu,U)[0].loc[HOLD:]; print(k,{a:round(float(b),2) for a,b in st(p).items()},"IC95 Sharpe",ci(p))
