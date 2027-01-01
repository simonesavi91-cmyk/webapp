import json,sys,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
N,COST,TP,SL=800,.002,.035,.07
def build(dr,need,a,b,beg):
    ix=pd.date_range(a,pd.Timestamp(b)-pd.Timedelta(hours=1),freq="h"); H={}
    for s in json.load(open(need)):
        r=json.load(open(f"{dr}/{s}.json"))
        if len(r)<960: continue
        d=pd.DataFrame(r,columns=list("tohlc")).astype(float); d.index=pd.to_datetime(d.t,unit="ms"); H[s]=d[~d.index.duplicated()].reindex(ix)
    S=list(H); A={k:np.stack([H[s][k].to_numpy() for s in S],1).reshape(-1,24,len(S)) for k in "ohlc"}; days=ix[::24]; D=lambda x:pd.DataFrame(x,days,S)
    o,h,l,c=D(A["o"][:,0]),D(A["h"].max(1)),D(A["l"].min(1)),D(A["c"][:,-1]); vol={};fu={}
    for s in S:
        j=json.load(open(f"as/{s}.json")); vol[s]=pd.Series([float(x[7]) for x in j["k"]],index=pd.to_datetime([x[0] for x in j["k"]],unit="ms"))
        if j["f"]: q=pd.Series([float(x[1]) for x in j["f"]],index=pd.to_datetime([x[0] for x in j["f"]],unit="ms").normalize()); fu[s]=q.groupby(level=0).sum()
    vol=pd.DataFrame(vol).reindex(index=days,columns=S); fu=pd.DataFrame(fu).reindex(index=days,columns=S)
    ret=c/o-1; sg=np.sign(ret); rg=((h-l)/o).rolling(14).mean(); rk=vol.rolling(30,min_periods=30).mean().rank(axis=1,ascending=False); U=(rk<=30)&(rg>=.05)
    rep=lambda s:D(np.repeat(np.asarray(s,float)[:,None],len(S),1)); btc=ret["BTCUSDT"]; last6=D(A["c"][:,-1]/A["o"][:,18]-1)
    F=dict(mossa=ret.abs(),volatilita14=rg,mossa_su_volatilita=ret.abs()/rg,escursione_ieri=(h-l)/o,volume_anomalo=vol/vol.rolling(30).mean(),
      distanza_dall_estremo=((h-c)/(h-l)).where(sg>0,(c-l)/(h-l)),ultime6h_a_favore=sg*last6,trend7_a_favore=sg*(c/c.shift(7)-1),trend20_a_favore=sg*(c/c.shift(20)-1),
      estensione_da_media20=sg*(c/c.rolling(20).mean()-1),btc_a_favore=sg*rep(btc),volatilita_btc=rep(rg["BTCUSDT"]),funding_contro=sg*fu,
      mercato_a_favore=sg*rep(ret.where(rk<=30).mean(axis=1)),coin_concordi=rep((sg.where(rk<=30)>0).sum(axis=1)/30).where(sg>0,1-rep((sg.where(rk<=30)>0).sum(axis=1)/30)),
      mossa_2giorni_a_favore=sg*(c/c.shift(2)-1),long=(sg>0).astype(float),posizione_volume=rk,weekend=rep(((days+pd.Timedelta(days=1)).dayofweek>=5).astype(float)))
    x=ret.abs().where(U&sg.ne(0)&o.shift(-1).notna()&c.shift(-1).notna()).rank(axis=1,ascending=False,method="first").to_numpy()
    d,s=np.nonzero(x<=10); m=(d+1<len(days)); d,s=d[m],s[m]; m=days[d+1]>=beg; d,s=d[m],s[m]; z=sg.to_numpy()[d,s]; n=d+1
    e=A["o"][n,0,s]; hi,lo=A["h"][n,:,s]/e[:,None]-1,1-A["l"][n,:,s]/e[:,None]; L=z[:,None]>0; fav,adv=np.where(L,hi,lo),np.where(L,lo,hi)
    ft=np.where((fav>=TP).any(1),(fav>=TP).argmax(1),99); fs=np.where((adv>=SL).any(1),(adv>=SL).argmax(1),99); half=np.where((adv>=TP).any(1),(adv>=TP).argmax(1),99)
    r=z*(A["c"][n,-1,s]/e-1); gap=z*(A["o"][n,np.minimum(fs,23),s]/e-1); r=np.where((ft<99)&(ft<fs),TP,r); stop=(fs<99)&(fs<=ft); r=np.where(stop,np.minimum(-SL,gap),r)
    T=pd.DataFrame({k:np.asarray(v.to_numpy(),float)[d,s] for k,v in F.items()}); T["day"]=days[n]; T["rank"]=x[d,s]; T["stop"]=stop; T["usdt"]=N*(r-COST); T["meta_stop"]=half<ft; return T,list(F)
def line(t,n): g=t.groupby("day").usdt.sum(); return f"{n:34} op {len(t):5} stop {100*t.stop.mean():4.1f}% vinte {100*(t.usdt>0).mean():4.1f}% usdt/op {t.usdt.mean():+6.2f} (±{1.96*g.std()*len(g)**.5/len(t):.2f}) "
tr,f=build("h1","need.json","2025-06-20","2026-12-27",pd.Timestamp("2025-08-01")); tr[f]=tr[f].fillna(tr[f].median()); med=tr[f].median()
print(line(tr[tr["rank"]<=4],"STUDIO prime 4")); print(line(tr,"STUDIO prime 10"))
h=tr[tr.meta_stop]; print(f"già a -3,5%: poi vanno in stop {100*h.stop.mean():.0f}%, n {len(h)}")
rows=[]
for k in f:
    q=pd.qcut(tr[k].rank(method="first"),3,labels=False); rows.append([k,auc(tr.stop,tr[k]),*[100*tr.stop[q==i].mean() for i in range(3)],*[tr.usdt[q==i].mean() for i in range(3)]])
R=pd.DataFrame(rows,columns="segnale auc stop_basso stop_medio stop_alto usdt_basso usdt_medio usdt_alto".split()); print(R.reindex((R.auc-.5).abs().sort_values(ascending=False).index).round(2).to_string(index=False))
M={"logistico":lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=500)),"alberi":lambda:HGB(max_depth=3,learning_rate=.03,max_iter=120,min_samples_leaf=100,l2_regularization=5)}
q=tr.day.rank(method="dense")/tr.day.nunique()
for n,mk in M.items():
    P=[]
    for i in(2,3,4):   # solo passato -> futuro
        a,b=tr[q<=i/5],tr[(q>i/5)&(q<=(i+1)/5)]; m=mk().fit(a[f],a.stop); u=b.copy(); u["p"]=m.predict_proba(b[f])[:,1]; u["cut"]=np.quantile(m.predict_proba(a[f])[:,1],.7); P.append(u)
    u=pd.concat(P); t=u[u["rank"]<=4]; print(f"\n{n}: AUC stop {auc(u.stop,u.p):.3f}"); print(line(t,"  prime 4 senza filtro")); print(line(t[t.p<=t.cut],"  tolte le più a rischio")); print(line(t[t.p>t.cut],"  le scartate"))
if len(sys.argv)>1:
    te,_=build("h0","need0.json","2023-11-15","2025-06-20",pd.Timestamp("2024-01-01")); te[f]=te[f].fillna(med); t=te[te["rank"]<=4].copy(); print("\n=== VERIFICA 2024-01 / 2025-06 ==="); print(line(t,"prime 4 senza filtro"))
    for n,mk in M.items():
        m=mk().fit(tr[f],tr.stop); cut=np.quantile(m.predict_proba(tr[f])[:,1],.7); p=m.predict_proba(t[f])[:,1]; k=t[p<=cut]; print(f"{n}: AUC {auc(t.stop,p):.3f}"); print(line(k,"  con filtro")); print(line(t[p>cut],"  le scartate"))
        g=np.random.default_rng(0); rnd=[t.usdt.to_numpy()[g.permutation(len(t))[:len(k)]].mean() for _ in range(3000)]; print(f"  scarti casuali che fanno meglio del filtro: {100*np.mean(np.array(rnd)>=k.usdt.mean()):.1f}%")
def btcf(t,n):
    k=t[t.btc_a_favore>0]; print(f"\nBTC stessa direzione, {n}"); print(line(k,"  con filtro")); print(line(t[t.btc_a_favore<=0],"  le scartate"))
    g=np.random.default_rng(0); D=t.day.unique(); S=t.assign(w=t.btc_a_favore>0).groupby("day").apply(lambda x:pd.Series([x.usdt[x.w].sum(),x.w.sum(),x.usdt[~x.w].sum(),(~x.w).sum()])).to_numpy()
    b=S[g.integers(0,len(S),(3000,len(S)))].sum(1); df=b[:,0]/b[:,1]-b[:,2]/b[:,3]; print("  differenza tenute-scartate, IC95:",np.percentile(df,[2.5,97.5]).round(2),"usdt/giorno con filtro",round(k.usdt.sum()/len(D),2))
btcf(tr[tr["rank"]<=4],"STUDIO")
if len(sys.argv)>1: btcf(t,"VERIFICA")
