import json,glob,sys,numpy as np,pandas as pd
CUT=pd.Timestamp("2026-08-27"); BEG=pd.Timestamp("2025-08-01"); N=800; COST=.002; K=4
op=len(sys.argv)>1; END=pd.Timestamp("2026-12-27") if op else CUT
H={}
for s in json.load(open("need.json")):
    r=json.load(open(f"h1/{s}.json"))
    if len(r)<24*40: continue
    d=pd.DataFrame(r,columns=list("tohlc")).astype(float); d.index=pd.to_datetime(d.t,unit="ms"); H[s]=d.loc[:END-pd.Timedelta(hours=1)]
ix=pd.date_range("2025-06-20",END-pd.Timedelta(hours=1),freq="h"); syms=list(H)
A={k:np.stack([H[s][k].reindex(ix).to_numpy() for s in syms],1).reshape(-1,24,len(syms)) for k in "ohlc"}
days=ix[::24]; D=lambda a:pd.DataFrame(a,days,syms)
o,h,l,c=D(A["o"][:,0]),D(A["h"].max(1)),D(A["l"].min(1)),D(A["c"][:,-1])   # NaN se il giorno è incompleto
vol={};fu={}
for s in syms:
    j=json.load(open(f"as/{s}.json")); vol[s]=pd.Series([float(x[7]) for x in j["k"]],index=pd.to_datetime([x[0] for x in j["k"]],unit="ms"))
    if j["f"]: q=pd.Series([float(x[1]) for x in j["f"]],index=pd.to_datetime([x[0] for x in j["f"]],unit="ms").normalize()); fu[s]=q.groupby(level=0).sum()
vol=pd.DataFrame(vol).reindex(days)[syms]; fu=pd.DataFrame(fu).reindex(index=days,columns=syms)
rng=((h-l)/o).rolling(14).mean(); ret=c/o-1
U=(vol.rolling(30,min_periods=30).mean().rank(axis=1,ascending=False)<=30)&(rng>=.05)
mv=pd.concat([(h/o-1),(1-l/o)]).groupby(level=0).max(); t=mv.shift(-1)>=.035
R={}
a=ret.abs(); sg=np.sign(ret); sv=vol/vol.rolling(30).mean(); bull=(c>=c.rolling(30).max().shift()).astype(float); w=np.sign(c/c.shift(20)-1)
R["segui_chi_si_e_mosso"]=(a,sg); R["contro_chi_si_e_mosso"]=(a,-sg); R["segui_volume_anomalo"]=(sv,sg); R["contro_volume_anomalo"]=(sv,-sg)
R["trend20_sui_piu_volatili"]=(rng,w); R["contro_funding_estremo"]=(fu.abs(),-np.sign(fu)); b=sg["BTCUSDT"]
R["direzione_di_BTC"]=(rng,pd.DataFrame(np.repeat(b.to_numpy()[:,None],len(syms),1),days,syms))
rs=np.random.default_rng(1); R["moneta_al_volo"]=(rng,D(rs.choice([-1.,1.],o.shape)))
def picks(rank,side):
    x=rank.where(U&side.ne(0)&side.notna()&o.shift(-1).notna()&c.shift(-1).notna()).rank(axis=1,ascending=False,method="first").to_numpy()
    d,s=np.nonzero(x<=K); m=d+1<len(days); d,s=d[m],s[m]; return d+1,s,side.to_numpy()[d,s]
def pnl(d,s,z,tp,sl):
    e=A["o"][d,0,s]; hi,lo=A["h"][d,:,s],A["l"][d,:,s]; op_=A["o"][d,:,s]
    fav=np.where(z[:,None]>0,hi/e[:,None]-1,1-lo/e[:,None]); adv=np.where(z[:,None]>0,1-lo/e[:,None],hi/e[:,None]-1)
    ft=np.where((fav>=tp).any(1),(fav>=tp).argmax(1),99); fs=np.where((adv>=sl).any(1),(adv>=sl).argmax(1),99)
    x=z*(A["c"][d,-1,s]/e-1); gap=z*(op_[np.arange(len(d)),np.minimum(fs,23)]/e-1)
    x=np.where((ft<99)&(ft<fs),tp,x); x=np.where((fs<99)&(fs<=ft),np.minimum(-sl,gap),x)
    return N*(x-COST)
def summ(d,p):
    g=pd.Series(p).groupby(days[d]).sum(); g=g.reindex(pd.date_range(g.index[0],g.index[-1]),fill_value=0); eq=1000+g.cumsum(); low=(eq<=200).to_numpy()
    return dict(op=len(p),vinte=100*(p>0).mean(),usdt_giorno=g.mean(),t=g.mean()/g.std()*len(g)**.5,giorni_30=100*(g>=30).mean(),giorni_meno30=100*(g<=-30).mean(),peggior_giorno=g.min(),calo_max=(eq-np.maximum(eq.cummax(),1000)).min(),conto_finito=str(g.index[low.argmax()].date()) if low.any() else "-")
EX={"3.5/3.5":(.035,.035),"3.5/1.75":(.035,.0175),"3.5/7":(.035,.07),"fine giornata":(9,.2)}
sel=(sys.argv[1],sys.argv[2]) if op else None; f0=CUT if op else BEG
print("contratti",len(syms),days[0].date(),days[-1].date()); m=slice(BEG,CUT-pd.Timedelta(days=2))
print("mosso >=3,5%% dall'apertura in una direzione: scelti %.0f%% | tutte le top30 %.0f%%"%(100*t.where(U).loc[m].stack().mean(),100*t.where(vol.rolling(30).mean().rank(axis=1,ascending=False)<=30).loc[m].stack().mean()))
rows=[]
for k,(r,z) in R.items():
    d,s,zz=picks(r,z); q=days[d]>=f0; d,s,zz=d[q],s[q],zz[q]
    for n,(tp,sl) in EX.items():
        if op and (k,n)!=sel and not(k=="moneta_al_volo" and n==sel[1]): continue
        rows.append(dict(regola=k,uscita=n,**summ(d,pnl(d,s,zz,tp,sl))))
print(pd.DataFrame(rows).sort_values("usdt_giorno",ascending=False).round(1).to_string(index=False))
