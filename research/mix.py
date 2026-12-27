from lab import *
def mix(c):
    def don(a,b): s=pd.DataFrame(np.nan,index=c.index,columns=c.columns); s[b]=0.; s[a]=1.; return s.ffill()
    up=[];dn=[]
    for n in (30,40,50,60,80,100):
        m=n//2; up.append(don(c>=c.rolling(n).max(),c<=c.rolling(m).min())); dn.append(don(c<=c.rolling(n).min(),c>=c.rolling(m).max()))
    return sum(up)/6-sum(dn)/6, sum(up)/6
if __name__=="__main__":
    X,fu=load(False);U=universe(X);s,l=mix(X["c"]);mid=pd.Timestamp("2023-07-01");p=run(s,X,fu,U)[0]
    g=dict(meta1=st(p[:mid])["sh"],meta2=st(p[mid:])["sh"],costi2x=st(run(s,X,fu,U,2*COST)[0])["sh"],ritardo=st(run(s,X,fu,U,lag=1)[0])["sh"])
    f=lambda d:{a:round(float(b),2) for a,b in d.items()}
    print("RICERCA mix",f(st(p)),f(g),"IC",ci(p)); print("RICERCA mix solo long",f(st(run(l,X,fu,U)[0])))
    if min(g.values())<=.6: raise SystemExit("NON PASSA: resta chiuso")
    print("PASSA: apro gli ultimi 12 mesi")
    X,fu=load(True);U=universe(X);S=signals(X,fu,U);S["MIX"],S["MIX_solo_long"]=mix(X["c"])
    for k in("MIX","MIX_solo_long","compra_tieni","solo_BTC","app_attuale"):
        q,w=run(S[k],X,fu,U); q=q.loc[HOLD:]; print(k,f(st(q)),"IC Sharpe",ci(q))
        if k=="MIX":
            q.to_csv("mix_finale.csv"); print("  per trimestre %",(q.groupby(q.index.to_period("Q")).sum()*100).round(1).to_dict(),"| costi2x",f(st(run(S[k],X,fu,U,2*COST)[0].loc[HOLD:])),"| esposizione media",round(w.loc[HOLD:].abs().sum(axis=1).mean(),2))
