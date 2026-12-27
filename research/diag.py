from mix import *
X,fu=load(True);U=universe(X);s,l=mix(X["c"]);r=X["c"].pct_change(fill_method=None).fillna(0)
p,w=run(s,X,fu,U);h=slice(HOLD,None);W=w.loc[h];g=(W*r.loc[h]);c=g.sum().sort_values()*100
print("lordo per coin: migliori",c[::-1].head(6).round(1).to_dict(),"peggiori",c.head(4).round(1).to_dict(),"tot",round(c.sum(),1),"coin usate",(W.abs().sum()>0).sum())
print("long %",round(g.where(W>0).sum().sum()*100,1),"short %",round(g.where(W<0).sum().sum()*100,1))
top=list(c.index[-3:]); print("senza le 3 migliori (ricalcolo universo):",st(run(s,X,fu,U.assign(**{k:False for k in top}))[0].loc[h]))
cov=(W.abs()*fu.loc[h].notna()).sum().sum()/W.abs().sum().sum(); print("esposizione con funding noto",round(cov,2),"funding pagato %",round((W*fu.loc[h].fillna(0)).sum().sum()*100,2))
print("costi pagati %",round(W.diff().abs().sum().sum()*COST*100,2),"| costi 4x",st(run(s,X,fu,U,4*COST)[0].loc[h]))
q=p.loc[h].sort_values(); print("migliori 5 giorni",(q[-5:]*100).round(1).tolist(),"peggiori",(q[:5]*100).round(1).tolist(),"| vol annua %",round(p.loc[h].std()*365**.5*100,1))
a=p; print("tutto 2021-26",st(a),"IC",ci(a)); print("per anno %",{y:round(100*((1+x).prod()-1),1) for y,x in a.groupby(a.index.year)})
