import sys; from lab import *
X,fu=load(False);U=universe(X);c=X["c"];v=[]
def don(a,b): s=pd.DataFrame(np.nan,index=c.index,columns=c.columns); s[b]=0.; s[a]=1.; return s.ffill()
for n in (30,40,50,60,80,100):
    m=n//2; s=don(c>=c.rolling(n).max(),c<=c.rolling(m).min())-don(c<=c.rolling(n).min(),c>=c.rolling(m).max())
    v.append(st(run(s,X,fu,U)[0])["sh"]); print(n,round(v[-1],2))
sys.exit(0 if min(v)>.6 else 1)
