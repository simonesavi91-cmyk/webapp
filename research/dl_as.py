import json,os,time
from net import *
now=int(time.time()*1000); s=[x["symbol"] for x in get(AS+"exchangeInfo")["symbols"] if x["symbol"].endswith("USDT") and x.get("contractType")=="PERPETUAL"]
print(len(s),"simboli",flush=True)
for c in s:
    f=f"as/{c}.json"
    if os.path.exists(f): continue
    try:
        k=get(f"{AS}klines?symbol={c}&interval=1d&limit=1500")
        fr=[];st=k[0][0] if k else now
        while k and st<now:
            r=get(f"{AS}fundingRate?symbol={c}&startTime={st}&limit=1000"); fr+=r
            if len(r)<1000: break
            st=r[-1]["fundingTime"]+1
        json.dump({"k":k,"f":[[x["fundingTime"],x["fundingRate"]] for x in fr]},open(f,"w"))
    except Exception as e: print("ERR",c,repr(e)[:80],flush=True)
    time.sleep(.35)
print("FINE",flush=True)
