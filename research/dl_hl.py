import json,os,time
from net import *
now=int(time.time()*1000); m=get(HL,{"type":"meta"})["universe"]; json.dump(m,open("hl_meta.json","w"))
print(len(m),"coin, tolte:",sum(bool(x.get("isDelisted")) for x in m),flush=True)
for x in m:
    c=x["name"]; f=f"hl/{c}.json"
    if os.path.exists(f): continue
    try: r=get(HL,{"type":"candleSnapshot","req":{"coin":c,"interval":"1d","startTime":0,"endTime":now}})
    except Exception as e: print("ERR",c,repr(e)[:80],flush=True); continue
    json.dump(r,open(f,"w")); time.sleep((20+len(r)/60)/1100*60)
print("FINE",flush=True)
