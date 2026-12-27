import json,time,urllib.request as u,urllib.error as ue
def get(url,body=None):
    for k in range(6):
        try:
            q=u.Request(url,json.dumps(body).encode() if body else None,{"Content-Type":"application/json","User-Agent":"python"})
            return json.load(u.urlopen(q,timeout=25))
        except ue.HTTPError as e:
            if e.code not in(429,418,500,502,503): raise
            time.sleep(5*2**k)
    raise RuntimeError("limite richieste")
HL="https://api.hyperliquid.xyz/info"; AS="https://fapi.asterdex.com/fapi/v1/"
