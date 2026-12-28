import array, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
length=int(sys.argv[1])
prefix=array.array('I',open('/tmp/pd1228/tokens.bin','rb').read())[:length]
def warm(rank):
    body=dict(model='dsv41',prompt=prefix.tolist(),max_tokens=1,temperature=0,prefill_rank=rank)
    req=urllib.request.Request('http://127.0.0.1:39089/v1/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=3600) as response:
        print(rank,response.read().decode()[:300],flush=True)
with ThreadPoolExecutor(max_workers=4 if length>500000 else 1) as pool:
    list(pool.map(warm,range(int(sys.argv[2]) if len(sys.argv)>2 else 8)))
