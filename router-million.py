import aiohttp, asyncio, secrets
from aiohttp import web
P='192.168.45.96'
D='192.168.45.97'
async def serve(req):
    b=await req.json()
    room=secrets.randbits(60)
    rank=b.pop('prefill_rank',None)
    if rank is not None:
        b['disagg_prefill_dp_rank']=rank
    b.update(bootstrap_host=P,bootstrap_port=28126,bootstrap_room=room)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as client:
        async def prefill():
            async with client.post(f'http://{P}:25126/v1/completions',json=dict(b,max_tokens=1,stream=False,stream_options=None,**({"routed_dp_rank":rank} if rank is not None else {}))) as p:
                t=await p.text()
                print(room,p.status,t[:350],flush=True)
                p.raise_for_status()
        task=asyncio.create_task(prefill())
        async with client.post(f'http://{D}:25126/v1/completions',json=b) as d:
            r=web.StreamResponse(status=d.status,headers={'Content-Type':d.headers.get('Content-Type','application/json')})
            await r.prepare(req)
            async for chunk in d.content.iter_any():
                await r.write(chunk)
            await task
            await r.write_eof()
            return r
app=web.Application(client_max_size=32000000)
app.router.add_post('/v1/completions',serve)
web.run_app(app,host='127.0.0.1',port=39089)
