"""List low-cloud Sentinel-2 L2A scenes per tile from the public sentinel-cogs bucket."""
import re,json,urllib.request as u
from concurrent.futures import ThreadPoolExecutor as T
B="https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
get=lambda x:u.urlopen(x,timeout=40).read().decode()
def pre(tile,y,m):
    p=f"sentinel-s2-l2a-cogs/13/{tile[0]}/{tile[1:]}/{y}/{m}/"
    return re.findall(r"<CommonPrefixes><Prefix>([^<]+)",get(B+"?list-type=2&delimiter=/&prefix="+p))
def meta(p):
    n=p.rstrip('/').split('/')[-1]
    try:
        q=json.loads(get(B+p+n+".json"))["properties"]
        return n,q["eo:cloud_cover"],q.get("s2:nodata_pixel_percentage",q.get("sentinel:data_coverage")),q.get("s2:snow_ice_percentage"),q.get("s2:vegetation_percentage")
    except Exception as e: return n,999,str(e)[:40],0,0
jobs=[(t,y,m) for t in("SDD","TDE","SDC") for y in(2020,2021,2022,2023,2024,2025) for m in(6,7,8,9,10,11)]
with T(24) as ex:
    P=[p for l in ex.map(lambda j:pre(*j),jobs) for p in l]; R=list(ex.map(meta,P))
json.dump(R,open("data/raw/scenes.json","w"))
for t in("13SDD","13TDE","13SDC"):
    print(t)
    for n,c,nd,s,v in sorted(R,key=lambda r:r[0].split('_')[2]):
        d=n.split('_')[2]
        if n.split('_')[1]==t and c<6 and (nd is None or isinstance(nd,(int,float))and nd<12) and (d[4:6]!='08' ): print(d,n[:3],round(c,1),nd and round(nd),s and round(s,1),end=' | ')
    print()
