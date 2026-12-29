"""Warp Sentinel-2, 3DEP and LANDFIRE/NLCD to the common grid as .npy arrays."""
import sys,glob,numpy as np,rasterio as rio
from rasterio.warp import reproject,Resampling as R
from concurrent.futures import ProcessPoolExecutor as P
sys.path.insert(0,'scripts'); from grid import *
def job(a):
    name,files,dt,rs,fill,sn=a
    out=np.full((H,W),fill,dt)
    for f in files:
        tmp=np.full((H,W),fill,dt)
        with rio.open(f) as s:
            reproject(rio.band(s,1),tmp,dst_transform=T,dst_crs=CRS,src_nodata=sn if sn is not None else s.nodata,dst_nodata=fill,resampling=rs,warp_mem_limit=400)
        m=out==fill; out[m]=tmp[m]
    np.save(PROC+name+'.npy',out); return name,float((out==fill).mean())
J=[]
for db in sorted({f.split('_',2)[2][:-4] for f in glob.glob(RAW+'s2_*.tif')and[x.split('/')[-1] for x in glob.glob(RAW+'s2_*.tif')]}):
    fs=[RAW+f's2_{t}_{db}.tif' for t in('13SDD','13TDE','13SDC')]
    J.append(('s2_'+db,fs,'uint16',R.bilinear if db[-3:] in('B05','B11') else R.nearest,0,0))
J.append(('dem',sorted(glob.glob(RAW+'dem_*.tif')),'float32',R.bilinear,-9999,None))
for k in('EVT','EVH','EVC'): J.append((k,sorted(glob.glob(RAW+f'lf_{k}_*.tif')),'int16',R.nearest,-9999,-9999))
if __name__=='__main__':
    with P(4) as e:
        for r in e.map(job,J): print(r,flush=True)
