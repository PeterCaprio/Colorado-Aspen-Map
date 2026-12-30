"""Aspen mask inside the map frame, land west of the Continental Divide, and GNIS places."""
import sys;sys.path.insert(0,'scripts')
from grid import *;import numpy as np,geopandas as gpd,pandas as pd,json
from scipy import ndimage as nd
from rasterio.features import rasterize,shapes
from shapely.geometry import shape,Point
FE0,FE1,FN0,FN1=411000,508800,4276000,4429300     # map frame, 1:175,000 at 22 in wide
s=(slice((N1-FN1)//10,(N1-FN0)//10),slice((FE0-E0)//10,(FE1-E0)//10)); FT=Affine(10,0,FE0,0,-10,FN1)
AC=100*.000247105; AMIN,STAND=250,100     # least acres for a named landform; least acres for a solid stand on its own
if __name__=='__main__':
    p=np.asarray(np.load(PROC+'aspen_p.npy',mmap_mode='r')[s]);z=np.asarray(np.load(PROC+'dem.npy',mmap_mode='r')[s])
    h=gpd.read_file(RAW+'x_nhd/NHD_H_Colorado_State_GPKG.gpkg',layer='WBDHU2').to_crs(CRS);print(h[['huc2','name']])
    w=h[h.huc2=='14'];w.to_file(PROC+'west.gpkg')
    west=rasterize([(g,1) for g in w.geometry],p.shape,transform=FT,dtype='uint8').astype(bool)
    m=nd.uniform_filter((p>125).astype('float32'),3)>.5
    l,n=nd.label(m,np.ones((3,3)));A=np.bincount(l.ravel());A[0]=0;m=A[l]>=10       # drop specks < 1/4 acre
    np.save(PROC+'m_all.npy',m);np.save(PROC+'west.npy',west)
    G=pd.read_csv(RAW+'x_gnis/Text/DomesticNames_CO.txt',sep='|',encoding='utf-8-sig')
    G=G[(G.prim_lat_dec>38)&(G.prim_long_dec<-104)];G=gpd.GeoDataFrame(G,geometry=gpd.points_from_xy(G.prim_long_dec,G.prim_lat_dec),crs=4326).to_crs(CRS)
    G.to_file(PROC+'gnis.gpkg')
    e=~west;print('land east km2',e.sum()*1e-4,'aspen ac east',(m&e).sum()*AC,'west ac',(m&west).sum()*AC)
    print('N->S 10km bands ac:',[(int((FN1-i*10)/1000),int((m&e)[i:i+1000].sum()*AC)) for i in range(0,m.shape[0],1000)])
    print('elev bands',[(int(a),int((m&e&(z*3.28084>=a)&(z*3.28084<a+500)).sum()*AC)) for a in range(5500,12500,500)])
