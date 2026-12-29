"""Continuous groves inside the map frame, east of the Continental Divide."""
import sys;sys.path.insert(0,'scripts')
from grid import *;import numpy as np,geopandas as gpd,pandas as pd,json
from scipy import ndimage as nd
from rasterio.features import rasterize,shapes
from shapely.geometry import shape,Point
FE0,FE1,FN0,FN1=411000,508800,4276000,4429300     # map frame, 1:175,000 at 22 in wide
s=(slice((N1-FN1)//10,(N1-FN0)//10),slice((FE0-E0)//10,(FE1-E0)//10)); FT=Affine(10,0,FE0,0,-10,FN1)
AC=100*.000247105
if __name__=='__main__':
    p=np.asarray(np.load(PROC+'aspen_p.npy',mmap_mode='r')[s]);z=np.asarray(np.load(PROC+'dem.npy',mmap_mode='r')[s])
    h=gpd.read_file(RAW+'x_nhd/NHD_H_Colorado_State_GPKG.gpkg',layer='WBDHU2').to_crs(CRS);print(h[['huc2','name']])
    w=h[h.huc2=='14'];w.to_file(PROC+'west.gpkg')
    west=rasterize([(g,1) for g in w.geometry],p.shape,transform=FT,dtype='uint8').astype(bool)
    m=nd.uniform_filter((p>125).astype('float32'),3)>.5
    g=nd.binary_opening(m,np.ones((3,3)))
    l,n=nd.label(m,np.ones((3,3)));A=np.bincount(l.ravel());A[0]=0;m=A[l]>=10       # drop specks < 1/4 acre
    lab,n=nd.label(g&~west,np.ones((3,3)));A=np.bincount(lab.ravel())*AC;A[0]=0
    np.save(PROC+'m_all.npy',m);np.save(PROC+'west.npy',west)
    order=np.argsort(-A);keep=[i for i in order if A[i]>=40]
    rank=np.zeros(n+1,'int32');rank[keep]=np.arange(1,len(keep)+1);gl=rank[lab];np.save(PROC+'groves.npy',gl)
    G=pd.read_csv(RAW+'x_gnis/Text/DomesticNames_CO.txt',sep='|',encoding='utf-8-sig')
    G=G[(G.prim_lat_dec>38)&(G.prim_long_dec<-104)];G=gpd.GeoDataFrame(G,geometry=gpd.points_from_xy(G.prim_long_dec,G.prim_lat_dec),crs=4326).to_crs(CRS)
    G.to_file(PROC+'gnis.gpkg')
    G=G[G.feature_class.isin(['Summit','Gap','Populated Place','Lake','Reservoir','Valley','Stream','Flat','Ridge','Basin','Park','Cliff'])]
    R=[];ob=nd.find_objects(gl)
    for k in range(1,len(keep)+1):
        o=ob[k-1];q=gl[o]==k;e=z[o][q];d=nd.distance_transform_edt(np.pad(q,1));r,c=np.unravel_index(d.argmax(),d.shape)
        x=FE0+(o[1].start+c-1)*10+5;y=FN1-(o[0].start+r-1)*10-5;rr,cc=np.nonzero(q)
        cx=FE0+(o[1].start+cc.mean())*10;cy=FN1-(o[0].start+rr.mean())*10
        R.append(dict(id=k,acres=A[keep[k-1]],x=x,y=y,cx=cx,cy=cy,x0=FE0+o[1].start*10,x1=FE0+o[1].stop*10,y0=FN1-o[0].stop*10,y1=FN1-o[0].start*10,zmin=np.percentile(e,1)*3.28084,zmax=np.percentile(e,99)*3.28084,solid=q.mean()))
        if k<=34:
            G['d']=G.distance(Point(cx,cy));t=G.nsmallest(9,'d')
            print(k,int(A[keep[k-1]]),f'({cx:.0f},{cy:.0f}) {R[-1]["zmin"]:.0f}-{R[-1]["zmax"]:.0f}ft ext{(o[1].stop-o[1].start)/100:.1f}x{(o[0].stop-o[0].start)/100:.1f}km',', '.join(f'{a}[{b[:3]}{c/1000:.1f}]' for a,b,c in zip(t.feature_name,t.feature_class,t.d)))
    pd.DataFrame(R).to_csv(PROC+'groves.csv',index=False)
    e=~west;print('land east km2',e.sum()*1e-4,'aspen ac east',(m&e).sum()*AC,'west ac',(m&west).sum()*AC,'groves>=100:',(A>=100).sum(),A[A>=100].sum())
    print('N->S 10km bands ac:',[(int((FN1-i*10)/1000),int((m&e)[i:i+1000].sum()*AC)) for i in range(0,m.shape[0],1000)])
    print('elev bands',[(int(a),int((m&e&(z*3.28084>=a)&(z*3.28084<a+500)).sum()*AC)) for a in range(5500,12500,500)])
