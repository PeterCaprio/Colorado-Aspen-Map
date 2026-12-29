"""Habitat classes, vector context and aspen share by watershed, clipped to the frame."""
import sys;sys.path.insert(0,'scripts')
from grid import *;import numpy as np,geopandas as gpd,pandas as pd,importlib
from scipy import ndimage as nd
from shapely.geometry import box
from rasterio.features import rasterize,shapes
from shapely.geometry import shape
g3=importlib.import_module('03_groves');s,FT=g3.s,g3.FT;FE0,FE1,FN0,FN1=g3.FE0,g3.FE1,g3.FN0,g3.FN1
bb=gpd.GeoSeries([box(FE0,FN0,FE1,FN1)],crs=CRS);b4=tuple(bb.buffer(3000).to_crs(4269).total_bounds)
GR={1:[7054,7117],2:[7051,7052],3:[7050],4:[7055,7056,7057],5:[7059,7049],6:[7107,7086,9328],7:[7126,7127,7080,7081,9316,7153],
 8:[7146,7147,7149,9816,9828,9309,7135,9009],9:[9017,7145,9022,9021,9019,9028,9529,9519,9528],10:[7144,7070,7143],11:[9016,9018,7735,7295],12:[7296,7297,7298,7900,7901,7902,7903,7904,7920,7921,7922,7923,7924],13:[7963,7964,7965,7966,7967,7968],14:[7292]}
if __name__=='__main__':
    e=np.asarray(np.load(PROC+'EVT.npy',mmap_mode='r')[s]);lut=np.zeros(12000,'uint8')
    for k,v in GR.items(): lut[v]=k
    h=lut[np.clip(e,0,11999)];un=(h==0)&~np.isin(e,[7011,7299,7061]);v,c=np.unique(e[un],return_counts=True);print('ungrouped (nearest-filled) %',{int(a):round(100*b/e.size,3) for a,b in sorted(zip(v,c),key=lambda t:-t[1])[:8]})
    i=nd.distance_transform_edt(h==0,return_distances=False,return_indices=True);h=h[tuple(i)]
    best=np.zeros(h.shape,'float32');o=h.copy()
    for k in GR:
        f=nd.uniform_filter((h==k).astype('float32'),7);u=f>best;best[u]=f[u];o[u]=k
    np.save(PROC+'hab.npy',o);west=np.load(PROC+'west.npy');m=np.load(PROC+'m_all.npy')
    q=gpd.read_file
    N=RAW+'x_nhd/NHD_H_Colorado_State_GPKG.gpkg'
    fl=q(N,layer='NHDFlowline',bbox=b4,columns=['gnis_name','ftype','fcode','visibilityfilter','lengthkm']).to_crs(CRS)
    fl=fl[fl.gnis_name.notna()&fl.ftype.isin([460,558])];fl=gpd.clip(fl,bb.iloc[0]);L=fl.dissolve('gnis_name').reset_index();L['km']=L.length/1000
    L[['gnis_name','km','geometry']].to_file(PROC+'streams.gpkg');print(L.sort_values('km')[::-1][['gnis_name','km']].head(40).to_string(header=False,index=False))
    wb=q(N,layer='NHDWaterbody',bbox=b4,columns=['gnis_name','ftype','areasqkm']).to_crs(CRS);wb=wb[wb.ftype.isin([390,436])&(wb.areasqkm>.03)];wb.to_file(PROC+'lakes.gpkg');print(wb[wb.gnis_name.notna()].nlargest(16,'areasqkm')[['gnis_name','areasqkm']].to_string(index=False,header=False))
    r=q(RAW+'x_tran/TRAN_Colorado_State_GPKG.gpkg',layer='Trans_RoadSegment',bbox=b4,columns=['name','interstate','us_route','state_route','tnmfrc','mtfcc_code']).to_crs(CRS);print(r.groupby('tnmfrc').size(),r[r.state_route.notna()].state_route.value_counts().head(20).to_dict(),r.us_route.value_counts().head(8).to_dict())
    print(r[r.name.fillna('').str.contains('Guanella|Boreas|Gold Camp|Peak.to.Peak|Tarryall|Rampart Range|Lost Park|Phantom',case=False)].name.value_counts().head(20).to_dict())
    r[r.tnmfrc.isin([1,2,3])|r.interstate.notna()|r.us_route.notna()|r.state_route.notna()|r.name.fillna('').str.contains('Guanella|Boreas|Gold Camp|Tarryall R|Rampart Range|Phantom C|County Road 62|Oh My God',case=False)].to_file(PROC+'roads.gpkg')
    w=gpd.read_file(RAW+'wild.json').to_crs(CRS);gpd.clip(w,bb.iloc[0]).to_file(PROC+'wild.gpkg');print([list(w[c].unique())[:20] for c in w.columns if 'name' in c.lower()])
    gp=q(RAW+'x_govt/GOVTUNIT_Colorado_State_GPKG.gpkg',layer='GU_Reserve',bbox=b4);print(gp.NAME.dropna().unique()[:60])
    gl=np.load(PROC+'groves.npy');P=[(shape(a),int(v)) for a,v in shapes(gl,gl>0,8,FT)]
    G=gpd.GeoDataFrame({'id':[v for _,v in P]},geometry=[a for a,_ in P],crs=CRS).dissolve('id').reset_index();G.to_file(PROC+'groves.gpkg')
    H=q(N,layer='WBDHU10',bbox=b4).to_crs(CRS);H=gpd.clip(H,bb.iloc[0]).reset_index(drop=True);H=H[H.area>4e6].reset_index(drop=True);R=rasterize([(a,i+1) for i,a in enumerate(H.geometry)],m.shape,transform=FT,dtype='int16')
    n=np.bincount(R.ravel(),minlength=len(H)+1)[1:];a=np.bincount(R.ravel(),m.ravel(),minlength=len(H)+1)[1:];H['land']=n*g3.AC;H['aspen']=a*g3.AC;H['pct']=100*a/n;H=H[~H.huc10.str.startswith('14')]
    H[['huc10','name','land','aspen','pct','geometry']].to_file(PROC+'huc10.gpkg');print(H.sort_values('pct')[['name','land','aspen','pct']].round(1).to_string(index=False))
