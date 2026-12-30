"""Group aspen by landform, so each named area holds every grove on one hill or in one creek basin.

Hills: ground that climbs to a GNIS summit or ridge (watershed of the inverted 50 m terrain model).
Basins: ground that drains to a named NHD stream, with ("basin") or without ("local") its named tributaries.
Greedy choice by aspen acres x aspen share of the landform; a landform is eligible while KEEP of its aspen is still
unclaimed. Small landforms go first, larger ones then take what is left, and unclaimed side streams join the creek
they feed. A stand crossing a landform edge stays whole, and a
solid stand of STAND acres or more is always named, however bare its landform. Neighbouring landforms can share ground, so a later area may hold less than its whole hill or basin."""
import sys,importlib;sys.path.insert(0,'scripts')
import numpy as np,pandas as pd,geopandas as gpd;from scipy import ndimage as nd;from grid import *
from skimage.segmentation import watershed;from skimage.morphology import h_maxima
from rasterio.features import rasterize,shapes;from shapely.geometry import box,shape;from names import region
g=importlib.import_module('03_groves');T5=Affine(50,0,g.FE0,0,-50,g.FN1)
z=np.asarray(np.load(PROC+'dem.npy',mmap_mode='r')[g.s]);h=(z.shape[0]//5,z.shape[1]//5);zs=nd.gaussian_filter(z.reshape(h[0],5,h[1],5).mean((1,3)),1)
bb=box(g.FE0,g.FN0,g.FE1,g.FN1);G=gpd.read_file(PROC+'gnis.gpkg');S=G[G.within(bb)&G.feature_class.isin(['Summit','Ridge'])].reset_index(drop=True);mk=np.zeros(h,'int32')
for i,p in enumerate(S.geometry):
    r,c=int((g.FN1-p.y)/50),int((p.x-g.FE0)/50);a=slice(max(0,r-6),r+7);b=slice(max(0,c-6),c+7);w=zs[a,b];j=np.unravel_index(w.argmax(),w.shape);mk[a.start+j[0],b.start+j[1]]=i+1
u,_=nd.label(h_maxima(zs,60));u[np.isin(u,np.unique(u[nd.distance_transform_edt(mk==0)<12]))]=0;mk=np.where((u>0)&(mk==0),u+len(S),mk)
hill=watershed(-zs,mk);hn=dict(enumerate(S.feature_name,1))
b=tuple(gpd.GeoSeries([bb],crs=CRS).to_crs(4269).total_bounds)
F=gpd.read_file(RAW+'x_nhd/NHD_H_Colorado_State_GPKG.gpkg',layer='NHDFlowline',columns=['gnis_name'],bbox=b,where="gnis_name IS NOT NULL").to_crs(CRS)
F=F[~F.gnis_name.str.contains('Ditch|Canal|Tunnel|Aqueduct|Conduit|Lateral')];R=[]
for n,q in F.groupby('gnis_name'):
    ln=rasterize([(x,1) for x in q.geometry],h,transform=T5,dtype='uint8',all_touched=True);r,c=np.nonzero(ln)
    if not len(r): continue
    a=(slice(r.min(),r.max()+1),slice(c.min(),c.max()+1));w=np.pad(ln[a],4);l,k=nd.label(nd.binary_dilation(w,np.ones((3,3)),3),np.ones((3,3)));l=np.where(w>0,l,0)[4:-4,4:-4]
    for i in range(1,k+1):
        y,x=np.nonzero(l==i);R.append((n,(y+a[0].start)*h[1]+x+a[1].start))
mk=np.zeros(h[0]*h[1],'int32');order=sorted(range(len(R)),key=lambda i:-len(R[i][1]))
for i in order: mk[R[i][1]]=i+1
zr=zs.ravel();drain=watershed(zs,mk.reshape(h));par={};low={i+1:zr[c].min() for i,(n,c) in enumerate(R)}
for i,(n,c) in enumerate(R,1):
    y,x=divmod(int(c[zr[c].argmin()]),h[1]);w=drain[max(0,y-4):y+5,max(0,x-4):x+5];k=[j for j in np.unique(w) if j!=i and low[j]<low[i]]
    if k: par[i]=max(k,key=lambda j:(w==j).sum())
H,W=h;west=np.load(PROC+'west.npy');m=np.load(PROC+'m_all.npy')&~west;f=m.reshape(H,5,W,5).sum((1,3))*g.AC;land=~west[2::5,2::5]
PASSES=((70,.6),(110,.6),(165,.6),(165,.4));SHARE=.04      # (largest landform km2, KEEP); least aspen share
kids={}
for k,p in par.items(): kids.setdefault(p,[]).append(k)
def below(d):
    s=[];q=[d]
    while q: a=q.pop();s.append(a);q+=kids.get(a,[])
    return s
n=len(R)+1;uk,inv=np.unique(hill.astype('int64')*n+drain,return_inverse=True);inv=inv.ravel();uh,ud=uk//n,uk%n
ac=np.bincount(inv,f.ravel());ar=np.bincount(inv,land.ravel())*.617763
C=[(hn[i],'hill',np.flatnonzero(uh==i)) for i in hn]
for d,(nm,_) in enumerate(R,1): C+=[(nm,'basin',np.flatnonzero(np.isin(ud,below(d)))),(nm,'local',np.flatnonzero(ud==d))]
C=[c for c in C if ac[c[2]].sum()>=g.AMIN and ac[c[2]].sum()/ar[c[2]].sum()>=SHARE]
free=np.ones(len(uk),bool);own=np.zeros(len(uk),int);out=[]
for cap,keep in PASSES:
    while 1:
        best=None
        for nm,kd,ix in C:
            t,r=ac[ix].sum(),ar[ix].sum();j=ix[free[ix]];a=ac[j].sum()
            if r>cap*247.105 or a<g.AMIN or a<keep*t: continue
            if best is None or a*a/r>best[0]: best=(a*a/r,nm,kd,j)
        if best is None: break
        out.append(best[1:3]);free[best[3]]=False;own[best[3]]=len(out)
    ch=1
    while ch:
        ch=0
        for i,(nm,kd) in enumerate(out,1):
            if kd=='hill': continue
            for d in np.unique(ud[own==i]):
                for c in kids.get(d,[]):
                    j=(ud==c)&free
                    if j.any(): own[j]=i;free[j]=False;ch=1
l0=own[inv].reshape(H,W);gl=np.where(m,l0.repeat(5,0).repeat(5,1),0).astype('int32')
grow=watershed(np.zeros(m.shape,'uint8'),gl,mask=m,connectivity=2)         # a stand crossing a landform edge stays whole, to 1.5 km out
gl=np.where(nd.distance_transform_edt(gl==0)<=150,grow,0).astype('int32')
up=lambda a:a.repeat(5,0).repeat(5,1)
q,_=nd.label(m&(gl==0),np.ones((3,3)));A=np.bincount(q.ravel())*g.AC;A[0]=0;hu,du=up(hill),up(drain)
for i in np.argsort(-A)[:(A>=g.STAND).sum()]:                             # solid stands in otherwise bare landforms
    k=(q==i)&(gl==0)
    if k.sum()*g.AC<g.STAND: continue
    a,b=np.bincount(hu[k]),np.bincount(du[k]);a[[j for j in np.flatnonzero(a) if j not in hn]]=0
    u,nm,kd=(hu==a.argmax(),hn[a.argmax()],'hill') if a.max()>=.25*k.sum() else (du==b.argmax(),R[b.argmax()-1][0],'local')
    y,x=np.nonzero(k);w=(slice(max(0,y.min()-200),y.max()+200),slice(max(0,x.min()-200),x.max()+200))    # within 2 km of the stand
    near=np.zeros(m.shape,bool);near[w]=nd.distance_transform_edt(~k[w])<=200;u&=near
    out.append((nm,kd));gl[k|(u&m&(gl==0))]=len(out);print('stand',int(A[i]),nm,kd,int((gl==len(out)).sum()*g.AC))
A=np.bincount(gl.ravel(),minlength=len(out)+1)[1:];o=np.argsort(-A);rk=np.zeros(len(out)+1,'int32');rk[o+1]=np.arange(1,len(out)+1);gl=rk[gl]
q,_=nd.label(m&(gl==0),np.ones((3,3)));A=np.sort(np.bincount(q.ravel())[1:]*g.AC)[::-1];print('largest stands left out, acres',A[:12].round())
np.save(PROC+'groves.npy',gl);Q=[]
rr,cc=np.nonzero(gl);v=gl[rr,cc];e=z[rr,cc]*3.28084
for i,k in enumerate(o,1):
    q=v==i;x,y=g.FE0+cc[q].mean()*10,g.FN1-rr[q].mean()*10
    Q.append(dict(id=i,name=out[k][0],kind=out[k][1],region=region(x,y),acres=q.sum()*g.AC,x=x,y=y,zmin=np.percentile(e[q],1),zmax=np.percentile(e[q],99)))
Q=pd.DataFrame(Q);Q.to_csv(PROC+'groves.csv',index=False);print(Q.round(0).to_string());print('share of aspen highlighted',Q.acres.sum()/(m.sum()*g.AC))
P=[(shape(a),int(b)) for a,b in shapes(gl,gl>0,8,g.FT)]
gpd.GeoDataFrame({'id':[b for _,b in P]},geometry=[a for a,_ in P],crs=CRS).dissolve('id').reset_index().to_file(PROC+'groves.gpkg')
