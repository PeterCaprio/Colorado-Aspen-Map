"""Aspens of the Front Range: 24x48 in poster, 1:175,000.  usage: 05_map.py [dpi]"""
import sys,os,importlib;sys.path.insert(0,'scripts')
import numpy as np,geopandas as gpd,pandas as pd,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties as FP
from matplotlib.patches import Rectangle,PathPatch,Polygon as MP
from matplotlib.textpath import TextPath;from matplotlib.transforms import Affine2D
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.path import Path
from scipy import ndimage as nd;from scipy.spatial import cKDTree
from shapely.ops import linemerge;from shapely.geometry import box as sbox,LineString
from pyproj import Transformer
import map_qa;from grid import *;from names import NAMES
g3=importlib.import_module('03_groves');S,FE0,FE1,FN0,FN1=g3.s,g3.FE0,g3.FE1,g3.FN0,g3.FN1
DPI=int(sys.argv[1]) if len(sys.argv)>1 else 75
SW,SH=24,48;SC=175000*.0254                      # metres per inch on the sheet
MX,MY,MW,MH=1.0,8.95,(FE1-FE0)/SC,(FN1-FN0)/SC
PAPER,HALO,INK,INK2,RUST,RUSTD='#F3ECD9','#F7F2E4','#2E2A22','#5A5242','#8E3B1E','#5E2410'
WATER,WTXT,RES_='#4F7C8F','#3F6E82','#8FB4C1'
hx=lambda h:np.array([int(h[i:i+2],16) for i in(1,3,5)])/255
F=lambda n:FP(fname=f'fonts/static/{n}.ttf')
CZ5,CZ6,CZ7=(F(f'Cinzel-{w}') for w in(500,600,700));CG5,CG6,CG7=(F(f'CormorantGaramond-{w}') for w in(500,600,700))
CI5,CI6=(F(f'CormorantGaramond-Italic-{w}') for w in(500,600));PF=F('PlayfairDisplay-700')
from palette import HAB,GOLD,PALE

def base(): return np.load(PROC+'base.npy',mmap_mode='r')

fig=plt.figure(figsize=(SW,SH),dpi=DPI,facecolor=PAPER)
sheet=fig.add_axes([0,0,1,1]);sheet.set(xlim=(0,SW),ylim=(0,SH));sheet.axis('off')
rng=np.random.default_rng(4);sheet.imshow(nd.gaussian_filter(rng.normal(size=(1200,600)),.8),extent=(0,SW,0,SH),cmap='gray',alpha=.045,aspect='auto',zorder=0)
ax=fig.add_axes([MX/SW,MY/SH,MW/SW,MH/SH],zorder=2);ax.set(xlim=(FE0,FE1),ylim=(FN0,FN1),xticks=[],yticks=[])
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_autoscale_on(False)
ax.imshow(base(),extent=(FE0,FE1,FN0,FN1),interpolation='antialiased',zorder=1,aspect='auto')
q=lambda n:gpd.read_file(PROC+n+'.gpkg')
Z=np.asarray(np.load(PROC+'dem.npy',mmap_mode='r')[S],'float32')
k=5;zc=nd.gaussian_filter(Z,3)[::k,::k];cx=FE0+5+10*k*np.arange(zc.shape[1]);cy=FN1-5-10*k*np.arange(zc.shape[0])
ax.contour(cx,cy,zc,np.arange(1500,4500,250),colors='#3E3020',linewidths=.2,alpha=.13,zorder=2);ax.contour(cx,cy,zc,np.arange(2000,4500,1000),colors='#3E3020',linewidths=.42,alpha=.24,zorder=2)
def polys(gs,**kw):
    P=[]
    for g in gs:
        for p in getattr(g,'geoms',[g]):
            if p.geom_type!='Polygon':continue
            r=[p.exterior,*p.interiors];P.append(PathPatch(Path(np.concatenate([np.asarray(a.coords)[:,:2] for a in r]),np.concatenate([[1]+[2]*(len(a.coords)-2)+[79] for a in r]))))
    ax.add_collection(PatchCollection(P,**kw))
def lines(gs,**kw):
    ax.add_collection(LineCollection([np.asarray(p.coords)[:,:2] for g in gs for p in getattr(g,'geoms',[g]) if p.geom_type=='LineString'],capstyle='round',**kw))
west=q('west').geometry.union_all()
st=q('streams');st['g']=st.geometry.difference(west)
MAJ=['South Platte River','North Fork South Platte River','Middle Fork South Platte River','South Fork South Platte River','Tarryall Creek','Clear Creek','Bear Creek','South Boulder Creek','Fourmile Creek','Boulder Creek','Middle Boulder Creek','Beaver Creek','Fountain Creek']
lines(st[(st.km>7)&~st.gnis_name.isin(MAJ)].g,colors=WATER,linewidths=.38,alpha=.6,zorder=3);lines(st[st.gnis_name.isin(MAJ)].g,colors=WATER,linewidths=.95,alpha=.95,zorder=3)
polys(q('lakes').geometry,facecolor=RES_,edgecolor=WATER,linewidth=.35,zorder=3.2)
polys(gpd.GeoSeries(q('wild').geometry),facecolor='none',edgecolor=HALO,linewidth=1.5,linestyle=(0,(.6,1.32)),alpha=.45,zorder=3.39)
polys(gpd.GeoSeries(q('wild').geometry),facecolor='none',edgecolor='#38482F',linewidth=.9,linestyle=(0,(1,2.2)),alpha=.75,zorder=3.4)
rd=q('roads');hw=rd[rd.tnmfrc.isin([1,2])|rd.interstate.notna()|rd.us_route.notna()];mi=rd[~rd.index.isin(hw.index)&(rd.state_route.notna()|(rd.tnmfrc==3)&(rd.geometry.centroid.x<480000)|rd.tnmfrc.isin([4]))]
lines(mi.geometry,colors='#6A5640',linewidths=.55,alpha=.75,zorder=4)
lines(hw.geometry,colors=HALO,linewidths=2.1,alpha=.8,zorder=4.1);lines(hw.geometry,colors='#6A5640',linewidths=1.05,zorder=4.2)
T0=pd.read_csv(PROC+'groves.csv').set_index('id');GG=q('groves').set_index('id').geometry
polys(GG[T0.index[T0.acres>=100]].simplify(6),facecolor='none',edgecolor=RUSTD,linewidth=.32,zorder=5)
dv=west.boundary.intersection(sbox(FE0+60,FN0+60,FE1-60,FN1-60));dv=linemerge(dv) if dv.geom_type!='LineString' else dv
lines([dv],colors=HALO,linewidths=4.2,alpha=.55,zorder=5.1);ax.add_collection(LineCollection([np.asarray(p.coords)[:,:2] for p in getattr(dv,'geoms',[dv])],colors=RUSTD,linewidths=1.5,linestyles=[(0,(7,2.4,1.4,2.4))],zorder=5.2))

# ---------- label engine (inches on the map face, origin lower left) ----------
ren=fig.canvas.get_renderer();X=lambda x:(x-FE0)/SC;Y=lambda y:(y-FN0)/SC;UX=lambda x:FE0+x*SC;UY=lambda y:FN0+y*SC
gl=np.load(PROC+'groves.npy');bigm=np.r_[False,T0.acres.values>=100][gl]
def integ(a): return np.pad(a[::4,::4].astype('float64').cumsum(0).cumsum(1),((1,0),(1,0)))
IB,IA=integ(bigm),integ(np.load(PROC+'m_all.npy'));px=SC/40
def frac(I,b):
    H0,W0=I.shape[0]-1,I.shape[1]-1;x0,x1=[int(np.clip(v*px,0,W0)) for v in(b[0],b[2])];y0,y1=[int(np.clip(H0-v*px,0,H0)) for v in(b[3],b[1])]
    n=max(1,(x1-x0)*(y1-y0));return (I[y1,x1]-I[y0,x1]-I[y1,x0]+I[y0,x0])/n
placed=[];leaders=[];dropped=[]
def hit(b,p=.03): return any(b[0]-p<c[2] and b[2]+p>c[0] and b[1]-p<c[3] and b[3]+p>c[1] for c in placed)
def inside(b,p=.08): return b[0]>p and b[1]>p and b[2]<MW-p and b[3]<MH-p
_m={}
def size(t,f,s):
    if (t,id(f),s) not in _m:
        a=sheet.text(0,0,t,fontproperties=f,fontsize=s);b=a.get_window_extent(ren);a.remove();_m[t,id(f),s]=(b.width/DPI,b.height/DPI)
    return _m[t,id(f),s]
def block(L,gap=.0):
    ws=[size(t,f,s) for t,f,s,_ in L];return max(w for w,_ in ws),sum(h for _,h in ws)+gap*(len(L)-1),ws
def halo(w=1.9,a=.8,c=HALO): return [pe.withStroke(linewidth=w,foreground=c,alpha=a)]
def put(L,b,ws,al='center',z=12,gid=None,alpha=1,hw=1.9,ha_=.8,gap=.0,hc=HALO):
    y=b[3]
    for (t,f,s,c),(w,h) in zip(L,ws):
        x={'center':(b[0]+b[2])/2,'left':b[0]+w/2,'right':b[2]-w/2}[al]
        ax.text(UX(x),UY(y-h/2),t,fontproperties=f,fontsize=s,color=c,ha='center',va='center',zorder=z,gid=gid,alpha=alpha,path_effects=halo(hw,ha_,hc));y-=h+gap
def seg_hit(p,r,own=None):
    for c in placed:
        if c is own:continue
        if map_qa._seg_box(p,r,(c[0]-.04,c[1]-.04,c[2]+.04,c[3]+.04)):return True
    return any(map_qa._seg_cross(p,r,a,b) for a,b in leaders)
def point_label(x,y,L,r=.07,maxd=.4,big=.15,name=None,own_first=()):
    w,h,ws=block(L);best=None
    for d in np.arange(r,maxd+.001,.07):
        for i,a in enumerate(np.radians([0,180,90,270,35,145,325,215,60,120,300,240])):
            cx_=x+np.cos(a)*(d+w/2);cy_=y+np.sin(a)*(d+h/2);b=(cx_-w/2,cy_-h/2,cx_+w/2,cy_+h/2)
            if not inside(b) or hit(b):continue
            fb=frac(IB,b)
            if fb>big:continue
            c=d*2+i*.02+3*fb+.4*frac(IA,b)
            if best is None or c<best[0]:best=(c,b,a)
    if best is None:dropped.append(name or L[0][0]);return False
    _,b,a=best;put(L,b,ws,'left' if np.cos(a)>.5 else 'right' if np.cos(a)<-.5 else 'center');placed.append(b);return True
def grove_label(gid):
    nm=NAMES[gid][0];r=T0.loc[gid];A=r.acres;s=12.5 if A>=1500 else 11.4 if A>=900 else 10.2 if A>=500 else 9.2 if A>=250 else 8.4
    L=[(nm,CI6,s,RUSTD),(f'{A:,.0f} acres',CG6,max(s*.76,7.2),RUST)];w,h,ws=block(L)
    yy,xx=np.nonzero(gl==gid);j=slice(None,None,max(1,len(yy)//1500));P=np.c_[X(FE0+xx[j]*10+5),Y(FN1-yy[j]*10-5)];kd=cKDTree(P);c0=P.mean(0);best=None
    ex=max(np.ptp(P[:,0]),np.ptp(P[:,1]))/2
    for d in np.arange(0,ex+2.3,.09):
        for a in np.radians(np.arange(0,360,15)):
            cx_=c0[0]+np.cos(a)*(d+w/2);cy_=c0[1]+np.sin(a)*(d+h/2);b=(cx_-w/2,cy_-h/2,cx_+w/2,cy_+h/2)
            if not inside(b) or hit(b,.04):continue
            fb=frac(IB,b)
            if fb>.10:continue
            e=np.c_[np.clip(P[:,0],b[0],b[2]),np.clip(P[:,1],b[1],b[3])];dd=np.hypot(*(P-e).T);i=dd.argmin();gap=dd[i]
            c=gap*1.3+3.5*fb+.5*frac(IA,b)+(.25 if gap>.14 else 0)
            if best is not None and c>=best[0]:continue
            ld=None
            if gap>.14:
                ld=(tuple(e[i]),tuple(P[i]))
                if seg_hit(*ld):continue
            elif any(map_qa._seg_box(p,q_,b) for p,q_ in leaders):continue
            if any(map_qa._seg_box(p,q_,b) for p,q_ in leaders):continue
            best=(c,b,ld)
    if best is None:dropped.append(nm);return
    _,b,ld=best;put(L,b,ws,z=14);placed.append(b)
    if ld:
        p,r_=ld;leaders.append(ld);ax.plot([UX(p[0]),UX(r_[0])],[UY(p[1]),UY(r_[1])],color=RUSTD,lw=.55,zorder=13,gid='leader',solid_capstyle='round')
def path_label(geom,t,f,s,col,off=.05,near=None,track=.02,maxturn=60,bg=.2,z=11,sm=7):
    """Glyph-by-glyph text along the smoothest free stretch of a line; near=(E,N) anchors it."""
    G=linemerge(geom) if geom.geom_type!='LineString' else geom;best=None
    adv=[]
    for ch in t:
        adv.append((TextPath((0,0),ch+'|',size=s,prop=f).get_extents().x1-TextPath((0,0),'|',size=s,prop=f).get_extents().x1)/72+track)
    W0=sum(adv);hgt=s/72*.62
    for g in getattr(G,'geoms',[G]):
        C=np.c_[X(np.asarray(g.coords)[:,0]),Y(np.asarray(g.coords)[:,1])];l=LineString(C)
        if l.length<W0*1.1:continue
        u=np.arange(0,l.length,.03);C=np.array([l.interpolate(v).coords[0] for v in u]);C=np.c_[nd.gaussian_filter1d(C[:,0],sm),nd.gaussian_filter1d(C[:,1],sm)]
        d=np.r_[0,np.hypot(*np.diff(C,axis=0).T).cumsum()]
        for st_ in np.arange(0,d[-1]-W0,.12):
            for fl_ in(0,1):
                sgn=1;p0,p1=[np.array([np.interp(v,d,C[:,k]) for k in(0,1)]) for v in(st_,st_+W0)]
                rev=p1[0]<p0[0];pos=st_+np.cumsum([0]+adv[:-1])+np.array(adv)/2 if not rev else st_+W0-(np.cumsum([0]+adv[:-1])+np.array(adv)/2)
                pt=np.c_[np.interp(pos,d,C[:,0]),np.interp(pos,d,C[:,1])];q1=np.c_[np.interp(pos+.06,d,C[:,0]),np.interp(pos+.06,d,C[:,1])]-np.c_[np.interp(pos-.06,d,C[:,0]),np.interp(pos-.06,d,C[:,1])]
                an=np.unwrap(np.arctan2(*(q1[:,::-1].T*(-1 if rev else 1))));turn=np.degrees(np.ptp(an))
                if turn>maxturn or np.abs(np.degrees(an)).max()>88:continue
                o=(off if fl_==0 else -off-hgt);B=pt+np.c_[-np.sin(an),np.cos(an)]*o;M=pt+np.c_[-np.sin(an),np.cos(an)]*(o+hgt/2);r=.55*s/72
                bs=[(x-r,y-r,x+r,y+r) for x,y in M]
                if any(not inside(b,.12) or hit(b,.0) for b in bs):continue
                if any(map_qa._seg_box(p,q_,b) for p,q_ in leaders for b in bs):continue
                fb=np.mean([frac(IB,b) for b in bs])
                if fb>bg:continue
                c=turn/60+3*fb+(np.hypot(*(M.mean(0)-[X(near[0]),Y(near[1])]))*.6 if near else 0)
                if best is None or c<best[0]:best=(c,B,an,bs)
    if best is None:dropped.append(t);return
    _,B,an,bs=best
    for ch,b,a,w,bb_ in zip(t,B,an,adv,bs):
        if ch==' ':continue
        tp=TextPath((0,0),ch,size=s/72*SC,prop=f);e=tp.get_extents();tp=Affine2D().translate(-(w-track)/2*SC,0).rotate(a).translate(UX(b[0]),UY(b[1])).transform_path(tp)
        pp=ax.add_patch(PathPatch(tp,facecolor=col,edgecolor='none',zorder=z,path_effects=[pe.withStroke(linewidth=1.7,foreground=HALO,alpha=.75),pe.Normal()]));map_qa.add_path_label(pp,t,s)
    placed.extend(bs)
def area(t,E,N,s,col,f=CZ5,alpha=.8,rad=1.0,sp=True,lead=1.0):
    L=[(' '.join(a).replace('   ','   ') if sp else a,f,s,col) for a in t.split('\n')];w,h,ws=block(L,gap=0);best=None
    for dx in np.arange(-rad,rad+.01,.1):
        for dy in np.arange(-rad,rad+.01,.1):
            b=(X(E)+dx-w/2,Y(N)+dy-h/2,X(E)+dx+w/2,Y(N)+dy+h/2)
            if not inside(b) or hit(b,.05) or any(map_qa._seg_box(p,q_,b) for p,q_ in leaders):continue
            fb=frac(IB,b)
            if fb>.12:continue
            c=np.hypot(dx,dy)+3*fb+.6*frac(IA,b)
            if best is None or c<best[0]:best=(c,b)
    if best is None:dropped.append(t.replace('\n',' '));return
    b=best[1];I_=base();r0,r1=int((MH-b[3])*SC/10),int((MH-b[1])*SC/10);c0,c1=int(b[0]*SC/10),int(b[2]*SC/10);dark=np.median(I_[r0:r1:4,c0:c1:4])<112
    if dark: L=[(a,f_,s_,'#F4EDD8') for a,f_,s_,_ in L]            # cream lettering on dark forest
    put(L,b,ws,gid='area',alpha=1 if dark else max(alpha,.88),hw=1.6,ha_=.5,z=9,gap=0,hc='#22331F' if dark else HALO);placed.append(best[1])

# ---------- reserve: scale box and every point symbol ----------
BW,BH=4.75,1.42;bx,by=.16,MH-.16-BH;placed.append((bx-.05,by-.05,bx+BW+.05,by+BH+.05))
gn=q('gnis').cx[FE0:FE1,FN0:FN1]
def loc(n,c,near=None):
    r=gn[(gn.feature_name==n)&(gn.feature_class==c)]
    if not len(r):print('NOT IN GNIS:',n);return None
    g=r.geometry.iloc[0] if near is None else min(r.geometry,key=lambda g:np.hypot(g.x-near[0],g.y-near[1]));return g.x,g.y
def summit(x,y,r=25):
    i,j=int((FN1-y)/10),int((x-FE0)/10);i0,j0=max(0,i-r),max(0,j-r);w=Z[i0:i+r,j0:j+r];a,b=np.unravel_index(w.argmax(),w.shape);return FE0+(j0+b)*10+5,FN1-(i0+a)*10-5,w.max()*3.28084
PK=[('Pikes Peak',1),('Grays Peak',1),('Mount Blue Sky',1),('Mount Silverheels',1),('Torreys Peak',1),('Mount Bierstadt',1),('James Peak',1),('Square Top Mountain',0),('Rosalie Peak',0),('Mount Guyot',0),('Almagre Mountain',0),('North Twin Cone Peak',0),('Windy Peak',0),('Chief Mountain',0),('Devils Head',1),('Thirtynine Mile Mountain',0),('Evergreen Mountain',0),('Parry Peak',0),('Tremont Mountain',0),('Mount Sniktau',0),('Ormes Peak',0),('Green Mountain',0)]
peaks=[]
for n,m_ in PK[:-1]:
    p=loc(n,'Summit')
    if p:peaks.append((n,m_,*summit(*p)))
PS=['Kenosha Pass','Guanella Pass','Boreas Pass','Georgia Pass','Berthoud Pass','Loveland Pass','Rollins Pass','Wilkerson Pass','Ute Pass','Juniper Pass','Currant Creek Pass','Red Hill Pass','Webster Pass']
passes=[(n,*p) for n in PS if (p:=loc(n,'Gap'))]
TW=[('Denver',3),('Golden',2),('Littleton',1),('Woodland Park',2),('Cripple Creek',2),('Victor',1),('Fairplay',2),('Como',1),('Jefferson',1),('Bailey',2),('Grant',1),('Conifer',1),('Evergreen',2),('Idaho Springs',2),('Georgetown',2),('Empire',1),('Central City',2),('Nederland',2),('Rollinsville',1),('Morrison',1),('Deckers',1),('Lake George',1),('Hartsel',1),('Florissant',1),('Divide',1),('Guffey',1),('Palmer Lake',1),('Manitou Springs',1),('Sedalia',1),('Buffalo Creek',1),('Shawnee',1),('Silver Plume',1),('Tarryall',1)]
SEAT={'Divide':(485000,4310000),'Empire':(442500,4401000),'Grant':(440000,4368000),'Shawnee':(452000,4363500),'Jefferson':(431000,4359000)}
towns=[(n,t,*p) for n,t in TW if (p:=loc(n,'Populated Place',SEAT.get(n)))]
for _,_,x,y,_ in peaks: placed.append((X(x)-.055,Y(y)-.05,X(x)+.055,Y(y)+.05))
for _,x,y in passes: placed.append((X(x)-.05,Y(y)-.05,X(x)+.05,Y(y)+.05))
for _,_,x,y in towns: placed.append((X(x)-.04,Y(y)-.04,X(x)+.04,Y(y)+.04))
ax.plot([p[2] for p in peaks],[p[3] for p in peaks],marker='^',ls='None',ms=5.6,mfc='#4A3A26',mec=HALO,mew=.6,zorder=8)
ax.plot([p[1] for p in passes],[p[2] for p in passes],marker='D',ls='None',ms=3.6,mfc=HALO,mec='#4A3A26',mew=.9,zorder=8)
ax.plot([p[2] for p in towns],[p[3] for p in towns],marker='o',ls='None',ms=4.1,mfc='#2C2418',mec=HALO,mew=.7,zorder=8)
# highway shields
SH_=[('70',455500,4397500),('70',478500,4395500),('285',444500,4367500),('285',463500,4366000),('285',425500,4349500),('24',459500,4319500),('24',433000,4319500),('24',480000,4311500),('9',431500,4313500),('67',488500,4303500),('67',489500,4331500),('103',453000,4394500),('119',459500,4414000),('40',436000,4403500),('74',470500,4390000),('25',508000,4340000),('72',459000,4420500),('126',476500,4351500),('93',480500,4414000)]
def near_road(n,E,N):
    r=rd[(rd.us_route.fillna('').str.split(',').apply(lambda v:n in v))|(rd.state_route==n)|(rd.interstate.fillna('').str.contains(n))|(rd.name.fillna('').str.contains(rf'\b{n}\b'))]
    if not len(r):return None
    from shapely.geometry import Point
    P=Point(E,N);d=r.distance(P);g=r.geometry[d.idxmin()];p=g.interpolate(g.project(P));return p.x,p.y
for n,E,N in SH_:
    p=near_road(n,E,N)
    if p is None or np.hypot(p[0]-E,p[1]-N)>9000:print('no shield',n);continue
    w,h=size(n,CG7,7.6);w+=.07;h=.135;b=(X(p[0])-w/2,Y(p[1])-h/2,X(p[0])+w/2,Y(p[1])+h/2)
    if hit(b) or not inside(b):print('shield blocked',n,E);continue
    ax.add_patch(Rectangle((UX(b[0]),UY(b[1])),w*SC,h*SC,fc=HALO,ec='#6A5640',lw=.6,zorder=7));ax.text(p[0],p[1],n,fontproperties=CG7,fontsize=7.6,color='#4A3B2A',ha='center',va='center_baseline',zorder=7.1);placed.append(b)

# ---------- labels in priority order ----------
path_label(dv,'CONTINENTAL DIVIDE',CZ6,9.6,RUSTD,off=.16,track=.05,near=(430000,4392000),maxturn=95,bg=.4,sm=34);path_label(dv,'CONTINENTAL DIVIDE',CZ6,9.6,RUSTD,off=.16,track=.05,near=(441000,4420000),maxturn=95,bg=.4,sm=34)
for i in sorted(NAMES,key=lambda i:-T0.acres[i]): grove_label(i)
for n,x,y in passes:
  if n!='Kenosha Pass': point_label(X(x),Y(y),[(n,CG6,9.4,'#3A2D1B')],big=.25,maxd=.6)
for n,m_,x,y,e in sorted(peaks,key=lambda p:-p[1]):
    # name and elevation read as one unit beside the triangle
    point_label(X(x),Y(y),[(n,CG6,11 if m_ else 9.5,'#3A2D1B'),(f'{e:,.0f} ft',CI5,8.8 if m_ else 8.2,'#5A4A33')],big=.25,maxd=.6)
for n,t,x,y in sorted(towns,key=lambda p:-p[1]):
    point_label(X(x),Y(y),[(n.upper() if t==3 else n,CZ6 if t==3 else CG6,{3:9.5,2:10.4,1:9}[t],'#2C2418')],r=.055,big=.3,maxd=.5)
for t,s,near in(('South Platte River',11,(482000,4350000)),('North Fork South Platte River',10.4,(466000,4364000)),('Tarryall Creek',10.4,(452000,4330000)),('Clear Creek',10.4,(470000,4399000)),('Bear Creek',10,(473000,4390000)),('South Boulder Creek',10,(470000,4420000)),('Middle Fork South Platte River',10,(425000,4330000)),('South Fork South Platte River',10,(425000,4312000)),('Fourmile Creek',10,(478000,4288000)),('Fountain Creek',9.6,(500000,4305000)),('Geneva Creek',9.4,(441000,4373000)),('Lost Creek',9.4,(468000,4350000)),('West Plum Creek',9.6,(498000,4350000)),('Trout Creek',9.4,(484000,4318000))):
    g=st[st.gnis_name==t].g.iloc[0]
    path_label(g,t,CI5,s,WTXT,near=near)
path_label(st[st.gnis_name=='South Platte River'].g.iloc[0],'South Platte River',CI5,10.4,WTXT,near=(462000,4312000))
lk=q('lakes')
for n in('Elevenmile Canyon Reservoir','Spinney Mountain Reservoir','Antero Reservoir','Cheesman Lake','Chatfield Lake','Gross Reservoir','Rampart Reservoir'):
    g=lk[lk.gnis_name==n].geometry
    if len(g):
        g=max(g,key=lambda a:a.area);c=g.centroid;w=(g.bounds[2]-g.bounds[0])/SC/2;a,b=n.rsplit(' ',1) if len(n)>16 else (n,None)
        point_label(X(c.x),Y(c.y),[(a,CI5,9.2,WTXT)]+([(b,CI5,9.2,WTXT)] if b else []),r=.08+w*.6,maxd=1.0)
H=q('huc10').set_index('name')
def note(n,label,E,N): r=H.loc[n];area(f'{label}\n{r.pct:.1f}% aspen',E,N,11.5,'#4B4637',f=CI6,alpha=.95,sp=False,rad=1.3)
note('Bear Creek','Bear Creek watershed',472000,4383000);note('Outlet North Fork South Platte River','Lower North Fork canyons',476000,4366000);note('West Plum Creek','West Plum Creek watershed',496000,4344000);note('Beaver Creek','Beaver Creek watershed',488000,4287000);note('South Fork South Platte River','South Fork South Platte',428000,4303000);note('Lost Creek-South Platte River','Lost Creek & the Platte canyon',470500,4334500)
for t,E,N,s in(('SOUTH PARK',437000,4334000,16.5),('PIKES PEAK\nMASSIF',498500,4301500,12),('RAMPART RANGE',495000,4331000,12.5),('TARRYALL MOUNTAINS',455000,4344000,11.5),('KENOSHA MTNS',448000,4358500,10.5),('PLATTE RIVER MTNS',452500,4367500,10.5),('ARKANSAS HILLS',424000,4280500,11),('PUMA HILLS',454500,4316000,10.5),('GREAT PLAINS',501000,4383000,14),('THIRTYNINE MILE\nVOLCANIC FIELD',460500,4292500,11),('WEST OF THE DIVIDE\nASPEN NOT SHOWN',424500,4406000,11.5),('LOST CREEK\nWILDERNESS',461000,4346000,9.8),('MOUNT EVANS\nWILDERNESS',450000,4381000,9.4)):
    area(t,E,N,s,'#3A4B30' if 'WILD' in t else '#4B4637',alpha=.78)

# ---------- scale box ----------
ax.add_patch(Rectangle((UX(bx),UY(by)),BW*SC,BH*SC,fc=PAPER,ec=INK,lw=1.1,zorder=20));ax.add_patch(Rectangle((UX(bx+.05),UY(by+.05)),(BW-.1)*SC,(BH-.1)*SC,fc='none',ec=INK,lw=.4,zorder=20))
def btxt(x,y,t,f,s,c=INK,ha='center'): ax.text(UX(x),UY(y),t,fontproperties=f,fontsize=s,color=c,ha=ha,va='center',zorder=22,gid='title')
btxt(bx+1.82,by+1.2,'SCALE 1:175,000',CZ6,9.5)
for u,yy_,m_,n,lab in(('km',.78,1000,5,(0,5,10,15)),('miles',.4,1609.344,2,(0,2,4,6,8))):
    top=lab[-1]
    for i,a in enumerate(range(0,top,n if u=='miles' else 5)):
        w=(n if u=='miles' else 5)*m_/SC;ax.add_patch(Rectangle((UX(bx+.25+i*w),UY(by+yy_)),w*SC,.07*SC,fc=INK if i%2==0 else HALO,ec=INK,lw=.6,zorder=21))
    for a in lab: btxt(bx+.25+a*m_/SC,by+yy_-.11,str(a),CG6,9)
    btxt(bx+.25+top*m_/SC+.1,by+yy_+.035,u,CI5,9.5,ha='left')
ccx,ccy=bx+4.15,by+.64
for a,l in((0,.40),(90,.30),(180,.30),(270,.30),(45,.17),(135,.17),(225,.17),(315,.17)):
    r=np.radians(a);d=np.array([np.sin(r),np.cos(r)]);p=np.array([-d[1],d[0]]);b_=.055 if a%90==0 else .035
    for sg,fc in((1,INK),(-1,HALO)):
        ax.add_patch(MP([(UX(ccx),UY(ccy)),(UX(ccx+(p[0]*sg+d[0])*b_),UY(ccy+(p[1]*sg+d[1])*b_)),(UX(ccx+d[0]*l),UY(ccy+d[1]*l))],fc=fc,ec=INK,lw=.45,zorder=21))
btxt(ccx,ccy+.53,'N',CZ6,10)

# ---------- frame, graticule ----------
R=lambda x,y,w,h,**k:sheet.add_patch(Rectangle((x,y),w,h,fc='none',**k))
R(.45,.45,SW-.9,SH-.9,ec=INK,lw=2.6);R(.62,.62,SW-1.24,SH-1.24,ec=INK,lw=.7);R(MX,MY,MW,MH,ec=INK,lw=1.3,zorder=30);R(MX-.07,MY-.07,MW+.14,MH+.14,ec=INK,lw=.4,zorder=30)
ax2=fig.add_axes(ax.get_position(),zorder=40,frameon=False);ax2.set(xlim=(0,MW),ylim=(0,MH),xticks=[],yticks=[])
from scipy.optimize import brentq
tr=Transformer.from_crs(4326,32613,always_xy=True)
def tx(x,y,t,f,s,c=INK,ha='left',va='baseline',**k): return sheet.text(x,y,t,fontproperties=f,fontsize=s,color=c,ha=ha,va=va,**k)
deg=lambda v,h:f"{int(abs(v)+1e-6)}°{round((abs(v)-int(abs(v)+1e-6))*60):02d}′{h}"
for m6 in range(0,30):
    lo=-106-1/6+m6/6
    for yv,s_ in((FN1,1),(FN0,-1)):
        la=brentq(lambda l:tr.transform(lo,l)[1]-yv,38,41);x=X(tr.transform(lo,la)[0])
        if .4<x<MW-.4:
            y0=MY+(MH if s_>0 else 0);sheet.plot([MX+x]*2,[y0,y0+s_*.12],color=INK,lw=.7,zorder=31);tx(MX+x,y0+s_*.2,deg(lo,'W'),CG5,10,INK2,'center','center')
    la=38.5+m6/6
    for xv,s_ in((FE0,-1),(FE1,1)):
        y=Y(tr.transform(brentq(lambda l:tr.transform(l,la)[0]-xv,-107,-104),la)[1])
        if .3<y<MH-.3:
            x0=MX+(MW if s_>0 else 0);sheet.plot([x0,x0+s_*.12],[MY+y]*2,color=INK,lw=.7,zorder=31);tx(x0+s_*.19,MY+y,deg(la,'N'),CG5,10,INK2,'center','center',rotation=90)

# ---------- title ----------
land=~np.load(PROC+'west.npy');tot=(np.load(PROC+'m_all.npy')&land).sum()*g3.AC;n100=int((T0.acres>=100).sum());a100=T0.acres[T0.acres>=100].sum()
TC=11.6
tx(TC,46.02,'ASPENS OF THE FRONT RANGE',CZ7,64,ha='center');tx(TC,45.155,'The great groves, and the empty country between them',CI5,42,RUST,'center')
sheet.plot([TC-5.2,TC-.16],[44.86]*2,color=INK,lw=.8);sheet.plot([TC+.16,TC+5.2],[44.86]*2,color=INK,lw=.8);sheet.plot([TC],[44.86],marker='D',color=RUST,ms=7)
_seg=[('Quaking aspen, ',CG5),('Populus tremuloides',CI5),(', east of the Continental Divide  ·  Nederland to Cripple Creek, Colorado',CG5)];_w=[TextPath((0,0),t+'|',size=20,prop=f).get_extents().x1/72-TextPath((0,0),'|',size=20,prop=f).get_extents().x1/72 for t,f in _seg];_x=TC-sum(_w)/2
for (t,f),w in zip(_seg,_w): tx(_x,44.46,t,f,20);_x+=w
tx(TC,44.04,f'{n100} groves of 100 acres or more  ·  about {round(tot,-3):,.0f} acres of aspen in all',CG6,18,RUSTD,'center')
# locator
lx,ly,lw_,lh=20.55,44.35,2.45,2.45*.733
c=lambda lo,la:((lo+109.06)/(109.06-102.04)*lw_+lx,(la-36.99)/(41.0-36.99)*lh+ly)
from pyproj import Transformer as Tq
inv=Tq.from_crs(32613,4326,always_xy=True)
co=[c(*p) for p in((-109.05,37),(-109.05,41),(-102.05,41),(-102.05,37))];sheet.add_patch(MP(co,fc='#E6DCBF',ec=INK,lw=1.1))
fr=[c(*inv.transform(*p)) for p in((FE0,FN0),(FE0,FN1),(FE1,FN1),(FE1,FN0))];sheet.add_patch(MP(fr,fc=RUST,ec=RUSTD,lw=.8,alpha=.85))
p=c(-104.99,39.74);sheet.plot(*p,marker='o',ms=3.6,color=INK);tx(p[0]+.1,p[1],'Denver',CG6,10.5,va='center');tx(lx+.72,ly+.32,'COLORADO',CZ5,9.5,INK2,'center')

# ---------- plates below the map ----------
TOP=8.12
def head(x,w,t,sub=None):
    tx(x,TOP,t,CZ7,15.5);sheet.plot([x,x+w],[TOP-.12]*2,color=INK,lw=.8)
    if sub: tx(x,TOP-.36,sub,CI5,11.6,INK2)
# 1 grove list
x0=1.0;NL=24;head(x0,7.5,'LARGEST CONTINUOUS GROVES','Named for the nearest mapped place; numbers rank by size')
rows=[i for i in range(1,NL+1)];y=TOP-.68;tx(x0+4.62,y,'elevation, ft',CI5,10.6,INK2,'center');tx(x0+5.95,y,'acres',CI5,10.6,INK2,'right')
mx=T0.acres.iloc[0]
for i in rows:
    y=TOP-.68-.262*i;r=T0.loc[i];nm,rg=NAMES[i]
    tx(x0+.24,y,str(i),CG7,11.4,RUST,'right');tx(x0+.36,y,nm,CG7,12.2);tx(x0+2.6,y,rg,CI5,11.2,INK2)
    tx(x0+4.62,y,f'{round(r.zmin,-1):,.0f}–{round(r.zmax,-1):,.0f}',CG5,11.2,INK2,'center');tx(x0+5.95,y,f'{r.acres:,.0f}',CG7,12)
    sheet.texts[-1].set_ha('right');sheet.add_patch(Rectangle((x0+6.07,y-.015),1.43*r.acres/mx,.13,fc=GOLD,ec=RUSTD,lw=.45))
# 2 watershed map
x1=9.0;w1=4.55;head(x1,w1,'THICK AND THIN','Share of watershed land under aspen (blank: mostly off the map)')
hh=TOP-.52-1.02;ih=hh-.42;iw=ih*MW/MH
ix=x1+(w1-iw)/2;ia=fig.add_axes([ix/SW,1.22/SH,iw/SW,ih/SH],zorder=3);ia.set(xlim=(FE0,FE1),ylim=(FN0,FN1),xticks=[],yticks=[]);ia.patch.set_facecolor('#E9E1CB')
for sp in ia.spines.values(): sp.set(color=INK,lw=.8)
BR=[0,1,2.5,5,10,21];CL=['#EFE6CB','#E8D59A','#E3BE5E','#DE9A1E','#A3521A']
for n,r in H.iterrows():
    cc=CL[np.searchsorted(BR[1:-1],r.pct,'right')] if r.land>=11000 else '#E9E1CB'
    for p in getattr(r.geometry,'geoms',[r.geometry]):
        if p.geom_type=='Polygon':ia.add_patch(MP(np.asarray(p.exterior.coords)[:,:2],fc=cc,ec='#6B5A3C',lw=.45))
for n,t,dx,dy in(('Beaver Creek','Beaver Cr.',0,0),('Bear Creek','Bear Cr.',0,0),('Headwates Tarryall Creek','Upper\nTarryall Cr.',0,0),('Middle Clear Creek','Clear Cr.',0,0),('West Plum Creek','West\nPlum Cr.',0,0),('Outlet North Fork South Platte River','Lower\nNorth Fork',0,0),('South Fork South Platte River','South Fork\nS. Platte',0,0)):
    g=H.geometry[n];p=max(getattr(g,'geoms',[g]),key=lambda a:a.area).representative_point();dk=H.pct[n]>=10
    ia.text(p.x+dx,p.y+dy,f'{t}\n{H.pct[n]:.1f}%' if H.pct[n]<10 else f'{t}\n{H.pct[n]:.0f}%',fontproperties=CG7,fontsize=8.6,color=HALO if dk else INK,ha='center',va='center',linespacing=.92)
for i,cc in enumerate(CL):
    sheet.add_patch(Rectangle((x1+i*w1/5,.98),w1/5,.12,fc=cc,ec='#6B5A3C',lw=.45));tx(x1+(i+.5)*w1/5,.79,['under 1%','1–2.5','2.5–5','5–10','over 10%'][i],CG6,9.8,INK2,'center')
# 3 key + habitat
x2=14.05;w2=4.1;head(x2,w2,'MAP KEY');y=TOP-.42;dy=.3
def sw(y,**k): sheet.add_patch(Rectangle((x2,y-.03),.42,.16,**k))
def kt(y,t): tx(x2+.56,y,t,CG5,11.6)
sw(y,fc=GOLD,ec=RUSTD,lw=.6);kt(y,'Continuous grove, 100 acres or more');y-=dy
sw(y,fc=PALE,ec='none');kt(y,'Smaller or broken aspen');y-=dy
sheet.plot([x2,x2+.42],[y+.05]*2,color=RUSTD,lw=1.5,ls=(0,(5,2,1.2,2)));kt(y,'Continental Divide');y-=dy
sheet.plot([x2,x2+.42],[y+.05]*2,color='#38482F',lw=1,ls=(0,(1,2.2)));kt(y,'Wilderness boundary');y-=dy
sheet.plot([x2,x2+.42],[y+.05]*2,color='#6A5640',lw=1.3);kt(y,'Highway');sheet.plot([x2+1.75,x2+2.17],[y+.05]*2,color='#6A5640',lw=.6);tx(x2+2.31,y,'Other main road',CG5,11.6);y-=dy
sheet.plot([x2+.21],[y+.05],marker='^',ms=6.5,mfc='#4A3A26',mec=HALO);kt(y,'Summit');sheet.plot([x2+1.96],[y+.05],marker='D',ms=4,mfc=HALO,mec='#4A3A26');tx(x2+2.31,y,'Pass',CG5,11.6);y-=dy*1.55
tx(x2,y,'HABITAT',CZ7,12.5);sheet.plot([x2,x2+w2],[y-.09]*2,color=INK,lw=.5);y-=.34
for _,t,cc in HAB[:-1]: sw(y,fc=cc,ec='#6B5A3C',lw=.35);kt(y,t);y-=.285
y-=.08
import textwrap
def para(x,y,w,txt,s=10.8,lead=None,c=INK,lh=.178):
    """Wrapped paragraph by measured width; optional bold lead-in."""
    words=txt.split();ln=[];cur=''
    x_=x;first=True
    if lead: tx(x,y,lead,CG7,s,c);off_=size(lead+' ',CG7,s)[0]+.05
    else: off_=0
    for wd in words:
        t=(cur+' '+wd).strip()
        if size(t,CG5,s)[0]+(off_ if first else 0)>w: tx(x+(off_ if first else 0),y,cur,CG5,s,c);y-=lh;first=False;cur=wd
        else: cur=t
    tx(x+(off_ if first else 0),y,cur,CG5,s,c);return y-lh
# 4 elevation chart + definitions + sources
x3=18.6;w3=4.4;head(x3,w3,'WHERE IT GROWS','Acres of aspen by elevation')
Zf=Z*3.28084;mm=np.load(PROC+'m_all.npy')&land;bn=np.arange(8000,11500,500);v=[(mm&(Zf>=a)&(Zf<a+500)).sum()*g3.AC for a in bn];y=TOP-.66
for a,u in zip(bn[::-1],v[::-1]):
    tx(x3+1.12,y,f'{a:,}–{a+500:,}',CG5,10.4,INK2,'right');sheet.add_patch(Rectangle((x3+1.22,y-.02),2.5*u/max(v),.14,fc=GOLD,ec=RUSTD,lw=.45));tx(x3+1.3+2.5*u/max(v),y,f'{round(u,-2):,.0f}',CG6,10.4);y-=.199
y-=.2;tx(x3,y,'WITHIN FIVE MILES',CZ7,12.5);sheet.plot([x3,x3+w3],[y-.09]*2,color=INK,lw=.5);y-=.29;tx(x3,y,'Share of the surrounding land under aspen',CI5,11.6,INK2);y-=.27
G5=[('Bison Reservoir',*loc('Bison Reservoir','Reservoir')),('Kenosha Pass',*loc('Kenosha Pass','Gap'))]+[(n,*loc(n,'Populated Place')) for n in('Como','Central City','Nederland','Bailey','Evergreen','Deckers')]+[('Guanella Pass',*loc('Guanella Pass','Gap'))]
v5=[]
for n,E,N in G5:
    j=int((E-FE0)/10);i=int((FN1-N)/10);i0,j0=max(0,i-805),max(0,j-805);sl_=(slice(i0,i+805),slice(j0,j+805));a,b=np.ogrid[i0-i:min(land.shape[0],i+805)-i,j0-j:min(land.shape[1],j+805)-j];k_=(a*a+b*b<804.67**2)&land[sl_];v5.append((100*mm[sl_][k_].mean(),n))
for u,n in sorted(v5)[::-1]:
    tx(x3+1.12,y,n,CG5,10.4,INK2,'right');sheet.add_patch(Rectangle((x3+1.22,y-.02),2.5*u/max(v5)[0],.14,fc=GOLD,ec=RUSTD,lw=.45));tx(x3+1.3+2.5*u/max(v5)[0],y,f'{u:.0f}%' if u>=9.5 else f'{u:.1f}%',CG6,10.4);y-=.199
print(sorted(v5))
y-=.12;tx(x3,y,'SOURCES & METHOD',CZ7,12.5);sheet.plot([x3,x3+w3],[y-.09]*2,color=INK,lw=.5);y-=.3
for l,t in(('Aspen:','classified for this map at 10 m from five Copernicus Sentinel-2 dates, 2022–2025 (July green, fall gold, October bare), trained where LANDFIRE and NLCD agree; approach after Cook et al. 2024, Remote Sensing 16:1619. Modeled, not surveyed.'),
('Grove:','connected aspen canopy, split where it narrows below 30 m. A grove may hold many clones.'),
('Habitat:','LANDFIRE LF2024 Existing Vegetation Type; NLCD 2021.'),
('Terrain:','USGS 3DEP 1/3 arc-second. Summit heights are read from this model and can run some 10–20 ft low.'),
('Water, watersheds, roads, names:','USGS NHD, WBD, National Transportation Dataset and GNIS. Watershed shares cover only land inside the map.'),('Wilderness:','USDA Forest Service.')):
    y=para(x3,y,w3,t,10.2,l,lh=.163)-.025
print('sources end y',round(y,2))
tx(MX+MW,.72,'Projection: UTM zone 13N, WGS 84  ·  Hillshade az 315°  ·  Map by Peter Caprio  ·  Generated with Claude Code',CI5,10,INK2,'right')

rep=map_qa.audit(fig,map_ax=ax,profile='poster');print(rep.summary());print('dropped:',dropped)
os.makedirs('output',exist_ok=True);map_qa.save_overlay(fig,rep,PROC+'qa.png',scale=min(1,60/DPI))
out='output/front-range-aspens-24x48' if DPI>=300 else PROC+'preview'
from PIL import Image;Image.MAX_IMAGE_PIXELS=None
im=Image.frombuffer('RGBA',fig.canvas.get_width_height(),fig.canvas.buffer_rgba()).convert('RGB');im.save(out+('.jpg' if DPI>=300 else '.png'),**({'quality':93,'dpi':(DPI,DPI),'subsampling':0} if DPI>=300 else {}))
if DPI>=300: im.save(out+'.pdf',resolution=DPI,quality=92)
