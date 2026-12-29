"""10 m aspen probability from Sentinel-2 seasonal phenology.

Labels: LANDFIRE LF2024 EVT aspen AND NLCD 2021 deciduous forest (positive); neither (negative).
Validation: whole 10 km blocks held out. After Cook et al. 2024 (Remote Sensing 16:1619)."""
import sys,numpy as np; sys.path.insert(0,'scripts'); from grid import *
from scipy.ndimage import uniform_filter,minimum_filter
from sklearn.ensemble import HistGradientBoostingClassifier as G
from sklearn.metrics import precision_recall_fscore_support as prf
from concurrent.futures import ProcessPoolExecutor as P
L=lambda n:np.load(PROC+n+'.npy',mmap_mode='r')
D={'su':'20240729','f1':'20230923','f2':'20241002','lo':'20251022','l2':'20221018'}
def feats(r0,r1):
    p=6;a=max(0,r0-p);b=min(H,r1+p)
    g=lambda d,k:np.asarray(L(f's2_{D[d]}_{k}')[a:b],'float32')+1
    nd=lambda x,y:(x-y)/(x+y)
    s={k:g('su',k) for k in('B02','B03','B04','B05','B08','B11')}
    nsu=nd(s['B08'],s['B04']); F=[nsu,nd(s['B08'],s['B05']),nd(s['B08'],s['B11']),s['B08'],s['B03'],s['B11'],s['B04']]
    nf=[]
    for q in('f1','f2'):
        r,gr,b2,n=(g(q,k) for k in('B04','B03','B02','B08')); nd_=nd(n,r);nf.append(nd_)
        F+=[nd_,nd(r,gr),nd(gr,b2),n]
    lr,ln,lg,ls=(g('lo',k) for k in('B04','B08','B03','B11')); nlo=nd(ln,lr); nl2=nd(g('l2','B08'),g('l2','B04'))
    F+=[nlo,nl2,nsu-nlo,nsu-nl2,ln,ls,nd(lg,ls),ln/s['B08']]
    F+=[uniform_filter(nsu-nlo,5),uniform_filter(nlo,5),uniform_filter(s['B08'],5),uniform_filter(nsu,5)]
    F+=[np.asarray(L('dem')[a:b],'float32')]
    X=np.stack(F,-1); return X[r0-a:r0-a+(r1-r0)]
def lab(r0,r1):
    e=np.asarray(L('EVT')[r0:r1]);n=np.asarray(L('NLCD')[r0:r1])
    pos=(e==7011)&(n==41); neg=~((e==7011)|(n==41)|(e==9022)|(n==90)|(n==43))
    pos=minimum_filter(pos,5); neg=minimum_filter(neg,5)
    return pos,neg,e
def sample(r0):
    r1=min(H,r0+600);X=feats(r0,r1);p,n,e=lab(r0,r1);rng=np.random.default_rng(r0);o=[]
    sub=n&np.isin(e,[7107,7086,9021,9017,7145,9019,9028]) # deciduous look-alikes, oversampled
    for m,k,y in((p,6000,1),(n,9000,0),(sub,3000,0)):
        i=np.flatnonzero(m); i=rng.choice(i,min(k,len(i)),False); rr,cc=np.unravel_index(i,m.shape)
        o.append((X[rr,cc],np.full(len(i),y),(r0+rr)//1000*100+cc//1000))
    return [np.concatenate(z) for z in zip(*o)]
def pred(M,r0):
    r1=min(H,r0+500);X=feats(r0,r1);o=np.zeros((r1-r0,W),'uint8')
    k=(X[...,0]>.45)&((X[...,17]>.08)|(X[...,18]>.08))      # must be green in July and lose leaves by late October
    if k.any(): o[k]=(M.predict_proba(X[k])[:,1]*250).astype('uint8')
    return o
if __name__=='__main__':
    import pickle
    if sys.argv[1]=='train':
        # sample() only uses numpy/scipy, so forking here (before any OpenMP call) is safe
        with P(4) as e: X,y,b=[np.concatenate(z) for z in zip(*e.map(sample,range(0,H,600)))]
        te=(b*7919)%5==0; kw=dict(max_iter=220,learning_rate=.08,max_leaf_nodes=40,l2_regularization=1,early_stopping=False)
        m=G(**kw).fit(X[~te],y[~te]);q=m.predict_proba(X[te])[:,1]
        print('n',len(y),'pos',y.mean().round(3),'held-out share',te.mean().round(2))
        for t in(.3,.5,.7): print(t,[round(float(v),3) for v in prf(y[te],q>t,average='binary')[:3]])
        pickle.dump(G(**kw).fit(X,y),open(PROC+'model.pkl','wb')); np.lib.format.open_memmap(PROC+'aspen_p.npy','w+','uint8',(H,W))
    else:   # shard k of 4, separate process, OMP_NUM_THREADS=1
        M=pickle.load(open(PROC+'model.pkl','rb')); out=np.load(PROC+'aspen_p.npy',mmap_mode='r+')
        for r in range(int(sys.argv[2])*500,H,2000): v=pred(M,r); out[r:r+len(v)]=v
        out.flush()
