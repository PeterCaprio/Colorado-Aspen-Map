"""Painted base: habitat colour x multidirectional relief + aspen, 10 m, computed in overlapping strips."""
import sys,importlib;sys.path.insert(0,'scripts')
import numpy as np,pandas as pd;from scipy import ndimage as nd;from grid import *;from palette import *
S=importlib.import_module('03_groves').s;f4='float32'
hx=lambda h:np.array([int(h[i:i+2],16) for i in(1,3,5)],f4)/255
z0=np.load(PROC+'dem.npy',mmap_mode='r')[S];L=lambda n:np.load(PROC+n+'.npy',mmap_mode='r');h0,gl0,m0,w0=L('hab'),L('groves'),L('m_all'),L('west')
ac=np.r_[False,pd.read_csv(PROC+'groves.csv').acres.values>=100];lut=np.zeros((16,3),f4)
for i,_,c in HAB: lut[i]=hx(c)
def shade(z):
    zs=nd.gaussian_filter(z,1.3);gy,gx=np.gradient(zs,10);gy=-gy;sl=np.arctan(2*np.hypot(gx,gy));asp=np.arctan2(-gx,-gy);hs=np.zeros_like(z);al=np.radians(38)
    for a,w in((315,.4),(270,.2),(360,.2),(225,.12),(45,.08)): hs+=f4_(w*np.clip(np.sin(al)*np.cos(sl)+np.cos(al)*np.sin(sl)*np.cos(np.radians(a)-asp),0,1))
    return hs,np.degrees(np.arctan(np.hypot(gx,gy))).astype(f4)
f4_=lambda a:np.asarray(a,f4)
lo,hi=np.percentile(np.concatenate([shade(f4_(z0[i:i+400]))[0][::5,::5].ravel() for i in range(0,z0.shape[0]-400,1500)]),(1,99.5))
out=np.lib.format.open_memmap(PROC+'base.npy','w+','uint8',z0.shape+(3,));P=170;H=z0.shape[0]
for r in range(0,H,1500):
    a,b=max(0,r-P),min(H,r+1500+P);z=f4_(z0[a:b]);m=m0[a:b];west=w0[a:b];big=ac[gl0[a:b]]
    hs,deg=shade(z);hs=np.clip((hs-lo)/(hi-lo),0,1);ao=np.clip((z-nd.gaussian_filter(z,40))/260,-1,1)
    c=lut[h0[a:b]]
    for k in range(3): c[...,k]=nd.gaussian_filter(c[...,k],1.2)
    t=(np.clip((deg-32)/10,0,1)*(z>3300)*.3+(deg>38)*(z>1900)*.18).astype(f4)[...,None];c+=(np.array([.62,.60,.56],f4)-c)*t
    c*=((.60+.62*hs)*(1+.10*ao)).astype(f4)[...,None];np.clip(c,0,1,out=c)
    f=nd.gaussian_filter(west.astype(f4),12)[...,None]*f4_(.62);c+=((.80+.24*hs).astype(f4)[...,None]*hx(PAPER)-c)*f
    s2=(.80+.30*hs).astype(f4)[...,None]
    for mk,col,al in((m&~big&~west,PALE,.92),(big,GOLD,1.)):
        k=nd.gaussian_filter(mk.astype(f4),.5)[...,None]*f4_(al);c+=(np.clip(hx(col)*s2,0,1)-c)*k
    e=min(H,r+1500);out[r:e]=(np.clip(c[r-a:e-a],0,1)*255).astype('uint8')
