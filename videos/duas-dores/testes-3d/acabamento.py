
import sys,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as g
a=np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(np.float32)/255; h,w,_=a.shape; k=h/1920
l=np.clip(a-.72,0,1); b=sum(np.stack([g(l[...,c],s*k) for c in range(3)],-1)*m for s,m in((8,.35),(30,.4),(90,.45)))
o=1-(1-a)*(1-np.clip(b,0,1)*.8)
y,x=np.mgrid[0:h,0:w]; d=np.hypot((x/w-.5)*1.0,(y/h-.48)*1.05); o*=(1-.42*np.clip((d-.28)/.45,0,1)**1.6)[...,None]
n=g(np.random.default_rng(1).normal(0,1,(h,w)),.7*k); o+=(n*.022*(1-abs(o.mean(-1)-.4)))[...,None]
Image.fromarray((np.clip(o,0,1)*255).astype(np.uint8)).save(sys.argv[2])
