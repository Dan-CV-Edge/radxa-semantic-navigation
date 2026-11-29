import cv2,numpy as np
_COORDS={}
def coords(shape):
 if shape not in _COORDS:_COORDS[shape]=np.indices(shape)
 return _COORDS[shape]
class PeriodicStereo:
 def __init__(self,p,q,scale,n):
  self.count=0;self.checked=False;self.p=p;self.q=q;self.scale=scale;self.n=n;self.clahe=cv2.createCLAHE(2,(8,8));make=lambda mind:cv2.StereoSGBM_create(mind,n,17,8*17*17,32*17*17,1,31,0,0,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY);self.left=make(0);self.right=make(-n)
 def compute(self,left,right):
  h,w=left.shape;dy=-5.4*w/640;right=cv2.warpAffine(right,np.float32([[1,0,0],[0,1,dy]]),(w,h));a,b=[self.clahe.apply(x) for x in (left,right)];d=self.left.compute(a,b).astype(np.float32)/16;self.checked=self.count%5==0;self.count+=1;dr=self.right.compute(b,a).astype(np.float32)/16 if self.checked else None;yy,xx=coords(d.shape);rx=np.rint(xx-d).astype(int);sample=dr[yy,np.clip(rx,0,w-1)] if self.checked else None;den=d-(self.p[0,2]-self.q[0,2])*self.scale
  with np.errstate(divide='ignore',invalid='ignore'):z=abs(self.q[0,3])*self.scale/den/1000
  valid=(rx>=0)&(rx<w)&(d>0)&(den>0)&np.isfinite(z)&(z>=.2)&(z<=4);
  if self.checked:valid&=(sample>-self.n)&(sample<=0)&(abs(d+sample)<=1)
  valid[-int(np.ceil(abs(dy))):]=False;z[~valid]=np.nan;return z
