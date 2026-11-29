"""Conservative stereo candidate: LR-checked baseline plus two-window agreement.
No hole filling. Slower quality mode, not default Main. Depth calibration remains provisional.
"""
import cv2 as cv,numpy as np
class PeriodicStereo:
 def __init__(self,p,q,scale,n):
  self.p=p;self.q=q;self.scale=scale;self.n=n;self.count=0;self.checked=True;self.clahe=cv.createCLAHE(2,(8,8));self.matchers={};self.cache={}
  for k,p2 in [(17,32),(5,64),(9,64),(17,64)]:
   for mind in [0,-n]:self.matchers[k,p2,mind]=cv.StereoSGBM_create(mind,n,k,8*k*k,p2*k*k,1,31,0,0,2,cv.STEREO_SGBM_MODE_SGBM_3WAY)
 def _pair(self,a,b,k,p2):
  d=self.matchers[k,p2,0].compute(a,b).astype(np.float32)/16;dr=self.matchers[k,p2,-self.n].compute(b,a).astype(np.float32)/16
  if d.shape not in self.cache:self.cache[d.shape]=np.indices(d.shape)
  yy,xx=self.cache[d.shape];rx=np.rint(xx-d).astype(int);inside=(rx>=0)&(rx<d.shape[1]);rx=np.clip(rx,0,d.shape[1]-1);sample=dr[yy,rx];den=d-(self.p[0,2]-self.q[0,2])*self.scale;z=np.full(d.shape,np.nan,np.float32);np.divide(abs(self.q[0,3])*self.scale/1000,den,out=z,where=den>0)
  valid=inside&(d>0)&(den>0)&(z>=.2)&(z<=4)&(sample>-self.n)&(sample<=0)&(abs(d+sample)<=1);margin=max(8,(k+1)//2);valid[:margin]=False;valid[-margin:]=False
  fixed=np.rint(np.where(valid,d,-1)*16).astype(np.int16);cv.filterSpeckles(fixed,-16,80,32);valid&=fixed>=0;return d,z,valid
 def compute(self,left,right):
  h,w=left.shape;a=self.clahe.apply(left)
  def preprocess(shift):return self.clahe.apply(cv.warpAffine(right,np.float32([[1,0,0],[0,1,shift]]),(w,h)))
  original=preprocess(-5.4*w/640);_,z,base=self._pair(a,original,17,32);b=preprocess(-6*w/640);bank=[self._pair(a,b,k,64) for k in [5,9,17]];added=np.zeros(base.shape,bool)
  for i,j in [(0,1),(0,2),(1,2)]:
   da,za,va=bank[i];db,zb,vb=bank[j];agree=va&vb&(abs(da-db)<=1);take=agree&~base&~added;z[take]=(za[take]+zb[take])*.5;added|=agree&~base
  self.baseline_valid=base;self.added_measured=added;self.confidence=base|added;self.reconstructed=np.zeros(base.shape,bool);z[~self.confidence]=np.nan;self.checked=True;self.count+=1;return z
