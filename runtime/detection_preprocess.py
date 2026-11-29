"""Reusable RGB CHW UINT8 letterbox, byte-equivalent to reference preprocessing."""
import cv2,numpy as np
class ReusablePreprocessor:
 def __init__(self):self.tensor=np.full((3,640,640),114,np.uint8);self.shape=None
 def __call__(self,eye):
  h,w=eye.shape[:2]
  if self.shape!=(h,w):
   ratio=min(640/w,640/h);nw,nh=round(w*ratio),round(h*ratio);left,top=(640-nw)//2,(640-nh)//2;self.transform=(ratio,left,top);self.size=(nw,nh);self.resized=np.empty((nh,nw,3),np.uint8);self.planes=[self.tensor[i,top:top+nh,left:left+nw] for i in range(3)];self.tensor.fill(114);self.shape=(h,w)
  cv2.resize(eye,self.size,dst=self.resized);cv2.mixChannels([self.resized],self.planes,[0,2,1,1,2,0]);return self.tensor,self.transform
