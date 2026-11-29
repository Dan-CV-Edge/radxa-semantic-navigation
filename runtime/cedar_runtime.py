import ctypes as C
from pathlib import Path
import numpy as np,cv2
class Decoder:
 def __init__(self,w,h,full_range=False):
  self.full_range=full_range
  self.lib=C.CDLL(str(Path(__file__).resolve().parent/'libcedar_decode.so'));l=self.lib
  l.ve_open.argtypes=[C.c_int,C.c_int];l.ve_open.restype=C.c_void_p;l.ve_error.restype=C.c_char_p;l.ve_decode.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_void_p]
  self.ctx=l.ve_open(w,h)
  if not self.ctx:raise RuntimeError(l.ve_error().decode())
  self.out=np.empty((h*3//2,w),np.uint8);self.meta=np.zeros(4,np.int32)
 def decode(self,j):
  j=np.ascontiguousarray(j)
  if self.lib.ve_decode(self.ctx,j.ctypes.data,j.size,self.out.ctypes.data,self.out.size,self.meta.ctypes.data):raise RuntimeError(self.lib.ve_error().decode())
  if self.full_range:
   h=int(self.meta[1]);w=int(self.meta[0]);uv=self.out[h:].reshape(h//2,w//2,2)
   cr=cv2.resize(uv[:,:,0],(w,h));cb=cv2.resize(uv[:,:,1],(w,h))
   return cv2.cvtColor(cv2.merge((self.out[:h],cr,cb)),cv2.COLOR_YCrCb2BGR)
  return cv2.cvtColor(self.out,cv2.COLOR_YUV2BGR_NV21)

 def decode_nv21(self,j):
  j=np.ascontiguousarray(j)
  if self.lib.ve_decode(self.ctx,j.ctypes.data,j.size,self.out.ctypes.data,self.out.size,self.meta.ctypes.data):raise RuntimeError(self.lib.ve_error().decode())
  return self.out.copy()
