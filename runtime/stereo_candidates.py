"""Stereo candidates operating in the original rectified camera coordinates."""
import cv2
import numpy as np
from periodic_stereo_cached import PeriodicStereo

class Stereo:
    def __init__(self, calibration, mode):
        self.mode = mode
        self.width = {'checked480':480, 'checked640':640}.get(mode,320)
        self.height = self.width*9//16
        self.scale = self.width/1280
        self.n = int(np.ceil(48*self.width/320/16))*16
        if mode == 'near96':self.n = 96
        self.c = calibration
        if mode in ('main','checked','speckles'):
            self.core = PeriodicStereo(calibration['P1'],calibration['P2'],.25,48)
        elif mode == 'consensus':
            from consensus_stereo import PeriodicStereo as Consensus
            self.core = Consensus(calibration['P1'],calibration['P2'],.25,48)
        else:
            self.clahe = cv2.createCLAHE(2,(8,8))
            if mode == 'bm':
                self.left = cv2.StereoBM_create(self.n,17)
                self.right = cv2.StereoBM_create(self.n,17)
                self.right.setMinDisparity(-self.n)
            else:
                block = 9 if mode == 'near96' else 17
                def matcher(minimum):
                    return cv2.StereoSGBM_create(minimum,self.n,block,8*block*block,
                        32*block*block,1,31,5 if mode == 'near96' else 0,0,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
                self.left,self.right=matcher(0),matcher(-self.n)

    def compute(self, left, right):
        size=(self.width,self.height)
        left,right=[cv2.resize(im,size,interpolation=cv2.INTER_AREA) for im in (left,right)]
        if self.mode in ('main','checked','speckles','consensus'):
            if self.mode in ('checked','speckles'):self.core.count=0
            z=self.core.compute(left,right)
            if self.mode=='speckles':
                # Filter disparity components before projection, retaining original values.
                c=self.c
                den=abs(c['P2'][0,3])*self.scale/1000
                disparity=np.full(z.shape,-16,np.int16)
                valid=np.isfinite(z)
                disparity[valid]=np.rint((den/z[valid]+
                    (c['P1'][0,2]-c['P2'][0,2])*self.scale)*16).astype(np.int16)
                cv2.filterSpeckles(disparity,-16,40,16)
                z[disparity<0]=np.nan
            return z
        dy=0. if self.mode == 'near96' else -5.4*self.width/640
        right=cv2.warpAffine(right,np.float32([[1,0,0],[0,1,dy]]),size)
        a,b=self.clahe.apply(left),self.clahe.apply(right)
        d=self.left.compute(a,b).astype(np.float32)/16
        dr=self.right.compute(b,a).astype(np.float32)/16
        yy,xx=np.indices(d.shape);rx=np.rint(xx-d).astype(int)
        sample=dr[yy,np.clip(rx,0,self.width-1)]
        den=d-(self.c['P1'][0,2]-self.c['P2'][0,2])*self.scale
        with np.errstate(divide='ignore',invalid='ignore'):
            z=abs(self.c['P2'][0,3])*self.scale/den/1000
        valid=(rx>=0)&(rx<self.width)&(d>0)&(den>0)&(sample>-self.n)&(sample<=0)&(abs(d+sample)<=1)&(z>=.2)&(z<=4)
        if dy:
            valid[-int(np.ceil(abs(dy))):]=False
        z[~valid]=np.nan
        return z
