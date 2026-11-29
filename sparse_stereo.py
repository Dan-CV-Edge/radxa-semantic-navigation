"""Sparse stereo with bounded template searches near each sampled pixel."""
import cv2
import numpy as np


def measure(left, right, points, calibration):
    result = []
    fb = abs(calibration['P2'][0, 3]) * .25 / 1000
    offset = (calibration['P1'][0, 2]-calibration['P2'][0, 2])*.25
    height,width = left.shape
    for x,y in points:
        lo=max(3,x-95)
        hi=min(width-4,x-1)
        if not (3<=x<width-3 and 5<=y<height-5 and hi-lo>=5):
            continue
        patch=left[y-3:y+4,x-3:x+4]
        if patch.std()<8:
            continue
        scores=cv2.matchTemplate(right[y-5:y+6,lo-3:hi+4],patch,cv2.TM_CCOEFF_NORMED)
        row,col=np.unravel_index(scores.argmax(),scores.shape)
        peak=float(scores[row,col])
        alternatives=scores.copy()
        alternatives[:,max(0,col-2):col+3]=-1
        if peak<.8 or peak-float(alternatives.max())<.06:
            continue
        matched=lo+col
        ry=y+row-2
        reverse=cv2.matchTemplate(left[y-5:y+6,matched-3:min(width,matched+99)],
                                 right[ry-3:ry+4,matched-3:matched+4],cv2.TM_CCOEFF_NORMED)
        sy,sx=np.unravel_index(reverse.argmax(),reverse.shape)
        if abs(matched+sx-x)>1 or abs(sy-2)>1:
            continue
        d=x-matched-offset
        if d>0 and .2<=fb/d<=4:
            result.append((x,y,fb/d))
    return np.asarray(result).reshape(-1,3)
