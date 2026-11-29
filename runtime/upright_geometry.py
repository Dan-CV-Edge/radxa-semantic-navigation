"""Geometry for a camera mounted upside down, with its optical axis horizontal."""
import cv2
import numpy as np

class Geometry:
    def __init__(self, calibration, height=.094, floor_pitch_degrees=0.):
        self.c = calibration
        self.height = height
        angle=np.deg2rad(floor_pitch_degrees)
        self.floor_normal=np.array([0.,-np.cos(angle),np.sin(angle)])
        self.maps = []
        for side, index in [('left', 1), ('right', 2)]:
            intrinsic = calibration['K_' + side].copy()
            intrinsic[:2] *= .5
            projection = calibration['P' + str(index)].copy()
            projection[:2] *= .5
            self.maps.append(cv2.initUndistortRectifyMap(
                intrinsic, calibration['D_' + side], calibration['R' + str(index)],
                projection, (640, 360), cv2.CV_16SC2))
        mx, my = cv2.convertMaps(*self.maps[0], cv2.CV_32FC1)
        self.chroma_maps = ((mx-.5)*.5, (my-.5)*.5)
        self.to_body = np.diag([-1., -1., 1.]) @ calibration['R1'].T

    def rectify(self, nv21):
        gray = [cv2.remap(nv21[:360, i*640:(i+1)*640], *self.maps[i],
                          cv2.INTER_LINEAR) for i in range(2)]
        uv = nv21[360:].reshape(180, 640, 2)[:, :320]
        channels = [cv2.remap(uv[:, :, i], *self.chroma_maps, cv2.INTER_LINEAR)
                    for i in range(2)]
        color = cv2.cvtColor(cv2.merge((gray[0], *channels)), cv2.COLOR_YCrCb2BGR)
        return gray[0], gray[1], color

    def points(self, depth):
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        z = depth[v, u]
        scale = depth.shape[1] / 1280
        p = self.c['P1'] * 1.
        p[:2] *= scale
        xyz = np.column_stack(((u-p[0,2])*z/p[0,0],
                               (v-p[1,2])*z/p[1,1], z))
        return v, u, xyz @ self.to_body.T

    def map(self, depth, method='fixed', minimum_points=1, return_mask=False):
        v, u, points = self.points(depth)
        normal = self.floor_normal.copy()
        expected = points @ normal + self.height
        offset = self.height
        accepted = False
        if method == 'adaptive':
            ids = np.flatnonzero((abs(expected) < .04) & (points[:,2] < 3))
            # All geometrically eligible points participate in the fit.
            if len(ids) >= 30:
                sample = points[ids]
                design = np.column_stack((sample[:,0], sample[:,2], np.ones(len(ids))))
                beta = np.linalg.lstsq(design, sample[:,1], rcond=None)[0]
                for _ in range(3):
                    residual = sample[:,1] - design @ beta
                    weights = np.sqrt(np.minimum(1., .01 / np.maximum(abs(residual), 1e-6)))
                    beta = np.linalg.lstsq(design*weights[:,None],
                                           sample[:,1]*weights, rcond=None)[0]
                candidate = np.array([beta[0], -1., beta[1]])
                length = np.linalg.norm(candidate)
                candidate /= length
                candidate_offset = beta[2]/length
                if (candidate @ self.floor_normal > np.cos(np.deg2rad(5)) and
                        abs(candidate_offset-self.height) <= .02):
                    normal, offset = candidate, float(candidate_offset)
                    accepted = True
        height = points @ normal + offset
        col = np.floor((points[:,0]+2)/.05).astype(int)
        row = np.floor(points[:,2]/.05).astype(int)
        inside = (col>=0)&(col<80)&(row>=0)&(row<80)
        ids = row[inside]*80+col[inside]
        heights = height[inside]
        floors = np.bincount(ids[abs(heights)<.02], minlength=6400)
        obstacles = np.bincount(ids[(heights>=.03)&(heights<1.5)], minlength=6400)
        grid = np.full(6400, -1, np.int8)
        grid[floors>=minimum_points] = 0
        grid[obstacles>=minimum_points] = 100
        # Residual is diagnostic: selected points can include actual objects.
        metrics = {'plane_height_m': offset, 'adaptive_accepted': accepted,
                   'floor_support_points': int((abs(height)<.02).sum()),
                   'near_plane_residual_m': float(np.median(abs(expected[abs(expected)<.04])))
                   if (abs(expected)<.04).any() else None,
                   'free_cells': int((grid==0).sum()),
                   'obstacle_cells': int((grid==100).sum())}
        if return_mask:
            floor_mask=np.zeros(depth.shape,bool)
            floor_mask[v,u]=abs(height)<.02
            return grid.reshape(80,80),metrics,floor_mask
        return grid.reshape(80,80), metrics
