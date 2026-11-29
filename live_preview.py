"""Compare live RGB floor mapping and stereo on identical captured frames."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from sparse_stereo import measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--general-every', type=int, default=1,
                        help='General stereo interval, 0 disables it')
    parser.add_argument('--floor-conflict-filter', action='store_true')
    parser.add_argument('--stationary', action='store_true', help='Confirm obstacles in 2 of the last 3 frames')
    parser.add_argument('--stereo', choices=['full', 'corridor'], default='corridor')
    args = parser.parse_args()
    if args.general_every < 0: parser.error("general-every must be nonnegative")
    sys.path.insert(0, str(args.base.resolve()))
    from cedar_runtime import Decoder
    from detection_preprocess import ReusablePreprocessor
    from human_live import detect, CLASSES
    from human_runtime import Network
    from live_capture import live_frames
    from stereo_candidates import Stereo
    from upright_geometry import Geometry

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    c = dict(np.load(args.base / 'stereo_calibration.npz'))
    geometry = Geometry(c)
    stereo = Stereo(c, 'near96')
    decoder = Decoder(1280, 360)
    prep = ReusablePreprocessor()
    net = Network(str(args.base / 'human.nb'))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(args.model), opts, providers=['CPUExecutionProvider'])
    inp = model.get_inputs()[0]
    _, _, h, w = inp.shape

    yy, xx = np.indices((180, 320))
    overlay_tint = np.full((360,640,3), (30,210,30), dtype=np.uint8)
    # Sample RGB at each ground cell centre to avoid gaps between projected pixels.
    rows, cols = np.indices((80, 80))
    ground_x = (cols + .5) * .05 - 2
    ground_z = (rows + .5) * .05
    nx, ny, nz = geometry.floor_normal
    ground_y = -(geometry.height + nx * ground_x + nz * ground_z) / ny
    camera_xyz = np.stack((ground_x, ground_y, ground_z), axis=-1) @ geometry.to_body
    projection = c['P1'] * .5
    x, y, z = np.moveaxis(camera_xyz, -1, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        map_u = (639 - (projection[0, 0] * x / z + projection[0, 2])).astype(np.float32)
        map_v = (359 - (projection[1, 1] * y / z + projection[1, 2])).astype(np.float32)
    map_u[z <= 0] = -1
    map_v[z <= 0] = -1

    def infer(image):
        t = perf_counter()
        tensor, transform = prep(image)
        boxes, scores = net.run(tensor)
        return detect(boxes, scores, transform, image.shape, .25), (perf_counter()-t)*1000

    from collections import deque
    completion_times = deque(maxlen=20)
    obstacle_history = []

    frame_index = 0

    def process(payload, preview):
        nonlocal frame_index
        general_due = args.general_every > 0 and frame_index % args.general_every == 0
        frame_index += 1
        start = perf_counter()
        l, r, color = geometry.rectify(decoder.decode_nv21(payload))
        image = cv2.flip(color, -1)
        t = perf_counter()
        detected = pool.submit(infer, image)
        if not general_due:
            depth = np.full((180,320), np.nan, np.float32)
        elif args.stereo == 'full':
            depth = stereo.compute(l, r)
        else:
            # Full horizontal disparity support, only the lower part of the upright image.
            # Four additional rows support the 9-pixel matching window.
            depth = np.full((180,320), np.nan, np.float32)
            left, right = [stereo.clahe.apply(cv2.resize(eye,(320,180),interpolation=cv2.INTER_AREA))[:100]
                           for eye in (l,r)]
            dl = stereo.left.compute(left,right)/16
            dr = stereo.right.compute(right,left)/16
            rx = np.rint(xx[:100]-dl).astype(int)
            sample = dr[yy[:100],rx.clip(0,319)]
            den = dl-(c['P1'][0,2]-c['P2'][0,2])*.25
            with np.errstate(divide='ignore',invalid='ignore'):
                z = abs(c['P2'][0,3])*.25/1000/den
            ok = (rx>=0)&(rx<320)&(dl>0)&(sample>-96)&(sample<=0)&(abs(dl+sample)<=1)&(z>=.2)&(z<=4)
            depth[:96] = np.where(ok,z,np.nan)[:96]
        st = perf_counter()
        x = cv2.cvtColor(cv2.resize(image,(w,h)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        x = (x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        y = model.run(None,{inp.name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
        floor_logits = cv2.resize(y[1]-y[0],(640,360))
        mask = floor_logits > np.log(.7/.3)
        seg = perf_counter()
        # Require three adjacent image samples with similar measured depth and height.
        v, u, xyz = geometry.points(depth)
        height = xyz @ geometry.floor_normal + geometry.height
        elevated = (height >= .03) & (height < 1.5)
        # Only elevated samples can become obstacles. Check their neighbours
        # instead of computing a support count for all image pixels.
        candidates = np.zeros(depth.shape, bool)
        candidates[v[elevated], u[elevated]] = True
        heights = np.zeros(depth.shape, np.float32)
        heights[v, u] = height
        padded_depth = np.pad(depth, 1, constant_values=np.nan)
        padded_height = np.pad(heights, 1)
        padded_candidates = np.pad(candidates, 1)
        ev, eu = v[elevated], u[elevated]
        center_depth = depth[ev, eu]
        center_height = heights[ev, eu]
        count = np.zeros(len(ev), np.uint8)
        for dy in range(3):
            for dx in range(3):
                neighbours = ev + dy, eu + dx
                count += (padded_candidates[neighbours]
                          & (abs(padded_depth[neighbours]-center_depth) <= .15)
                          & (abs(padded_height[neighbours]-center_height) <= .04))
        has_support = np.zeros(len(v), bool)
        has_support[elevated] = count >= 3
        col = np.floor((xyz[:,0]+2)/.05).astype(int)
        row = np.floor(xyz[:,2]/.05).astype(int)
        inside = elevated & (col>=0) & (col<80) & (row>=0) & (row<80)
        raw_obstacles = np.zeros((80,80), bool)
        raw_obstacles[row[inside],col[inside]] = True
        supported = inside & has_support
        confident_floor = floor_logits[359-2*v,639-2*u] > np.log(.95/.05)
        conflict = supported & confident_floor & (height < .07)
        if args.floor_conflict_filter:
            supported &= ~conflict
        spatial = np.zeros_like(raw_obstacles)
        spatial[row[supported],col[supported]] = True
        if args.stationary and args.general_every == 1:
            obstacle_history.append(spatial)
            if len(obstacle_history) > 3:
                obstacle_history.pop(0)
            confirmed = np.sum(obstacle_history, axis=0) >= 2
        else:
            confirmed = spatial
        projected_floor = cv2.remap(mask.astype(np.uint8), map_u, map_v,
                                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        grid = np.full((80, 80), -1, np.int8)
        grid[(projected_floor != 0) & ~raw_obstacles] = 0
        grid[confirmed] = 100
        mapped = perf_counter()
        objects, det_ms = detected.result()
        boxes_started = perf_counter()
        locations = []
        if objects:
            left, right = [cv2.resize(eye,(320,180),interpolation=cv2.INTER_AREA) for eye in (l,r)]
            for x1,y1,x2,y2,cls,conf in objects:
                # Erode the box to reduce the contribution of the background.
                mx, my = (x2-x1)*.2, (y2-y1)*.15
                xs = range(int((639-x2+mx)/2), int((639-x1-mx)/2)+1, 5)
                ys = range(int((359-y2+my)/2), int((359-y1-my)/2)+1, 5)
                points = measure(left,right,[(x,y) for y in ys for x in xs],c)
                if len(points)<8:
                    continue
                u_box,v_box,z_box = points.T
                median = np.median(z_box)
                cluster = abs(z_box-median)<=max(.05,.06*median)
                if cluster.sum()<8 or cluster.mean()<.65:
                    continue
                p320 = c['P1']*.25
                xyz_box = np.column_stack(((u_box-p320[0,2])*z_box/p320[0,0],
                                           (v_box-p320[1,2])*z_box/p320[1,1],z_box))
                x_m, _, z_m = np.median(xyz_box[cluster] @ geometry.to_body.T,axis=0)
                locations.append((CLASSES[cls],float(x_m),float(z_m)))
        ready = perf_counter()
        completion_times.append(ready)
        fps = ((len(completion_times)-1)/(completion_times[-1]-completion_times[0])
               if len(completion_times)>1 else 0)
        panel = None
        if preview:
            view=image.copy()
            blended = cv2.addWeighted(image, .45, overlay_tint, .55, 0)
            cv2.copyTo(blended, mask.astype(np.uint8), view)
            for x1,y1,x2,y2,cls,conf in objects:
                cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,255),2)
                cv2.putText(view,f'{CLASSES[cls]} {conf:.0%}',(x1,max(y1,16)),0,.5,(0,255,255),1)
            top=np.full((80,80,3),35,np.uint8)
            for val,bgr in [(0,(40,190,40)),(100,(30,30,220))]:
                top[grid==val]=bgr
            top = cv2.resize(top[::-1], (360,360), interpolation=cv2.INTER_NEAREST)
            located = 0
            for class_name,x_m,z_m in locations:
                if not (-2<=x_m<2 and 0<=z_m<4):
                    continue
                px, py = int((x_m+2)*90), 359-int(z_m*90)
                cv2.circle(top,(px,py),5,(255,255,0),2)
                label = f'{class_name} {z_m:.2f} m'
                cv2.putText(top,label,(min(max(px+7,0),218),max(py-7,15)),0,.48,(255,255,0),1)
                located += 1
            panel = np.hstack((view,top))
            panel = cv2.copyMakeBorder(panel,30,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(panel,f'{fps:.1f} FPS | core {(ready-start)*1000:.0f} ms | detections {len(objects)} | on map {located}',(8,21),0,.55,(255,255,255),1)
            ok, encoded=cv2.imencode('.jpg',panel)
            if not ok:
                raise RuntimeError('Preview encode failed')
            panel=encoded.tobytes()
        end=perf_counter()
        row=dict(decode_rectify_ms=(t-start)*1000,stereo_ms=(st-t)*1000,
                 segmentation_ms=(seg-st)*1000,map_ms=(mapped-seg)*1000,
                 detector_ms=det_ms,detector_wait_ms=(boxes_started-mapped)*1000,
                 box_depth_ms=(ready-boxes_started)*1000,localized=len(locations),
                 preview_ms=(end-ready)*1000,total_ms=(end-start)*1000,
                 depth_pct=float(np.isfinite(depth).mean()*100),objects=len(objects),
                 segmented_floor=int((grid==0).sum()),
                 obstacles=int((grid==100).sum()),
                 raw_obstacles=int(raw_obstacles.sum()),
                 floor_conflict_points=int(conflict.sum()),
                 spatial_obstacles=int(spatial.sum()),
                 unconfirmed_obstacles=int((raw_obstacles & ~confirmed).sum()))
        row['targets'] = [dict(label=label, x_m=x, z_m=z) for label,x,z in locations]
        return row,panel,grid

    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Event, Thread
    from time import sleep
    latest = None
    stop = Event()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/stop':
                self.send_error(404)
                return
            self.send_response(204)
            self.end_headers()
            stop.set()

        def do_GET(self):
            self.send_response(200)
            if self.path != '/stream':
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(b"""<body style="background:#111;color:white;font:16px sans-serif;margin:0"><p id="status">Press Q to stop the pipeline</p><img id="preview" width="100%" src="/stream"><script>document.addEventListener('keydown',async e=>{if(e.code!=='KeyQ'||e.repeat)return;const r=await fetch('/stop',{method:'POST'});if(r.ok){document.getElementById('preview').removeAttribute('src');document.getElementById('status').textContent='Pipeline stopped';}});</script></body>""")
                return
            self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            previous = None
            try:
                while not stop.is_set():
                    panel = latest
                    if panel is not None and panel is not previous:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(panel)).encode()+b'\r\n\r\n'+panel+b'\r\n')
                        previous = panel
                    sleep(.02)
            except (BrokenPipeError,ConnectionResetError):
                pass
    server = ThreadingHTTPServer(('0.0.0.0',8088),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    source = live_frames()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for _,_,payload in source:
                if stop.is_set():
                    break
                _,latest,_ = process(payload,True)
    finally:
        source.close()
        server.shutdown()
        server.server_close()
        net.close()


if __name__ == '__main__':
    main()
