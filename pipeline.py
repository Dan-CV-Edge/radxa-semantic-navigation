"""Compare live RGB floor mapping and stereo on identical captured frames."""
import argparse
from datetime import datetime, timezone
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np
import onnxruntime as ort
from sparse_stereo import measure
from local_navigation import approach


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--live-seconds', type=float, default=0)
    parser.add_argument('--start-delay', type=float, default=0)
    parser.add_argument('--five-class-dir', type=Path)
    parser.add_argument('--target', choices=('chair',))
    parser.add_argument('--robot-radius', type=float, default=.20)
    parser.add_argument('--standoff', type=float, default=.55)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--parallel-floor', action='store_true')
    parser.add_argument('--opencv-threads', type=int, choices=(1,2,3,4,6), default=2)
    parser.add_argument('--floor-fallback-model', type=Path)
    parser.add_argument('--floor-width', type=int, choices=(160,192,224))
    parser.add_argument('--floor-threads', type=int, choices=(1,2,4), default=2)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--floor-no-spin', action='store_true')
    parser.add_argument('--reuse-floor', action='store_true', help='Reuse RGB floor for up to two frames in a stable scene')
    parser.add_argument('--general-width', type=int, choices=(192, 256, 320), default=320)
    parser.add_argument('--general-every', type=int, default=1,
                        help='General stereo interval, 0 disables it')
    conflict_modes = parser.add_mutually_exclusive_group()
    conflict_modes.add_argument('--floor-conflict-filter', action='store_true')
    conflict_modes.add_argument('--floor-interior-filter', action='store_true',
                                help='Mark disputed low obstacles inside the RGB floor as unknown')
    parser.add_argument('--stationary', action='store_true', help='Confirm obstacles in 2 of the last 3 frames')
    parser.add_argument('--stereo', choices=['full', 'corridor'], default='corridor')
    args = parser.parse_args()
    if args.repeats < 1 or (args.repeats != 1 and not args.input):
        parser.error('--repeats requires replay input and a positive count')
    if args.live_seconds < 0 or args.start_delay < 0 or (args.input and args.live_seconds):
        parser.error('Invalid live recording interval')
    if args.general_every < 0: parser.error("general-every must be nonnegative")
    if args.reuse_floor and not args.stationary:
        parser.error("--reuse-floor requires --stationary")
    sys.path.insert(0, str(args.base.resolve()))
    from cedar_runtime import Decoder
    from detection_preprocess import ReusablePreprocessor
    if args.target and args.five_class_dir is None:
        parser.error('--target chair requires --five-class-dir')
    if not 0 < args.robot_radius < args.standoff < 4:
        parser.error('Expected 0 < robot-radius < standoff < 4 m')
    if args.five_class_dir is not None:
        sys.path.insert(0, str(args.five_class_dir.resolve()))
        from detection_postprocess import detect, CLASSES
        from detector_cached_runtime import Network
        detector_model = args.five_class_dir / 'network_binary.nb'
    else:
        from human_live import detect, CLASSES
        from human_runtime import Network
        detector_model = args.base / 'human.nb'
    from live_capture import live_frames
    from stereo_candidates import Stereo
    from upright_geometry import Geometry

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(args.opencv_threads)
    c = dict(np.load(args.base / 'stereo_calibration.npz'))
    geometry = Geometry(c)
    stereo = Stereo(c, 'near96')
    if args.general_width != 320:
        if args.stereo != 'full':
            parser.error('general-width applies to full stereo only')
        stereo.width = args.general_width
        stereo.height = stereo.width * 9 // 16
        stereo.scale = stereo.width / 1280
        stereo.n = 16 * ((96 * stereo.width + 5119) // 5120)
        def matcher(minimum):
            return cv2.StereoSGBM_create(minimum, stereo.n, 9, 648, 2592,
                                         1, 31, 5, 0, 2, cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        stereo.left, stereo.right = matcher(0), matcher(-stereo.n)
    decoder = Decoder(1280, 360)
    prep = ReusablePreprocessor()
    net = Network(str(detector_model))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.floor_threads
    opts.inter_op_num_threads = 1
    if args.floor_no_spin:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = ort.InferenceSession(str(args.model), opts, providers=['CPUExecutionProvider'])
    inp = model.get_inputs()[0]
    _, _, h, w = inp.shape
    if args.floor_width is not None:
        target_width = args.floor_width
        target_height = {160: 96, 192: 112, 224: 128}[target_width]
        if (isinstance(w, int) and w != target_width) or (isinstance(h, int) and h != target_height):
            parser.error('floor-width requires a compatible model input')
        w, h = target_width, target_height
    if not isinstance(w, int) or not isinstance(h, int):
        parser.error('Specify --floor-width for a dynamic floor model')
    fallback = None
    if args.floor_fallback_model:
        fallback = ort.InferenceSession(str(args.floor_fallback_model), opts,
                                        providers=['CPUExecutionProvider'])
        fallback_input = fallback.get_inputs()[0]
        _, _, fallback_h, fallback_w = fallback_input.shape
        if not isinstance(fallback_h, int) or not isinstance(fallback_w, int):
            parser.error('Fallback model requires a fixed input shape')
    floor_threshold = np.log(.7/.3)


    yy, xx = np.indices((180, 320))
    overlay_tint = np.full((360,640,3), (30,210,30), dtype=np.uint8)
    floor_interior_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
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
    last_obstacles = None
    last_floor = None

    def floor_scores(image, session, input_name, width, height):
        rgb = cv2.cvtColor(cv2.resize(image,(width,height)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        rgb = (rgb-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        tensor = np.ascontiguousarray(rgb.transpose(2,0,1)[None])
        logits = session.run(None,{input_name:tensor})[0][0]
        return cv2.resize(logits[1]-logits[0],(640,360))

    def segment_floor(image):
        started = perf_counter()
        scores = floor_scores(image, model, inp.name, w, h)
        primary_fraction = float((scores > floor_threshold).mean())
        fallback_ms = 0.0
        tried = fallback is not None and primary_fraction < .05
        accepted = False
        if tried:
            fallback_start = perf_counter()
            alternative = floor_scores(image, fallback, fallback_input.name, fallback_w, fallback_h)
            # Weak secondary masks are left to the primary model.
            accepted = bool((alternative > floor_threshold).mean() >= .05)
            if accepted:
                scores = alternative
            fallback_ms = (perf_counter()-fallback_start)*1000
        return scores, (perf_counter()-started)*1000, tried, accepted, fallback_ms

    def process(payload, preview):
        nonlocal frame_index, last_obstacles, last_floor
        general_due = args.general_every > 0 and frame_index % args.general_every == 0
        frame_index += 1
        start = perf_counter()
        l, r, color = geometry.rectify(decoder.decode_nv21(payload))
        image = cv2.flip(color, -1)
        t = perf_counter()
        detected = pool.submit(infer, image)
        thumbnail = None
        reuse = False
        floor_age = 0
        if args.reuse_floor:
            thumbnail = cv2.resize(l, (160,90), interpolation=cv2.INTER_AREA)
            if last_floor is not None:
                floor_age = frame_index - last_floor[0]
                change = cv2.absdiff(thumbnail, last_floor[1])
                reuse = floor_age <= 2 and change.mean() < 2 and np.count_nonzero(change > 12) < 36
        floor_future = (pool.submit(segment_floor, image)
                        if args.parallel_floor and not reuse else None)
        if not general_due:
            depth = np.full((stereo.height,stereo.width), np.nan, np.float32)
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
        fallback_tried, fallback_accepted, fallback_ms = False, False, 0.0
        if reuse:
            floor_logits, floor_ms = last_floor[2], 0.0
        else:
            floor_logits, floor_ms, fallback_tried, fallback_accepted, fallback_ms = (floor_future.result() if floor_future is not None
                                      else segment_floor(image))
            floor_age = 0
            if args.reuse_floor:
                last_floor = (frame_index, thumbnail, floor_logits)
        mask = floor_logits > floor_threshold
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
        img_u = 639 - (u*640 // depth.shape[1])
        img_v = 359 - (v*360 // depth.shape[0])
        confident_floor = floor_logits[img_v,img_u] > np.log(.95/.05)
        conflict = supported & confident_floor & (height < .07)
        if args.floor_interior_filter:
            # Keep elevated returns at floor boundaries, where thin objects can appear.
            interior = cv2.erode((floor_logits > np.log(.9/.1)).astype(np.uint8),
                                 floor_interior_kernel)
            conflict = supported & (interior[img_v,img_u] != 0)
            # On a ray sloping down toward the floor, a noisy near return
            # can appear anywhere between the ground and camera height.
            conflict &= (height < geometry.height) & ((xyz @ geometry.floor_normal) < 0)
        if args.floor_conflict_filter or args.floor_interior_filter:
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
        obstacle_age = None
        if general_due:
            last_obstacles = (frame_index, raw_obstacles, confirmed)
            obstacle_age = 0
        elif args.stationary and last_obstacles is not None:
            last_index, raw_obstacles, confirmed = last_obstacles
            obstacle_age = frame_index - last_index
        projected_floor = cv2.remap(mask.astype(np.uint8), map_u, map_v,
                                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        grid = np.full((80, 80), -1, np.int8)
        grid[(projected_floor != 0) & ~raw_obstacles] = 0
        if args.general_every > 1 and obstacle_age is None:
            grid.fill(-1)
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
        plan = None
        if args.target:
            targets = [(x, z) for label, x, z in locations
                       if label == args.target and -2 <= x < 2 and 0 < z < 4]
            if not any(CLASSES[cls] == args.target for _,_,_,_,cls,_ in objects):
                plan = {'status': 'target_not_detected'}
            elif not targets:
                plan = {'status': 'target_depth_unavailable'}
            elif obstacle_age != 0:
                plan = {'status': 'waiting_for_fresh_obstacle_map'}
            else:
                target = min(targets, key=lambda point: np.hypot(*point))
                plan = approach(grid, target, args.robot_radius, args.standoff)
                plan['target_xz_m'] = target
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
            if plan is not None:
                path = plan.get('path_xz_m', [])
                if len(path) >= 2:
                    pixels = np.array([[(x+2)*90, 359-z*90] for x,z in path], dtype=np.int32)
                    cv2.polylines(top, [pixels], False, (255,255,255), 2)
                cv2.putText(top,plan['status'],(8,18),0,.45,(255,255,255),1)
            panel = np.hstack((view,top))
            panel = cv2.copyMakeBorder(panel,30,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(panel,f'{fps:.1f} FPS | core {(ready-start)*1000:.0f} ms | detections {len(objects)} | on map {located}',(8,21),0,.55,(255,255,255),1)
            ok, encoded=cv2.imencode('.jpg',panel)
            if not ok:
                raise RuntimeError('Preview encode failed')
            panel=encoded.tobytes()
        end=perf_counter()
        row=dict(decode_rectify_ms=(t-start)*1000,stereo_ms=(st-t)*1000,
                 segmentation_ms=floor_ms, floor_fallback_tried=fallback_tried,
                 floor_fallback_accepted=fallback_accepted, floor_fallback_ms=fallback_ms,
                 segmentation_wait_ms=(seg-st)*1000,
                 rgb_floor_pct=float(mask.mean()*100),map_ms=(mapped-seg)*1000,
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
        row['floor_age_frames'] = floor_age
        row['general_depth_updated'] = general_due
        row['obstacle_age_frames'] = obstacle_age
        row['plan'] = plan
        row['targets'] = [dict(label=label, x_m=x, z_m=z) for label,x,z in locations]
        return row,panel,grid

    timed_source = None
    capture_times = []
    capture_seqs = []
    recorded = []
    try:
        if args.live_seconds:
            timed_source = live_frames()
            frames = [next(timed_source)[2]]
        elif args.input:
            with np.load(args.input) as data:
                frames=[data[key] for key in data.files] * args.repeats
        else:
            source=live_frames()
            try:
                frames=[next(source)[2] for _ in range(10)]
            finally:
                source.close()
            np.savez(args.output/'input.npz',*frames)
        rows=[]
        grids=[]
        with ThreadPoolExecutor(max_workers=2 if args.parallel_floor else 1) as pool:
            process(frames[0],args.preview)
            obstacle_history.clear()
            frame_index = 0
            last_obstacles = None
            last_floor = None
            thermal_paths = list(Path('/sys/class/thermal').glob('thermal_zone*')) if args.profile else []
            def temperature():
                return {(zone/'type').read_text().strip(): int((zone/'temp').read_text())/1000
                        for zone in thermal_paths}
            thermal_start = temperature()
            if timed_source is not None and args.start_delay:
                from time import sleep
                for count in range(int(args.start_delay), 0, -1):
                    print(f'START IN {count}', flush=True)
                    sleep(1)
                print('RECORDING', flush=True)
            start_utc = datetime.now(timezone.utc).isoformat()
            cpu_started, wall_started = process_time(), perf_counter()
            if args.profile:
                print('MEASUREMENT_START', start_utc, flush=True)
            def samples():
                if timed_source is None:
                    yield from frames
                    return
                for seq, stamp, payload in timed_source:
                    if stamp < wall_started:
                        continue
                    if perf_counter() - wall_started >= args.live_seconds:
                        break
                    recorded.append(payload)
                    capture_times.append(stamp)
                    capture_seqs.append(seq)
                    yield payload

            for i,payload in enumerate(samples()):
                row,panel,grid=process(payload,args.preview)
                rows.append(row)
                if args.profile:
                    grids.append(grid.copy())
                if panel is not None:
                    (args.output/f'{i+1:02}.jpg').write_bytes(panel)
            wall_seconds = perf_counter()-wall_started
            end_utc = datetime.now(timezone.utc).isoformat()
            if args.profile:
                print('MEASUREMENT_END', end_utc, flush=True)
            cpu_seconds = process_time()-cpu_started
            thermal_end = temperature()
        if timed_source is not None:
            timed_source.close()
            timed_source = None
            np.savez(args.output/'input.npz', *recorded)
        np.save(args.output/'map.npy',grid)
        if args.profile:
            np.save(args.output/'maps.npy',np.stack(grids))
        metrics={key:float(np.median([row[key] for row in rows])) for key in rows[0] if key not in ('targets','obstacle_age_frames','plan')}
        summary=dict(stereo=args.stereo,preview=args.preview,stationary=args.stationary,floor_interior_filter=args.floor_interior_filter,frames=len(rows),
                     compute_fps=1000*len(rows)/sum(row['total_ms'] for row in rows),median=metrics,rows=rows)
        summary.update(parallel_floor=args.parallel_floor, floor_threads=args.floor_threads,
                       opencv_threads=args.opencv_threads, floor_input_wh=[w,h],
                       general_every=args.general_every, floor_no_spin=args.floor_no_spin, general_width=args.general_width, reuse_floor=args.reuse_floor,
                       model=str(args.model), fallback_model=str(args.floor_fallback_model) if fallback else None,
                       floor_dropouts=sum(r['rgb_floor_pct']<5 for r in rows),
                       fallback_attempts=sum(r['floor_fallback_tried'] for r in rows),
                       fallback_recoveries=sum(r['floor_fallback_accepted'] for r in rows),
                       floor_updates=sum(r['floor_age_frames']==0 for r in rows))
        if args.profile:
            summary.update(cpu_percent_one_core=100*cpu_seconds/wall_seconds,
                           wall_seconds=wall_seconds, wall_fps=len(rows)/wall_seconds,
                           measurement_start_utc=start_utc, measurement_end_utc=end_utc,
                           temperature_start_c=thermal_start, temperature_end_c=thermal_end)
        if capture_times:
            summary.update(live_seconds_requested=args.live_seconds,
                           camera_source_fps=(capture_seqs[-1]-capture_seqs[0]) /
                           (capture_times[-1]-capture_times[0]) if len(capture_times)>1 else None,
                           source_frames_skipped=capture_seqs[-1]-capture_seqs[0]+1-len(rows),
                           capture_seq=capture_seqs, capture_times_s=capture_times)
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))
    finally:
        if timed_source is not None:
            timed_source.close()
        net.close()


if __name__ == '__main__':
    main()
