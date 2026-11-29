#!/usr/bin/env python3
"""Persistent VIPLite UINT8 camera inference; HTTP preview is independent."""
import argparse
import subprocess
import ctypes as ct
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['chair', 'door', 'person', 'stair', 'table']
ROOT = Path(__file__).resolve().parent

class Network:
    def __init__(self, path):
        self.lib = ct.CDLL(str(ROOT / 'libcamera_npu.so'))
        self.lib.npu_open.argtypes = [ct.c_char_p]
        self.lib.npu_open.restype = ct.c_void_p
        self.lib.npu_error.restype = ct.c_char_p
        self.lib.npu_close.argtypes = [ct.c_void_p]
        self.lib.npu_close.restype = None
        self.lib.npu_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        self.lib.npu_run.restype = ct.c_int
        self.context = self.lib.npu_open(str(path).encode())
        if not self.context:
            raise RuntimeError(self.lib.npu_error().decode())
        self.boxes = np.empty((4, 8400), np.float32)
        self.scores = np.empty((5, 8400), np.float32)

    def run(self, data):
        if data.dtype != np.uint8 or data.shape != (3, 640, 640) or not data.flags.c_contiguous:
            raise ValueError('Expected contiguous UINT8 RGB CHW 3x640x640')
        if self.lib.npu_run(self.context, data.ctypes.data,
                            self.boxes.ctypes.data, self.scores.ctypes.data):
            raise RuntimeError(self.lib.npu_error().decode())
        return self.boxes, self.scores

    def close(self):
        if self.context:
            self.lib.npu_close(self.context)
            self.context = None


def preprocess(eye):
    h, w = eye.shape[:2]
    ratio = min(640 / w, 640 / h)
    nw, nh = round(w * ratio), round(h * ratio)
    left, top = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(eye, (nw, nh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)), (ratio, left, top)


def detect(boxes, scores, transform, shape, threshold):
    conf = scores.max(axis=0)
    labels = scores.argmax(axis=0)
    ratio, left, top = transform
    h, w = shape[:2]
    result = []
    for cls in range(5):
        ids = np.flatnonzero((labels == cls) & (conf >= threshold))
        if not len(ids):
            continue
        b = boxes[:, ids].T
        rects = np.column_stack((b[:, 0] - b[:, 2]/2, b[:, 1] - b[:, 3]/2,
                                b[:, 2], b[:, 3]))
        keep = cv2.dnn.NMSBoxes(rects.tolist(), conf[ids].tolist(), threshold, .45)
        for k in np.asarray(keep, dtype=int).reshape(-1):
            x, y, bw, bh = rects[k]
            x1 = int(np.clip((x-left)/ratio, 0, w-1))
            y1 = int(np.clip((y-top)/ratio, 0, h-1))
            x2 = int(np.clip((x+bw-left)/ratio, 0, w-1))
            y2 = int(np.clip((y+bh-top)/ratio, 0, h-1))
            if x2 > x1 and y2 > y1:
                result.append((x1, y1, x2, y2, cls, float(conf[ids[k]])))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='n_uint8_kl', choices=['n_uint8_kl', 's_uint8_kl', 'm_uint8_kl'])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--eye', choices=['left', 'right'], default='left')
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--preview-fps', type=float, default=10)
    parser.add_argument('--tensor', help='Run one existing normalized RGB CHW text tensor, without camera')
    args = parser.parse_args()
    if args.preview_fps <= 0:
        parser.error('--preview-fps must be positive')
    cv2.setNumThreads(2)
    model = Path('/home/radxa/npu_batch') / args.model / 'network_binary.nb'
    network = Network(model)
    if args.tensor:
        try:
            x = np.loadtxt(args.tensor).reshape(3, 640, 640)
            data = np.clip(np.rint(x*255), 0, 255).astype(np.uint8)
            boxes, scores = network.run(np.ascontiguousarray(data))
            np.save(ROOT / 'check_boxes.npy', boxes)
            np.save(ROOT / 'check_scores.npy', scores)
            expected = Path('/home/radxa/npu_batch') / args.model
            for name, array, file in [('boxes', boxes, 'output_0.txt'), ('scores', scores, 'output_1.txt')]:
                p = expected / file
                if p.exists():
                    diff = np.abs(array - np.loadtxt(p).reshape(array.shape))
                    print(name, 'vs vpm_run: MAE=', diff.mean(), 'max=', diff.max())
            print('max confidence:', scores.max())
        finally:
            network.close()
        return

    stop = threading.Event()
    condition = threading.Condition()
    state = {'frame': None, 'view': None, 'jpeg': None, 'jpeg_seq': 0, 'error': None}

    def capture():
        proc = None
        log = None
        try:
            offset = 0 if args.eye == 'left' else 1280
            log = (ROOT / 'ffmpeg_capture.log').open('wb')
            command = [
                'ffmpeg', '-hide_banner', '-loglevel', 'warning', '-nostdin',
                '-f', 'v4l2', '-input_format', 'mjpeg',
                '-video_size', '2560x720', '-framerate', '30',
                '-threads', '2', '-i', f'/dev/video{args.device}',
                '-filter_threads', '1',
                '-vf', f'crop=1280:720:{offset}:0,scale=640:360',
                '-an', '-vsync', '0', '-pix_fmt', 'bgr24',
                '-threads', '1', '-f', 'rawvideo', 'pipe:1'
            ]
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
            with condition:
                state['decoder'] = proc
            sequence = 0
            length = 640 * 360 * 3
            while not stop.is_set():
                raw = bytearray(length)
                view = memoryview(raw)
                filled = 0
                while filled < length and not stop.is_set():
                    n = proc.stdout.readinto(view[filled:])
                    if not n:
                        raise RuntimeError('FFmpeg stopped; see ffmpeg_capture.log')
                    filled += n
                if filled != length or stop.is_set():
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(360, 640, 3)
                sequence += 1
                with condition:
                    state['frame'] = (sequence, time.monotonic(), frame)
                    condition.notify_all()
        except Exception as e:
            if not stop.is_set():
                with condition:
                    state['error'] = str(e)
                    stop.set()
                    condition.notify_all()
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
            if log is not None:
                log.close()

    def encode_preview():
        previous = -1
        while not stop.is_set():
            begin = time.monotonic()
            with condition:
                item = state['view']
            if item is not None and item[0] != previous:
                previous, eye, objects, caption = item
                image = eye.copy()
                for x1, y1, x2, y2, cls, confidence in objects:
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, f'{CLASSES[cls]} {confidence:.2f}', (x1, max(20, y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
                cv2.putText(image, caption, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
                image = cv2.resize(image, (960, 540))
                ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with condition:
                        state['jpeg'] = encoded.tobytes()
                        state['jpeg_seq'] += 1
                        condition.notify_all()
            stop.wait(max(0, 1/args.preview_fps - (time.monotonic()-begin)))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path == '/':
                    page = ('<!doctype html><meta charset="utf-8"><title>Radxa NPU</title>'
                            '<body style="background:#222;color:white;font-family:sans-serif">'
                            f'<h3>{args.model} | {args.eye} eye</h3>'
                            '<img src="/stream" style="max-width:100%"></body>').encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                elif self.path == '/stream':
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    previous = -1
                    while not stop.is_set():
                        with condition:
                            condition.wait_for(lambda: stop.is_set() or (
                                state['jpeg'] is not None and state['jpeg_seq'] != previous), timeout=1)
                            if stop.is_set():
                                break
                            data = state['jpeg']
                            sequence = state['jpeg_seq']
                        if data is None or sequence == previous:
                            continue
                        previous = sequence
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                         str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                        self.wfile.flush()
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *unused):
            pass

    server = None
    capture_thread = threading.Thread(target=capture, daemon=True)
    preview_thread = threading.Thread(target=encode_preview, daemon=True)
    times = deque(maxlen=60)
    previous = -1
    last_report = 0
    try:
        server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        capture_thread.start()
        preview_thread.start()
        print(f'Loaded {args.model} once. Open http://192.168.1.135:{args.port}; Ctrl+C to stop.', flush=True)
        while not stop.is_set():
            with condition:
                condition.wait_for(lambda: stop.is_set() or (
                    state['frame'] is not None and state['frame'][0] != previous), timeout=1)
                if stop.is_set():
                    break
                item = state['frame']
            if item is None or item[0] == previous:
                continue
            previous, captured, frame = item
            start = time.monotonic()
            eye = frame
            data, transform = preprocess(eye)
            prepared = time.monotonic()
            boxes, scores = network.run(data)
            inferred = time.monotonic()
            objects = detect(boxes, scores, transform, eye.shape, args.conf)
            done = time.monotonic()
            times.append(done)
            fps = (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0
            caption = f'{args.model} | infer {fps:.1f} FPS | VIP {(inferred-prepared)*1000:.1f} ms | age {(done-captured)*1000:.0f} ms'
            with condition:
                state['view'] = (previous, eye, objects, caption)
            if done-last_report >= 1:
                print(f'FPS={fps:.1f} prep={(prepared-start)*1000:.1f}ms VIP={(inferred-prepared)*1000:.1f}ms '
                      f'NMS={(done-inferred)*1000:.1f}ms age={(done-captured)*1000:.1f}ms '
                      f'objects={len(objects)} max_conf={scores.max():.3f}', flush=True)
                last_report = done
        if state['error']:
            raise RuntimeError(state['error'])
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        if server is not None:
            server.shutdown()
            server.server_close()
        with condition:
            decoder = state.get('decoder')
        if decoder is not None and decoder.poll() is None:
            decoder.terminate()
        if capture_thread.ident:
            capture_thread.join(timeout=5)
        if preview_thread.ident:
            preview_thread.join(timeout=5)
        network.close()
        if capture_thread.is_alive():
            print('Capture thread did not finish within timeout.', flush=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.')
