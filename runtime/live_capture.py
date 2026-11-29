"""Latest-frame MJPEG capture with a bounded one-frame queue."""
import queue,threading,time,subprocess
import cv2

def live_frames():
    pending=queue.Queue(maxsize=1)
    stop=threading.Event()
    def capture():
        cap=cv2.VideoCapture(0,cv2.CAP_V4L2)
        try:
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(3,1280);cap.set(4,360);cap.set(5,30)
            cap.set(cv2.CAP_PROP_CONVERT_RGB,0)
            subprocess.run(['v4l2-ctl','-d','/dev/video0',
                '--set-ctrl=auto_exposure=1,exposure_time_absolute=2500,gain=95'],
                check=True,capture_output=True)
            for _ in range(20):
                ok,payload=cap.read()
                if not ok:raise RuntimeError('Camera warmup failed')
            seq=0
            while not stop.is_set():
                ok,payload=cap.read()
                if not ok:raise RuntimeError('Camera capture failed')
                item=(seq,time.monotonic(),payload.reshape(-1).copy())
                seq+=1
                try:pending.get_nowait()
                except queue.Empty:pass
                pending.put_nowait(item)
        except Exception as exc:
            try:pending.get_nowait()
            except queue.Empty:pass
            pending.put(exc)
        finally:
            cap.release()
    worker=threading.Thread(target=capture,daemon=True)
    worker.start()
    try:
        while True:
            item=pending.get(timeout=10)
            if isinstance(item,Exception):raise item
            yield item
    finally:
        stop.set()
        worker.join(timeout=5)
        if worker.is_alive():raise RuntimeError('Camera failed to stop')
