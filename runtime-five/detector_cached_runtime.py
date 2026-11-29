import ctypes as ct
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent

class Network:
    def __init__(self, path):
        self.lib = ct.CDLL(str(ROOT / 'libcamera_cached.so'))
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
