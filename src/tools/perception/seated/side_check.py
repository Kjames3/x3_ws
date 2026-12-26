#!/usr/bin/env python3
"""Score the server's own side-camera detection path on the held-out photos (laptop).

    side_check.py MODEL [...] [--trt]      MODEL: a folder name under src/yolo_models/side, or yolo26n (what runs today)

Runs server_x3._side_detect and TRTDetector as they are. Without --trt the network itself runs in ONNX Runtime; with
--trt it needs NAME.engine built on this machine, pycuda and tensorrt.
"""
import argparse
import ast
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
SRC = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(SRC)]


def onnx_backend(path):
    """Stand-ins for pycuda and tensorrt that run an ONNX file on the CPU."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 8
    s = ort.InferenceSession(str(path), o, providers=['CPUExecutionProvider'])
    i, out, box = s.get_inputs()[0], s.get_outputs()[0], {}
    ctx = types.SimpleNamespace(push=lambda: None, pop=lambda: None, detach=lambda: None)
    cuda = types.SimpleNamespace(init=lambda: None, ctx_flags=types.SimpleNamespace(SCHED_BLOCKING_SYNC=4),
                                 Device=lambda n: types.SimpleNamespace(make_context=lambda flags=0: ctx), mem_alloc=lambda n: 1,
                                 Stream=lambda: types.SimpleNamespace(handle=1, synchronize=lambda: None),
                                 memcpy_htod_async=lambda d, x, st: box.update(x=x),
                                 memcpy_dtoh_async=lambda h, d, st: np.copyto(h, s.run(None, {i.name: box['x']})[0]))
    eng = types.SimpleNamespace(create_execution_context=lambda: types.SimpleNamespace(set_tensor_address=lambda *a: None, execute_async_v3=lambda **k: None),
                                get_tensor_name=lambda n: (i.name, out.name)[n], get_tensor_shape=lambda n: i.shape if n == i.name else out.shape)
    Logger = lambda *a: None
    Logger.WARNING = 1
    sys.modules['pycuda'] = types.SimpleNamespace(driver=cuda)
    sys.modules['pycuda.driver'] = cuda
    sys.modules['tensorrt'] = types.SimpleNamespace(Logger=Logger, Runtime=lambda l: types.SimpleNamespace(deserialize_cuda_engine=lambda b: eng))


def server_functions(names, **ns):
    """These functions out of server_x3.py, without starting the server."""
    tree = ast.parse((SRC / 'server_x3.py').read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), 'server_x3.py', 'exec'), ns)
    return ns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='+')
    ap.add_argument('--trt', action='store_true')
    ap.add_argument('--fast', action='store_true', help='X3_TRT_FAST=1')
    ap.add_argument('--conf', type=float)
    ap.add_argument('--letterbox', action='store_true', help='pad yolo26n instead of stretching (not what the server does today)')
    ap.add_argument('--out')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    os.environ['X3_TRT_FAST'] = '1' if a.fast else '0'
    from common import Tests
    T, res = Tests(), {}
    base = SRC / 'yolo_models/default/yolo26n.pt'
    for m in a.models:
        stock = m == 'yolo26n'
        onnx = base.with_suffix('.onnx') if stock else SRC / f'yolo_models/side/{m}/{m}.onnx'
        if not a.trt:
            onnx_backend(onnx)
        os.environ['X3_SIDE_MODEL'] = '' if stock else m
        ns = server_functions({'_load_side_pose_detector', '_load_side_detector', '_side_detect'}, os=os, cv2=cv2, YOLO_MODEL=str(base),
                              SIDE_PERSON_CONF=.4, logger=logging.getLogger('side'))
        if not a.trt:                                       # the loader looks for .engine; the stand-in never reads it
            real = open
            import builtins
            builtins.open = lambda p, *k, **q: real(os.devnull, 'rb') if str(p).endswith('.engine') else real(p, *k, **q)
            exists = os.path.exists
            os.path.exists = lambda p: True if str(p).endswith('.engine') else exists(p)
        try:
            det = ns['_load_side_detector']()
        finally:
            if not a.trt:
                builtins.open, os.path.exists = real, exists
        assert det is not None and det.pose is not stock, 'wrong detector loaded'
        if a.conf:
            det.person_conf = a.conf
        det.letterbox = det.letterbox or a.letterbox
        ms = []

        def run(net, im, imgsz=None):
            t = time.perf_counter()
            b = ns['_side_detect'](det, im)
            ms.append(1e3 * (time.perf_counter() - t))
            return np.array([q[:4] for q in b], float).reshape(-1, 4)
        T.run = run
        res[m] = T.score(None) | {'ms_median': round(float(np.median(ms)), 1), 'boxes': [np.round(run(None, im), 1).tolist() for im, _ in T.desk + T.empty]}
        det.cleanup()
        c = res[m]['Cafeteria_3']
        print(f"{m:26s} Cafeteria_3 seated near {c['sit_near']} far {c['sit_far']}, standing near {c['stand_near']} far {c['stand_far']}, extra {c['extra_per_100']} | desk {res[m]['desk_cam']} | "
              f"empty {res[m]['empty_per_100']} per 100 | walker {res[m].get('walker')} | {res[m]['ms_median']} ms", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))


if __name__ == '__main__':
    main()
