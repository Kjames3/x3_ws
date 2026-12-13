from common import *
from ultralytics import YOLO
from c1_dataset import load_pair, rgb_on_depth_grid
D = ROOT/'artifacts/c3-captures-segpose/crossing-2.4m-r1'
rows = json.loads((D/'pair-index.json').read_text())
models = [('YOLO26n - detection', 'yolo26n.pt'), ('YOLO26n-seg - silhouettes', 'yolo26n-seg.pt'), ('YOLO26n-pose - skeleton', 'yolo26n-pose.pt')]
ms = [(n, YOLO(str(ROOT/'models'/w))) for n, w in models]
t0 = rows[0]['depth']['stamp_ns']; fps = round((len(rows)-1)/((rows[-1]['depth']['stamp_ns']-t0)/1e9))
enc = None
for i in range(len(rows)):
    arrays, row = load_pair(D, i)
    rgb, _ = rgb_on_depth_grid(arrays, row)
    tiles = []
    for n, m in ms:
        r = m.predict(rgb, conf=0.35, classes=[0], verbose=False)[0]
        tiles.append(title(cv2.resize(r.plot(), (640, int(640*rgb.shape[0]/rgb.shape[1])//2*2)), n, 0.6))
    img = np.hstack(tiles)
    if enc is None:
        enc = encoder(ROOT/'renders/04_oak_detect_vs_seg_vs_pose.mp4', img.shape[1], img.shape[0], fps)
        print(len(rows), 'pairs at', fps, 'fps', rgb.shape)
    enc.stdin.write(img.tobytes())
enc.stdin.close(); enc.wait()
