#!/usr/bin/env python3
"""Progress page for tune_nav.py: python3 tune_view.py OUT_DIR [--port 8790] [--no-window]

Only reads OUT_DIR, only reachable from this laptop. Closing it does not disturb the tuning.
"""
import argparse
import json
import re
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

PAGE = Path(__file__).with_name('tune_view.html')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=lambda s: Path(s).resolve())
    ap.add_argument('--port', type=int, default=8790)
    ap.add_argument('--no-window', action='store_true')
    a = ap.parse_args()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            p, kind = self.path.split('?')[0], 'application/json'
            try:
                if p == '/':
                    body, kind = PAGE.read_bytes(), 'text/html; charset=utf-8'
                elif p == '/state':
                    s = json.loads((a.out / 'state.json').read_text())
                    s['live'] = {d: json.loads(f.read_text()) for d in s['running'] if (f := a.out / f'live_{d}.json').exists()}
                    body = json.dumps(s).encode()
                elif m := re.fullmatch(r'/map/(\w+)\.png', p):
                    y = a.out / 'layouts' / m[1] / 'map.yaml'
                    if m[1] == 'floor':         # the tour: the map without doorways
                        y = Path(json.loads((a.out / 'state.json').read_text())['map'])
                    im = cv2.imread(str(y.parent / re.search(r'image:\s*(\S+)', y.read_text())[1]), cv2.IMREAD_GRAYSCALE)
                    body, kind = cv2.imencode('.png', im)[1].tobytes(), 'image/png'
                else:
                    return self.send_error(404)
            except (OSError, ValueError):
                return self.send_error(503)
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    url = f'http://localhost:{a.port}/'
    print(url, flush=True)
    if not a.no_window and (c := shutil.which('google-chrome')):
        subprocess.Popen([c, f'--app={url}', '--window-size=1180,980'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
