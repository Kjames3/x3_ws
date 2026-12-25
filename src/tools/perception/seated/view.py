#!/usr/bin/env python3
"""Full-screen progress page for train.py: python3 view.py OUT [--port 8791] [--no-window | --window-only]

Only reads OUT, only reachable from this laptop. Closing the window does not disturb the training.
"""
import argparse
import re
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def window(url):
    if c := shutil.which('google-chrome'):      # its own profile: otherwise a running Chrome ignores --start-fullscreen
        subprocess.Popen([c, f'--app={url}', '--start-fullscreen', '--no-first-run', '--no-default-browser-check',
                          f'--user-data-dir={Path.home()}/.cache/x3-train-view'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=lambda s: Path(s).resolve())
    ap.add_argument('--port', type=int, default=8791)
    ap.add_argument('--no-window', action='store_true')
    ap.add_argument('--window-only', action='store_true')
    a = ap.parse_args()
    url = f'http://localhost:{a.port}/'
    if a.window_only:
        return window(url)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            p = self.path.split('?')[0]
            try:
                if p == '/':
                    body, kind = Path(__file__).with_name('view.html').read_bytes(), 'text/html; charset=utf-8'
                elif p == '/state':
                    body, kind = (a.out / 'state.json').read_bytes(), 'application/json'
                elif m := re.fullmatch(r'/shots/(\w+\.jpg)', p):
                    body, kind = (a.out / 'shots' / m[1]).read_bytes(), 'image/jpeg'
                else:
                    return self.send_error(404)
            except OSError:
                return self.send_error(503)
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    print(url, flush=True)
    if not a.no_window:
        window(url)
    srv.serve_forever()


if __name__ == '__main__':
    main()
