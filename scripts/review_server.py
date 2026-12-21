"""Serve web/ on this machine only, and save review verdicts.

    python3 scripts/review_server.py [port]     then open /review.html

Verdicts are appended to data/review/verdicts.jsonl.
"""

import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "review" / "verdicts.jsonl"
LIMIT = 2_000_000
lock = Lock()


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        # Only this page may write: another site cannot send JSON here unasked.
        own = self.headers.get("Origin") == f"http://{self.headers.get('Host')}"
        if self.path != "/verdict" or not own or not 0 < size <= LIMIT:
            return self.send_error(400)
        if self.headers.get("Content-Type") != "application/json":
            return self.send_error(400)
        try:
            entry = json.loads(self.rfile.read(size))
        except ValueError:
            return self.send_error(400)
        with lock:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with OUT.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8124
    handler = partial(Handler, directory=str(ROOT / "web"))
    print(f"http://localhost:{port}/review.html")
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
