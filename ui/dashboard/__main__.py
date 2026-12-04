"""Serve the built dashboard offline.

    python -m ui.dashboard                    # http://127.0.0.1:8080
    python -m ui.dashboard --port 9000 --proof-dir path/to/proof

Static files only. The page opens its own read-only WebSocket to the policy
server, so this process can never block or slow the Policy Server.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler + HTTP Range (needed so <video> can seek) + /proof/ mount."""

    proof_dir: Path = HERE / "proof"

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/proof/") and self.proof_dir.is_dir():
            rel = os.path.normpath(clean[len("/proof/") :]).lstrip("/\\")
            if not rel.startswith(".."):
                return str(self.proof_dir / rel)
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        p = self.path.split("?", 1)[0]
        # built files are content-hashed or static art: cache them. HTML and proof data stay fresh.
        static = p.startswith("/assets/") and not p.startswith("/proof/")
        self.send_header("Cache-Control", "public, max-age=86400" if static else "no-store")
        super().end_headers()

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
        size = os.path.getsize(path)
        if not m or (m.group(1) == "" and m.group(2) == ""):
            return super().send_head()
        if m.group(1) == "":
            start, end = max(0, size - int(m.group(2))), size - 1
        else:
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_error(416, "Range Not Satisfiable")
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._range_left = end - start + 1
        return f

    def copyfile(self, source, outputfile) -> None:
        left = getattr(self, "_range_left", None)
        if left is None:
            return super().copyfile(source, outputfile)
        self._range_left = None
        while left > 0:
            chunk = source.read(min(65536, left))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)

    def log_message(self, fmt: str, *args) -> None:  # keep the supervisor's log quiet
        pass


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):  # browser navigated away mid-transfer
            return
        super().handle_error(request, client_address)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve the offline Live Battle Dashboard.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--dist", type=Path, default=HERE / "dist")
    ap.add_argument("--proof-dir", type=Path, default=HERE / "proof")
    args = ap.parse_args(argv)
    if not (args.dist / "index.html").is_file():
        print(f"[dashboard] {args.dist}/index.html missing. Build once:  cd ui/dashboard && npm install && npm run build", file=sys.stderr)
        return 2
    Handler.proof_dir = args.proof_dir
    handler = functools.partial(Handler, directory=str(args.dist))
    with Server((args.host, args.port), handler) as srv:
        print(f"[dashboard] http://{args.host}:{args.port}  (ws feed: ws://127.0.0.1:8765, override with ?ws=)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
