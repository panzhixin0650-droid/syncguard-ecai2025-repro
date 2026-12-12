"""SyncGuard Mastering Studio HTTP server (live PyTorch API + static UI)."""
import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import traceback
from urllib.parse import urlparse

FRONTEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONTEND_DIR.parent
sys.path.insert(0, str(FRONTEND_DIR))

from engine import SyncGuardEngine, load_metrics_bundle, SAMPLES_DIR

STATIC_DIR = FRONTEND_DIR
ENGINE = None
METRICS_CACHE = None


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[SyncGuardStudio] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, max_bytes=25 * 1024 * 1024):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > max_bytes:
            raise ValueError(f"Invalid payload size: {length}")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/health":
                return self._send_json(ENGINE.health())
            if path == "/api/metrics":
                return self._send_json(METRICS_CACHE)
            if path == "/api/samples":
                manifest = SAMPLES_DIR / "manifest.json"
                data = json.loads(manifest.read_text()) if manifest.exists() else []
                return self._send_json({"samples": data})
            return self._serve_static(path)
        except Exception as exc:
            traceback.print_exc()
            return self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/embed":
                return self._send_json(ENGINE.embed(body))
            if path == "/api/attack-extract":
                return self._send_json(ENGINE.attack_extract(body))
            if path == "/api/attack-sweep":
                return self._send_json(ENGINE.attack_sweep(body))
            if path == "/api/localize":
                return self._send_json(ENGINE.localize(body))
            return self._send_json({"error": f"Unknown API endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            return self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _serve_static(self, raw_path: str):
        rel = "index.html" if raw_path in ("/", "") else raw_path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)


def main():
    global ENGINE, METRICS_CACHE, STATIC_DIR
    ap = argparse.ArgumentParser(description="SyncGuard Mastering Studio Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8032)
    ap.add_argument("--ui-dir", default=str(FRONTEND_DIR), help="Static UI directory to serve")
    args = ap.parse_args()
    STATIC_DIR = Path(args.ui_dir).resolve()
    ENGINE = SyncGuardEngine()
    METRICS_CACHE = load_metrics_bundle()
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"SyncGuard Studio live at http://{args.host}:{args.port}/ (ui={STATIC_DIR.name}, ckpt={ENGINE.ckpt_sha256[:12]})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
