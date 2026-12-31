"""Serve AI Council on loopback with a same-origin bridge to the local API."""
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import json
import sys
import threading
import webbrowser

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"


class Frontend(BaseHTTPRequestHandler):
    def allowed(self):
        if self.headers.get("Host") != f"{HOST}:{PORT}":
            self.send_error(403)
            return False
        return True

    def reply(self, code, body=b"", mime="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # The user stopped waiting.

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/history":
            self.forward()
            return
        if self.path.split("?", 1)[0] not in ("/", "/index.html", "/debate"):
            self.reply(404)
            return
        self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_DELETE(self):
        if not self.allowed():
            return
        if self.headers.get("Origin") != URL or not re.fullmatch(r"/history/[0-9]+", self.path):
            self.reply(403)
            return
        self.forward()

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/debate":
            self.reply(404)
            return
        if self.headers.get("Origin") != URL:
            self.reply(403)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024:
                self.reply(413)
                return
            payload = json.loads(self.rfile.read(size))
            question = payload.get("conflict") if isinstance(payload, dict) else None
            if not isinstance(question, str) or not question.strip():
                self.reply(422)
                return
        except (ValueError, RecursionError):
            self.reply(400)
            return

        self.forward({k: payload[k] for k in ("conflict", "stepped", "checkpoint") if k in payload})

    def forward(self, payload=None):
        upstream = HTTPConnection(HOST, 8000, timeout=600)
        try:
            upstream.request(self.command, self.path, json.dumps(payload) if payload is not None else None,
                             {"Content-Type": "application/json",
                              "Accept": self.headers.get("Accept", "application/json")})
            response = upstream.getresponse()
            if response.status == 200 and response.headers.get_content_type() == "application/x-ndjson":
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    while chunk := response.read1(8192):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (OSError, HTTPException):
                    pass  # The browser detects a missing completion event.
                return
            if response.status in (200, 204):
                self.reply(response.status, response.read())
            else:
                self.reply(response.status if 400 <= response.status <= 599 else 502)
        except TimeoutError:
            self.reply(504)
        except (OSError, HTTPException):
            self.reply(502)
        finally:
            upstream.close()


if __name__ == "__main__":
    with ThreadingHTTPServer((HOST, PORT), Frontend) as server:
        print(f"AI Council is available at {URL}/")
        print("Start your API on 127.0.0.1:8000 separately. Press Ctrl+C to stop this window.")
        if "--open" in sys.argv:
            threading.Timer(0.25, webbrowser.open, args=(URL + "/",)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
