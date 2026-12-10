"""Small token-checked gateway in front of a local Ollama server (server side).

Ollama itself stays on 127.0.0.1 and is never exposed. This gateway listens on
the local network and forwards only two calls, each with a bearer token:
  GET  /api/tags   list models (so the agent can check that the model is there)
  POST /api/chat   one chat request, for an allowed model only
Everything else is refused, so nobody on the network can pull or delete models.

Usage:  python3 llm_gateway.py TOKEN_FILE PORT ALLOWED_MODEL [ALLOWED_MODEL ...]
"""
import hmac
import json
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

UPSTREAM = "http://127.0.0.1:11434"
MAX_BODY = 64 * 1024
if len(sys.argv) < 4:
    sys.exit("usage: python3 llm_gateway.py TOKEN_FILE PORT ALLOWED_MODEL [ALLOWED_MODEL ...]")
TOKEN = open(sys.argv[1]).read().strip()
PORT = int(sys.argv[2])
ALLOWED = set(sys.argv[3:])


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        got = self.headers.get("Authorization", "")
        return hmac.compare_digest(got, "Bearer " + TOKEN)

    def do_GET(self):
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path != "/api/tags":
            return self._send(404, {"error": "not allowed"})
        try:
            with urllib.request.urlopen(UPSTREAM + "/api/tags", timeout=10) as r:
                tags = json.loads(r.read().decode("utf-8"))
            tags["models"] = [m for m in tags.get("models", []) if m.get("name") in ALLOWED]
            self._send(200, tags)
        except Exception as e:
            self._send(502, {"error": "model server not reachable: %s" % type(e).__name__})

    def do_POST(self):
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path != "/api/chat":
            return self._send(404, {"error": "not allowed"})
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {"error": "request too large"})
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return self._send(400, {"error": "bad json"})
        if req.get("model") not in ALLOWED:
            return self._send(403, {"error": "model not allowed"})
        req["stream"] = False
        try:
            up = urllib.request.Request(UPSTREAM + "/api/chat", data=json.dumps(req).encode("utf-8"),
                                        headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(up, timeout=300) as r:
                self._send(200, r.read())
        except Exception as e:
            self._send(502, {"error": "model server error: %s" % type(e).__name__})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    Server(("0.0.0.0", PORT), Handler).serve_forever()
