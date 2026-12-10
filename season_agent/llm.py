"""Client for a local language model served by Ollama. Standard library only.

The model is asked for one small JSON object. Anything unreadable returns None,
and the caller then takes the deterministic path.
"""
import json
import re
import time
import urllib.request

SYSTEM = ("You plan nitrogen fertilizer for one crop field. A separate water model checks "
          "your plan with numbers, and a fixed rule makes the final choice inside set limits. "
          "Answer with one JSON object and nothing else.")


class OllamaClient(object):
    def __init__(self, url, model, timeout=600, token=None, keep_alive="10m"):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.token = token
        self.keep_alive = keep_alive
        self.last_stats = None

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = "Bearer " + self.token
        return h

    def available(self):
        try:
            req = urllib.request.Request(self.url + "/api/tags", headers=self._headers())
            with urllib.request.urlopen(req, timeout=5) as r:
                names = [m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])]
            return any(n == self.model or n.split(":")[0] == self.model for n in names)
        except Exception:
            return False

    def chat(self, messages):
        """Return (text, seconds, error). text is None on any failure."""
        body = json.dumps({
            "model": self.model, "messages": messages, "stream": False, "format": "json",
            "keep_alive": self.keep_alive, "options": {"temperature": 0, "seed": 7, "num_predict": 160, "num_ctx": 2048},
        }).encode("utf-8")
        req = urllib.request.Request(self.url + "/api/chat", data=body, headers=self._headers())
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            self.last_stats = {k: data.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count",
                                                        "prompt_eval_duration", "eval_count", "eval_duration")}
            return data.get("message", {}).get("content", ""), time.time() - t0, None
        except Exception as e:
            return None, time.time() - t0, "%s: %s" % (type(e).__name__, str(e)[:200])


def parse_fields(text, names):
    """Read the named numeric fields from the model's reply. None if unreadable."""
    if not text:
        return None
    obj = None
    try:
        obj = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                obj = None
    if not isinstance(obj, dict):
        return None
    out = {}
    for n in names:
        try:
            v = float(obj.get(n))
        except (TypeError, ValueError):
            return None
        if v != v or v in (float("inf"), float("-inf")):
            return None
        out[n] = v
    out["reason"] = str(obj.get("reason", ""))[:300]
    return out
