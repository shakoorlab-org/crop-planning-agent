"""Tamper-evident decision log and the bounded lessons memory.

The log is a JSON-lines file in which every record carries the hash of the
record before it, so an edited or removed record breaks the chain.

Lessons change only the text shown to the language model in later proposals.
They cannot change the water model, the limits, or the scoring rule.
"""
import hashlib
import json
import os
import time


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class DecisionLog(object):
    def __init__(self, path):
        self.path = path

    def records(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def append(self, record):
        recs = self.records()
        prev = recs[-1]["hash"] if recs else "0" * 64
        body = dict(record)
        body["seq"] = len(recs) + 1
        body["logged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        body["prev_hash"] = prev
        body["hash"] = hashlib.sha256((prev + _canon(body)).encode("utf-8")).hexdigest()
        with open(self.path, "a") as f:
            f.write(_canon(body) + "\n")
        return body

    def verify(self):
        """Return (ok, number_of_records, first_bad_seq)."""
        prev = "0" * 64
        recs = self.records()
        for r in recs:
            body = dict(r)
            claimed = body.pop("hash", None)
            if body.get("prev_hash") != prev:
                return False, len(recs), r.get("seq")
            if hashlib.sha256((prev + _canon(body)).encode("utf-8")).hexdigest() != claimed:
                return False, len(recs), r.get("seq")
            prev = claimed
        return True, len(recs), None


class Lessons(object):
    """Short principles the language model may read. Evidence-triggered updates only."""

    MIN_CASES = 3        # a pattern must recur this often before a lesson is written
    MIN_SHIFT_LB = 10.0  # and move the plan by at least this much nitrogen
    MAX_ACTIVE = 3       # lessons shown per decision

    def __init__(self, path):
        self.path = path
        self.items = []
        if os.path.exists(path):
            with open(path) as f:
                self.items = json.load(f)

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.items, f, indent=1, sort_keys=True)

    def for_context(self, crop, wclass, stage):
        hits = [x for x in self.items if x["active"] and x["context"] == {"crop": crop, "water_class": wclass, "stage": stage}]
        return [x["text"] for x in hits[:self.MAX_ACTIVE]]

    def learn(self, records):
        """Scan the decision log and write or refresh lessons. Returns what changed."""
        groups = {}
        for r in records:
            if r.get("kind") != "decision" or not r.get("proposals"):
                continue
            key = (r["state"]["crop"], r["state"]["water_class"], r["stage"])
            first = r["proposals"][0]["n_total_lb_ac"]
            groups.setdefault(key, []).append(first - r["final"]["n_total_lb_ac"])
        changed = []
        for (crop, wclass, stage), deltas in groups.items():
            recent = deltas[-5:]
            over = [d for d in recent if d >= self.MIN_SHIFT_LB]
            under = [d for d in recent if d <= -self.MIN_SHIFT_LB]
            side = over if len(over) >= self.MIN_CASES else (under if len(under) >= self.MIN_CASES else None)
            ctx = {"crop": crop, "water_class": wclass, "stage": stage}
            old = [x for x in self.items if x["context"] == ctx]
            if side is None:
                continue
            med = sorted(abs(d) for d in side)[len(side) // 2]
            word = "above" if side is over else "below"
            fix = "lower" if side is over else "higher"
            text = ("For %s with %s soil water at the %s decision, first proposals ran about %d lb/ac %s "
                    "the checked plan in %d of the last %d cases. Start %s." % (
                        crop, wclass, stage, round(med), word, len(side), len(recent), fix))
            item = {"id": "L-%s-%s-%s" % (crop, wclass, stage), "context": ctx, "text": text, "active": True,
                    "evidence": {"cases": len(side), "window": len(recent), "median_shift_lb_ac": med},
                    "version": (old[0]["version"] + 1) if old else 1}
            if old and old[0]["text"] == text:
                continue
            self.items = [x for x in self.items if x["context"] != ctx] + [item]
            changed.append(item)
        if changed:
            self.save()
        return changed
