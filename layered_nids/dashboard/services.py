"""Dashboard services used by the server: sign-in and sessions, CSV upload, and the live-capture manager.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from layered_nids.common import ROOT


# ==== from dashboard/auth.py
# NIDS dashboard sign-in: PBKDF2 password hashes, random session tokens, throttling of failed attempts.
#
# Users live in local/users.json (never committed): {name: {"salt": hex, "iterations": n, "hash": hex}}. `create_user` makes a random
# password, stores only its hash, and writes the password itself to local/PASSWORD.txt for the owner to read once.

ITERATIONS = 240_000
SESSION_SECONDS = 8 * 3600
MAX_FAILS, LOCK_SECONDS = 5, 60


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> dict:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return {"salt": salt.hex(), "iterations": iterations, "hash": h.hex()}


def verify_password(password: str, record: dict) -> bool:
    h = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(record["salt"]), int(record["iterations"]))
    return hmac.compare_digest(h.hex(), record["hash"])


def create_user(users_file: Path, name: str, password_file: Path) -> None:
    users = json.loads(users_file.read_text()) if users_file.exists() else {}
    password = secrets.token_urlsafe(18)
    users[name] = hash_password(password)
    users_file.parent.mkdir(parents=True, exist_ok=True)
    users_file.write_text(json.dumps(users))
    password_file.write_text(f"user: {name}\npassword: {password}\n")


class Sessions:
    def __init__(self, users_file: Path):
        self.users_file = Path(users_file)
        self._s: dict = {}
        self._fails: dict = {}
        self._lock = threading.Lock()

    def _users(self) -> dict:
        return json.loads(self.users_file.read_text()) if self.users_file.exists() else {}

    def login(self, name: str, password: str, client: str):
        """Returns a session token or None. Unknown user and wrong password take the same time and give the same answer."""
        now = time.time()
        with self._lock:
            count, since = self._fails.get(client, (0, now))
            if count >= MAX_FAILS and now - since < LOCK_SECONDS:
                return None
        users = self._users()
        rec = users.get(name) or hash_password("x", b"\x00" * 16)      # dummy record: same work for unknown users
        ok = verify_password(password, rec) and name in users
        with self._lock:
            if not ok:
                count, since = self._fails.get(client, (0, now))
                self._fails[client] = (count + 1, since if count else now)
                return None
            self._fails.pop(client, None)
            token = secrets.token_urlsafe(32)
            self._s[token] = (name, now + SESSION_SECONDS)
            return token

    def user(self, token: str | None):
        if not token:
            return None
        with self._lock:
            rec = self._s.get(token)
            if rec and rec[1] > time.time():
                return rec[0]
            self._s.pop(token, None)
            return None

    def logout(self, token: str | None) -> None:
        with self._lock:
            self._s.pop(token, None)


# ==== from dashboard/csv_upload.py
# NIDS dashboard: CSV upload. Runs CSV mode (`python -m layered_nids.csvmode`) on an uploaded flow file in a separate process.
#
# Safety: the file is only READ as data, saved under a random name, deleted after analysis, size-capped, processed with a time limit.
# Downloads are limited to files made here (random 32-hex id plus fixed kind names). Flagged hosts also become dashboard events.

PROJECT = Path(__file__).resolve().parents[2]
MAX_BYTES = 100 * 1024 * 1024
TIMEOUT_S = 900
POLICIES = ("fpr_1pct", "fpr_3pct")
KINDS = {"scored": ".csv", "findings": ".findings.csv", "hosts": ".hosts.csv"}
_ID = re.compile(r"\A[0-9a-f]{32}\Z")


def _prune(directory: Path, max_age_s: float = 7 * 86400) -> None:
    now = time.time()
    for p in directory.glob("*"):
        try:
            if p.is_file() and now - p.stat().st_mtime > max_age_s:
                p.unlink()
        except OSError:
            pass


def _events(summary: dict, base: Path, now: float) -> list[dict]:
    out = []
    f = Path(str(base) + KINDS["findings"])
    if f.exists():
        with f.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    ts = float(r["window_start"])
                except (KeyError, ValueError):
                    ts = now
                ts = ts if ts > 631152000 else now                        # a clock before 1990 is not a date: use the upload time
                out.append({"layer": "rules", "host": r["host"], "ts": ts, "score": 0.7, "reason": f"{r['kind']}: {r['distinct']} distinct targets (target {r['target']})",
                            "detail": {"signature": False, "trail": r["kind"], "source": "csv upload"}})
    h = Path(str(base) + KINDS["hosts"])
    if h.exists():
        with h.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                out.append({"layer": "flows", "host": r["host"], "ts": now, "score": min(0.99, float(r["max_probability"])),
                            "reason": f"{summary['schema']} model flagged {r['flagged_flows']} of {r['flows']} flows", "detail": {"signature": False, "trail": "flow model", "source": "csv upload"}})
    return out


def handle_upload(raw: bytes, filename: str, policy: str, state_dir: Path, events_file: Path) -> dict:
    """Returns the summary dict or {"error": "..."}; never raises for bad input."""
    if policy not in POLICIES:
        return {"error": f"unknown policy '{policy}'"}
    if not raw:
        return {"error": "the file is empty"}
    if len(raw) > MAX_BYTES:
        return {"error": f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB; split it"}
    up = Path(state_dir) / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    _prune(up)
    uid = secrets.token_hex(16)
    src, out = up / f"{uid}.input", up / f"{uid}.csv"
    src.write_bytes(raw)
    env = dict(os.environ, LOKY_MAX_CPU_COUNT=os.environ.get("LOKY_MAX_CPU_COUNT", "12"), PYTHONUTF8="1")
    try:
        proc = subprocess.run([sys.executable, "-m", "layered_nids.csvmode", str(src), "--out", str(out), "--policy", policy],
                              cwd=str(PROJECT), env=env, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"error": f"processing took longer than {TIMEOUT_S // 60} minutes and was stopped"}
    finally:
        try:
            src.unlink()
        except OSError:
            pass
    sp = Path(str(out) + ".summary.json")
    if proc.returncode != 0 or not sp.exists():
        lines = (proc.stdout + proc.stderr).strip().splitlines()
        first = next((m for m in lines if m.startswith("error:")), lines[-1] if lines else "processing failed")
        return {"error": first.replace("error:", "").strip()[:400]}
    s = json.loads(sp.read_text(encoding="utf-8"))
    keep = ("schema", "policy", "rows", "flagged", "flagged_share", "severity", "row_status", "hosts_flagged", "findings", "flows_in_findings",
            "warnings", "caution", "seconds", "lines_skipped_malformed_or_unreadable")
    res = {k: s[k] for k in keep if k in s}
    res["id"] = uid
    res["filename"] = re.sub(r"[^A-Za-z0-9._-]", "_", filename or "upload.csv")[:80]
    res["downloads"] = [k for k, ext in KINDS.items() if Path(str(out)[:-4] + ext).exists()]
    ev = _events(s, out.with_suffix(""), time.time())
    if ev:
        events_file.parent.mkdir(parents=True, exist_ok=True)
        with events_file.open("a", encoding="utf-8", newline="\n") as f:
            for e in ev:
                f.write(json.dumps(e) + "\n")
    res["events_added"] = len(ev)
    return res


def result_file(state_dir: Path, uid: str, kind: str):
    if not _ID.match(uid or "") or kind not in KINDS:
        return None
    p = Path(state_dir) / "uploads" / f"{uid}{KINDS[kind]}"
    return (p, f"nids-{kind}-{uid[:8]}.csv") if p.is_file() else None


# ==== from dashboard/live_capture.py
# Live capture from the dashboard: a limited capture of THIS computer's traffic, analysed by the rules layer, shown under "Live captures".
#
# How it works (one capture at a time):
#   1. the dashboard starts layered_nids.pipeline.live in a separate process (Windows shows its own approval prompt: nothing is captured until
#      somebody clicks Yes; if nobody does, the job ends with a message after the time limit);
#   2. the saved pcap is read and the rules layer (signatures and heuristics) runs on it;
#   3. events and the alerts from signature hits are appended to local/live_events.jsonl and local/live_alerts.jsonl, marked source "live";
#   4. the pcap is deleted, also when something fails. Only the findings stay; "Clear live results" removes them.
# What it does NOT do: the packet anomaly model is not used (it needs about 70,000 clean packets of THIS network to learn, so a short capture
# cannot feed it), so there are no anomaly-based alerts; heuristic findings are events only. Nothing leaves the computer.
# Safety: hard limits below; on a network Windows calls Public (or when that is unknown) a capture needs an explicit acknowledgement,
# because other people's broadcast traffic can be on the wire; the dashboard itself is localhost-only and needs a signed-in session.

MAX_SECONDS = 120
MAX_PACKETS = 200_000
DEFAULT_SECONDS = 20
APPROVAL_WAIT_S = 180                         # extra time allowed for the Windows approval prompt
NET_NAMES = {0: "Public", 1: "Private", 2: "Domain"}


def network_profiles() -> list[dict]:
    """[{name, category}] of the connected networks as Windows reports them ('Public', 'Private', 'Domain'); [] when unknown or not Windows."""
    if sys.platform != "win32":
        return []
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              "Get-NetConnectionProfile | Select-Object Name,NetworkCategory | ConvertTo-Json -Compress"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        rows = json.loads(out) if out else []
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []
    rows = [rows] if isinstance(rows, dict) else rows
    res = []
    for r in rows:
        c = r.get("NetworkCategory")
        res.append({"name": str(r.get("Name", "?")), "category": NET_NAMES.get(c, str(c)) if isinstance(c, int) else str(c)})
    return res


def _capture_subprocess(path: Path, seconds: float, max_packets: int, test_request: bool = False) -> dict:
    cmd = [sys.executable, "-m", "layered_nids.pipeline.live", "--seconds", str(seconds), "--max-packets", str(max_packets), "--out", Path(path).name]
    if test_request:
        cmd.append("--test-request")
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + APPROVAL_WAIT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError("no capture finished in time: was the Windows approval prompt answered?") from None
    if r.returncode != 0:
        raise RuntimeError("the capture failed: was the Windows approval declined, or is Npcap missing?")
    m = re.search(r"captured ([\d,]+) packets in ([\d.]+) s", r.stdout)
    return {"packets": int(m.group(1).replace(",", "")) if m else 0, "seconds": float(m.group(2)) if m else float(seconds)}


def _analyse(path: Path) -> list:
    from layered_nids.packets import iter_packets
    from layered_nids.pipeline.rules_layer import rules_evidence
    return rules_evidence(list(iter_packets(path)))


def _signature_alerts(evidence: list, cooldown_s: float = 300.0) -> list[dict]:
    """A signature hit alerts directly, once per host and rule per cooldown (the same policy as pipeline/run.py fuse_policy)."""
    out, last = [], {}
    for e in sorted((e for e in evidence if e.layer == "rules" and e.detail.get("signature")), key=lambda e: e.ts):
        key = (e.host, e.detail.get("trail"))
        if e.ts - last.get(key, -1e300) >= cooldown_s:
            last[key] = e.ts
            out.append({"host": e.host, "ts": e.ts, "probability": float(e.score), "severity": "high", "layers": {"rules": 1.0}, "reasons": [e.reason],
                        "setup": "live_rules_signature_hits"})
    return out


class CaptureManager:
    def __init__(self, state: Path, capture=None, analyse=None, network=None):
        self.state = Path(state)
        self._capture, self._analyse, self._network = capture or _capture_subprocess, analyse or _analyse, network or network_profiles
        self._lock = threading.Lock()
        self._job: dict = {"state": "idle"}
        self._net_cache: tuple[float, list] = (0.0, [])
        self.alerts_file, self.events_file = self.state / "live_alerts.jsonl", self.state / "live_events.jsonl"
        self.history_file = self.state / "live_captures.jsonl"             # one line per finished capture, also when it found nothing

    # ------------------------------------------------------------------------------------------------ status
    def _profiles(self) -> list[dict]:
        t, cached = self._net_cache
        if time.time() - t > 20:
            cached = self._network()
            self._net_cache = (time.time(), cached)
        return cached

    def needs_acknowledgement(self) -> bool:
        p = self._profiles()
        return not p or any(x["category"] != "Private" for x in p)

    def status(self) -> dict:
        with self._lock:
            job = dict(self._job)
        return {"job": job, "networks": self._profiles(), "needs_acknowledgement": self.needs_acknowledgement(),
                "limits": {"max_seconds": MAX_SECONDS, "max_packets": MAX_PACKETS, "default_seconds": DEFAULT_SECONDS},
                "live_alerts": self._count(self.alerts_file), "live_events": self._count(self.events_file), "history": self._history()}

    def _history(self, last: int = 10) -> list[dict]:
        if not self.history_file.exists():
            return []
        rows = []
        for line in self.history_file.read_text(encoding="utf-8").splitlines()[-last:]:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return rows

    @staticmethod
    def _count(p: Path) -> int:
        return sum(1 for _ in p.open(encoding="utf-8")) if p.exists() else 0

    # ------------------------------------------------------------------------------------------------ actions
    def start(self, seconds, max_packets=None, acknowledged: bool = False, test_request: bool = False) -> dict:
        try:
            seconds = float(seconds)
            max_packets = int(max_packets if max_packets is not None else MAX_PACKETS)
        except (TypeError, ValueError):
            raise ValueError("seconds and max_packets must be numbers") from None
        if not (0 < seconds <= MAX_SECONDS):
            raise ValueError(f"seconds must be between 1 and {MAX_SECONDS}")
        if not (0 < max_packets <= MAX_PACKETS):
            raise ValueError(f"max_packets must be between 1 and {MAX_PACKETS:,}")
        if self.needs_acknowledgement() and not acknowledged:
            raise PermissionError("this network is not marked Private (or could not be checked): confirm that you may capture here")
        with self._lock:
            if self._job.get("state") in ("capturing", "analysing"):
                raise RuntimeError("a capture is already running")
            job = {"id": uuid.uuid4().hex[:12], "state": "capturing", "seconds": seconds, "started": time.time(), "test_request": bool(test_request), "message": "Waiting for the Windows approval, then capturing ..."}
            self._job = job
            snapshot = dict(job)                                         # taken before the worker can change it
        threading.Thread(target=self._run, args=(snapshot, max_packets), daemon=True).start()
        return snapshot

    def clear(self) -> dict:
        with self._lock:
            if self._job.get("state") in ("capturing", "analysing"):
                raise RuntimeError("a capture is running")
        removed = 0
        for p in (self.alerts_file, self.events_file, self.history_file):
            if p.exists():
                p.unlink()
                removed += 1
        return {"removed_files": removed}

    # ------------------------------------------------------------------------------------------------ worker
    def _set(self, **kw):
        with self._lock:
            self._job.update(kw)

    def _run(self, job: dict, max_packets: int) -> None:
        from layered_nids.pipeline.live import LIVE_DIR
        path = LIVE_DIR / f"dashboard_{job['id']}.pcap"
        try:
            info = self._capture(path, job["seconds"], max_packets, job["test_request"]) if job["test_request"] else self._capture(path, job["seconds"], max_packets)
            self._set(state="analysing", message=f"Captured {info['packets']:,} packets. Analysing ...", packets=info["packets"])
            ev = self._analyse(path)
            alerts = _signature_alerts(ev)
            self.state.mkdir(parents=True, exist_ok=True)
            with self.events_file.open("a", encoding="utf-8") as f:
                for e in sorted(ev, key=lambda e: e.ts):
                    d = e.to_dict()
                    d["detail"] = {**d["detail"], "source": "live", "capture": job["id"]}
                    f.write(json.dumps(d, default=float) + "\n")
            with self.alerts_file.open("a", encoding="utf-8") as f:
                for a in alerts:
                    f.write(json.dumps({**a, "source": "live", "capture": job["id"]}, default=float) + "\n")
            sig = sum(1 for e in ev if e.detail.get("signature"))
            with self.history_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": job["id"], "finished": time.time(), "packets": info["packets"], "seconds": info["seconds"], "events": len(ev), "alerts": len(alerts),
                                    "signature_hits": sig, "test_request": job["test_request"]}) + "\n")
            self._set(state="done", finished=time.time(), events=len(ev), alerts=len(alerts), signature_hits=sig, packets=info["packets"], captured_seconds=info["seconds"],
                      message="Done. The capture file was deleted; only the findings were kept.")
        except Exception as e:                                           # a message for the page, never a stack trace
            self._set(state="failed", finished=time.time(), message=str(e) if isinstance(e, (RuntimeError, ValueError, OSError)) else "the capture or analysis failed")
        finally:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
