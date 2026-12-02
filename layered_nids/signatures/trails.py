"""Indicator evidence: known-bad indicators from a local indicator file (trails) and, optionally, events read from an external sensor program.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from layered_nids.common import pick_internal, Evidence


# ==== from signatures/trails.py
# Optional: use an EXTERNAL sensor program for what is hard or slow to recreate here, and read its event log as NIDS evidence.
#
# Why: a mature sensor has years of curated indicator data, filtering rules (popular-domain whitelist, minimum number of agreeing feeds),
# extra behaviour rules, TLS and user-agent fingerprints, and it reads packets about 10,000 times faster than Python can. We do not copy
# any of its code: it runs as a separate program (inside WSL2 on this machine, offline) and we only parse the text lines it writes.
#
# Event-log line:  "<time>" <sensor> <src_ip> <src_port> <dst_ip> <dst_port> <proto> <type> <trail> "<info>" <reference>
# e.g.  "2018-10-25 05:48:11.704154" s1 192.168.2.112 59290 61.188.37.216 8000 TCP IPORT 61.188.37.216:8000 "potential periodic beaconing (suspicious)" (heuristic)
#
# Scores are our choice (the sensor gives text only): an indicator hit scores 0.8 and counts as a signature; a behaviour finding scores 0.6
# and does not. When replaying a pcap the sensor writes the packet's own timestamps (read as UTC). Settings, if you use it:
#   NIDS_SENSOR_WSL_ROOT   folder of the sensor inside WSL2, e.g. /home/you/sensor     (it must contain bin/, its config file and a pcaps/ folder)
#   NIDS_SENSOR_SHARE      the same folder as seen from Windows, e.g. \\wsl.localhost\Ubuntu\home\you\sensor
#   NIDS_SENSOR_BIN        program name inside bin/ (default: the only file there)
#   NIDS_SENSOR_CONFIG     config file name inside that folder (default: sensor.conf)

INDICATOR_SCORE = 0.8
BEHAVIOUR_SCORE = 0.6

_LINE = re.compile(
    r'^"(?P<time>[^"]+)"\s+(?P<sensor>\S+)\s+(?P<src>\S+)\s+(?P<sport>\S+)\s+(?P<dst>\S+)\s+(?P<dport>\S+)\s+'
    r'(?P<proto>\S+)\s+(?P<type>\S+)\s+(?P<trail>\S+)\s+"(?P<info>[^"]*)"\s*(?P<ref>.*)$')


def parse_events(text: str) -> tuple[list[dict], int]:
    """Parse event-log text. Returns (events, number of non-blank lines that did not parse)."""
    events, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _LINE.match(line)
        if not m:
            bad += 1
            continue
        d = m.groupdict()
        try:
            d["ts"] = datetime.strptime(d["time"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            bad += 1
            continue
        events.append(d)
    return events, bad


def to_evidence(events: list[dict]) -> list[Evidence]:
    """One Evidence (layer 'rules') per event, about the internal end of the conversation; events with no internal host are skipped."""
    out = []
    for e in events:
        host = pick_internal(e["src"], e["dst"])
        if not host:
            continue
        behaviour = "(heuristic)" in e["ref"]
        out.append(Evidence("rules", host, e["ts"], BEHAVIOUR_SCORE if behaviour else INDICATOR_SCORE, f'{e["info"]} [{e["trail"]}]',
                            {"signature": not behaviour, "trail": e["trail"], "type": e["type"], "proto": e["proto"], "src": e["src"], "dst": e["dst"],
                             "dport": e["dport"], "source": "external sensor"}))
    return out


def configured() -> bool:
    return bool(os.environ.get("NIDS_SENSOR_WSL_ROOT") and os.environ.get("NIDS_SENSOR_SHARE"))


def run_external_sensor(pcap, timeout: int = 900) -> list[Evidence]:
    """Run the external sensor offline on a pcap and return its events as evidence. Raises RuntimeError if it is not set up or fails."""
    if not configured():
        raise RuntimeError("external sensor not configured: set NIDS_SENSOR_WSL_ROOT and NIDS_SENSOR_SHARE (see layered_nids/signatures/trails.py)")
    root, share = os.environ["NIDS_SENSOR_WSL_ROOT"].rstrip("/"), Path(os.environ["NIDS_SENSOR_SHARE"])
    conf = os.environ.get("NIDS_SENSOR_CONFIG", "sensor.conf")
    binary = os.environ.get("NIDS_SENSOR_BIN") or next(p.name for p in sorted((share / "bin").iterdir()) if p.is_file())
    pcap = Path(pcap)
    for sub in ("pcaps", "logs"):
        if not (share / sub).is_dir():             # (mkdir(exist_ok=True) fails on a network-share path even when the folder exists)
            (share / sub).mkdir()
    target = share / "pcaps" / pcap.name
    shutil.copyfile(pcap, target)                  # the Linux side cannot read Windows drives (they are not mounted)
    try:
        cmd = f"cd {root} && rm -f logs/*.log && ./bin/{binary} -c {root}/{conf} --offline -q -r {root}/pcaps/{pcap.name}"
        r = subprocess.run(["wsl", "-d", "Ubuntu", "--", "sh", "-c", cmd], capture_output=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"external sensor failed (exit {r.returncode}): {r.stderr.decode('utf-8', 'ignore')[:300]}")
        text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted((share / "logs").glob("*.log")) if p.name != "error.log")
    finally:
        target.unlink(missing_ok=True)             # keep no extra copy of the capture
    events, _ = parse_events(text)
    return to_evidence(events)


# ==== from signatures/trails.py
# NIDS indicator matching: known-bad addresses, address:port pairs, domains, URL paths and name patterns from a LOCAL indicator file.
#
# The indicator data is NOT part of this repository and is not redistributed: put the file in data/trails/ (git-ignored) yourself and
# respect the data's own terms (the community "trails" data is free for defending your own systems and for research and education; it must
# not be built into a product or service for third parties). File format: CSV lines `indicator,description,source`; lines starting with
# `#` are comments. Indicator kinds, told apart by their shape:
#
#   1.2.3.4 or 1.2.3.4/        an address                          (either end of a packet)
#   1.2.3.4:8080               an address and a destination port
#   example.bad                a domain (it also matches every sub-domain: a.b.example.bad)
#   /path/file.ext             a URL path (matched on the HTTP request path, without the query)
#   host.example/path          a host plus path
#   helplog[0-9]{3,4}\.tk      a regular expression (anything with brackets, parentheses, braces or a backslash)
#
# `Trails.match(packet)` returns the hits for ONE packet as [(indicator, kind)]; `describe` adds the descriptions. The matcher keeps only sets in memory
# (about 1.9 million indicators need roughly 400 MB); descriptions are looked up from the file lazily, only for indicators that hit.

_IP = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}/?$")
_IPPORT = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}:\d{1,5}$")
_REGEX_CHARS = set("[](){}\\^$|*+?")


def _clean_ip(s: str) -> str:
    return s.rstrip("/")


class Trails:
    def __init__(self):
        self.ips: set = set()
        self.ip_ports: set = set()
        self.domains: set = set()
        self.paths: set = set()           # '/dir/file.ext'
        self.host_paths: set = set()      # 'host/dir/file'
        self.regexes: list = []           # (compiled, source)
        self.path: Path | None = None
        self._info: dict = {}
        self.whitelist: set = set()       # popular domains whose matches are ignored (see load_whitelist)

    def __len__(self):
        return len(self.ips) + len(self.ip_ports) + len(self.domains) + len(self.paths) + len(self.host_paths) + len(self.regexes)

    @classmethod
    def load(cls, path) -> "Trails":
        t = cls()
        t.path = Path(path)
        with open(t.path, encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.reader(l for l in f if not l.startswith("#")):
                if row:
                    t._add(row[0].strip())
        return t

    @classmethod
    def from_entries(cls, entries) -> "Trails":
        t = cls()
        for e in entries:
            t._add(e)
        return t

    def load_whitelist(self, path) -> int:
        """Ignore indicator matches on these domains and all their sub-domains. One domain per line, '#' starts a comment; a CSV with the domain
        in the last column (rank,domain) also works. Returns how many domains are loaded."""
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                d = line.split("#", 1)[0].strip().split(",")[-1].strip().lower().strip(".")
                if d and "." in d and " " not in d:
                    self.whitelist.add(d)
        return len(self.whitelist)

    def _whitelisted(self, name: str) -> bool:
        parts = name.strip(".").lower().split(".")
        return any(".".join(parts[i:]) in self.whitelist for i in range(len(parts) - 1))

    def _add(self, s: str) -> None:
        if not s:
            return
        if _IP.match(s):
            self.ips.add(_clean_ip(s))
        elif _IPPORT.match(s):
            self.ip_ports.add(s)
        elif "/" not in s and any(c in _REGEX_CHARS for c in s):          # names with brackets, braces, parentheses...: patterns
            try:
                self.regexes.append((re.compile(s, re.IGNORECASE), s))
            except re.error:
                pass
        elif s.startswith("/"):
            self.paths.add(s.split("?", 1)[0].lower())
        elif "/" in s:
            self.host_paths.add(s.split("?", 1)[0].lower().rstrip("/"))
        else:
            self.domains.add(s.lower().strip("."))

    # ------------------------------------------------------------------------------------------------ matching
    def _domain_hit(self, name: str):
        name = name.strip(".").lower()
        parts = name.split(".")
        for i in range(len(parts) - 1):                 # a.b.c.d -> a.b.c.d, b.c.d, c.d (never the bare TLD)
            cand = ".".join(parts[i:])
            if cand in self.domains:
                return cand
        return None

    def match(self, p) -> list[tuple[str, str, str]]:
        """Hits for one Packet: [(indicator, kind)] with kind in ip, ip:port, domain, path, host+path, pattern."""
        hits = []
        for ip in (p.dst, p.src):
            if ip in self.ips:
                hits.append((ip, "ip"))
        if self.ip_ports and f"{p.dst}:{p.dport}" in self.ip_ports:
            hits.append((f"{p.dst}:{p.dport}", "ip:port"))
        names = []
        if p.qname:
            names.append(p.qname)
        if p.httpreq:
            parts = p.httpreq.split(" ", 2)
            host = parts[1].lower() if len(parts) > 1 else ""
            raw_path = parts[2] if len(parts) > 2 else ""
            path = urlsplit(raw_path).path.lower() if raw_path.startswith("/") else raw_path.split("?", 1)[0].lower()
            if host:
                names.append(host.split(":")[0])
            if path in self.paths:
                hits.append((path, "path"))
            hp = f"{host}{path}".rstrip("/")
            if hp in self.host_paths:
                hits.append((hp, "host+path"))
        if p.sni:
            names.append(p.sni)
        for n in names:
            if self.whitelist and self._whitelisted(n):
                continue
            d = self._domain_hit(n)
            if d:
                hits.append((d, "domain"))
            if self.regexes:
                for rx, src in self.regexes:
                    if rx.search(n):
                        hits.append((src, "pattern"))
                        break
        return hits

    def describe(self, indicators) -> dict:
        """Descriptions for the given indicators (one pass over the file; only called for the few that hit)."""
        want = {i for i in indicators if i not in self._info}
        if want and self.path:
            with open(self.path, encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.reader(l for l in f if not l.startswith("#")):
                    if row and len(row) > 1:
                        key = row[0].strip()
                        k = _clean_ip(key) if _IP.match(key) else key.lower().strip(".") if "/" not in key else key.split("?", 1)[0].lower().rstrip("/")
                        for cand in (k, key):
                            if cand in want:
                                self._info[cand] = row[1]
                                want.discard(cand)
                        if not want:
                            break
        return {i: self._info.get(i, "") for i in indicators}
