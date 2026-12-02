"""NIDS signature and heuristic layer (layer name "rules" in the evidence schema). Own implementation, no machine learning.

    from layered_nids.signatures import scan
    evidence = scan(packets)                 # list of common.schema.Evidence, sorted by time

Every Evidence carries detail["signature"]: True for a pattern or blocklist hit (a known-bad indicator), False for a behaviour
heuristic (counts or regularity, which can fire on odd but harmless traffic); and detail["trail"], the key of the rule that fired.

(This file holds: patterns, heuristics, signatures.)
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import unquote_plus

import numpy as np

from layered_nids.anomaly.model import entropy
from layered_nids.common import pick_internal, valid_internal, Evidence


# ==== from signatures/patterns.py
# NIDS web-attack signatures: patterns matched against the HTTP request line (method, host, path) of a packet.
#
# Each signature is (name, severity, regular expression). The request path is percent-decoded twice and lower-cased before
# matching, so `%2e%2e%2f` and `%252e%252e%252f` are caught as well as `../`. Severity is the evidence score a hit gets.
#
# These are plain, auditable patterns written for this project from the well-known shapes of the attacks. They only see the
# request line of a plain HTTP request (no encrypted traffic, no request bodies, no headers), so they miss many attacks;
# a hit means "this request looks like X", not "the attack succeeded".

SIGNATURES = (
    ("directory traversal", 0.85, r"(?:\.\./|\.\.\\|\.\.%2f|%2e%2e)"),
    ("sensitive file access", 0.85, r"(?:/etc/(?:passwd|shadow|hosts)|/proc/self/|boot\.ini|win\.ini|\.ssh/id_rsa|\.aws/credentials)"),
    ("sql injection", 0.85, r"(?:union\s+(?:all\s+)?select|\bor\s+1\s*=\s*1|'\s*or\s*'1'\s*=\s*'1|information_schema|sleep\s*\(\s*\d|benchmark\s*\(|;\s*drop\s+table|xp_cmdshell)"),
    ("cross-site scripting", 0.80, r"(?:<\s*script|javascript:|onerror\s*=|onload\s*=|<\s*img[^>]+src\s*=)"),
    ("command injection", 0.90, r"(?:;\s*(?:cat|ls|id|wget|curl|nc|bash|sh)\b|\|\s*(?:cat|ls|id|wget|curl|nc|bash|sh)\b|`[^`]+`|\$\([^)]+\)|&&\s*(?:cat|wget|curl))"),
    ("remote file inclusion", 0.85, r"(?:=\s*(?:https?|ftp)://|php://(?:input|filter)|data://text|expect://)"),
    ("shellshock", 0.95, r"\(\)\s*\{\s*[:;]"),
    ("web shell or admin probe", 0.75, r"(?:/(?:cmd|shell|c99|r57|webshell)\.(?:php|asp|aspx|jsp)|/wp-admin/setup-config|/phpmyadmin|/manager/html|/\.env\b|/\.git/|wp-config\.php)"),
    ("log4j lookup", 0.95, r"\$\{\s*(?:jndi|env|sys|lower|upper)\s*:"),
    ("router/IoT exploit path", 0.85, r"(?:/cgi-bin/.*(?:\.\./|;|\|)|/boaform/|/setup\.cgi|/goform/|/hnap1|/gponform/|/tmUnblock\.cgi|/shell\?|/ctrlt/deviceupgrade)"),
)
_COMPILED = [(n, s, re.compile(rx, re.IGNORECASE)) for n, s, rx in SIGNATURES]


def decode(path: str) -> str:
    """Percent-decode twice (attackers double-encode to slip past simple filters) and lower-case."""
    return unquote_plus(unquote_plus(path)).lower()


def match_request(httpreq: str) -> list[tuple[str, float]]:
    """Signatures matched by one request line "METHOD host path". Returns [(name, severity)]; empty if none."""
    if not httpreq:
        return []
    parts = httpreq.split(" ", 2)
    path = decode(parts[2] if len(parts) > 2 else parts[-1])
    return [(n, s) for n, s, rx in _COMPILED if rx.search(path)]


# ==== from signatures/heuristics.py
# NIDS behaviour heuristics: counting rules over time windows and a regularity test. No machine learning here; this layer is
# the transparent baseline the ML layers are compared with.
#
#   scan          one host contacts many different (destination, port) pairs in a window          (horizontal or vertical scan)
#   syn_flood     one host sends very many TCP SYN-without-ACK packets to ONE destination
#   udp_flood     one host sends very many UDP packets to ONE destination
#   arp_flood     one host sends very many ARP packets
#   icmp_sweep    one host sends ICMP packets to many different destinations (ping sweep)
#   dns_burst     one host sends very many DNS queries
#   dns_random    one host asks for many long, random-looking names (DNS lookups or TLS server names, high character entropy): DGA malware
#   dns_tunnel    one host sends many very long DNS names (data smuggled inside lookups)
#   beaconing     a host contacts the same external (destination, port) at very regular intervals
#
# A rule never raises an alert by itself: it returns Evidence (see common.py). Count rules score 0.5 at the threshold and
# rise to 1.0 at twice the threshold.

SYN, ACK = 0x02, 0x10


@dataclass
class HeuristicConfig:
    window_s: float = 60.0
    scan_min_targets: int = 40          # distinct (destination, port, protocol) per host-window
    flood_min_packets: int = 600        # packets to a single destination per host-window (10 per second)
    arp_min: int = 200
    icmp_sweep_min: int = 15            # distinct destinations hit with ICMP by one host in a window
    dns_min: int = 150                  # queries per host-window
    dns_random_min: int = 25            # random-looking names per host-window
    dns_random_entropy: float = 3.4     # bits per character of the name without dots (random 12-letter labels give about 3.3-3.6)
    dns_random_min_len: int = 14
    dns_tunnel_min: int = 10            # DNS names of at least `dns_tunnel_len` characters per host-window
    dns_tunnel_len: int = 60
    beacon_min_events: int = 8
    beacon_cv: float = 0.10             # std/mean of the gaps between contacts
    beacon_min_gap_s: float = 5.0
    beacon_max_gap_s: float = 900.0
    beacon_ignore_ports: tuple = (53, 123, 137, 138, 1900, 5353, 67, 68)   # name service, time, discovery, DHCP: regular by design


def count_score(value: float, threshold: float) -> float:
    return float(min(1.0, 0.5 + 0.5 * (value - threshold) / threshold))


@dataclass
class _Window:
    targets: set = field(default_factory=set)
    per_dst_syn: dict = field(default_factory=lambda: defaultdict(int))
    per_dst_udp: dict = field(default_factory=lambda: defaultdict(int))
    arp: int = 0
    icmp_dsts: set = field(default_factory=set)
    dns: int = 0
    random_names: int = 0
    long_names: int = 0
    random_examples: list = field(default_factory=list)


def window_features(packets, window_s: float) -> dict:
    """(host, window index) -> _Window of counters. Host = the internal end of the packet."""
    out: dict = defaultdict(_Window)
    for p in packets:
        h = pick_internal(p.src, p.dst)
        if not h or h != p.src and p.proto != "arp":          # count what a host SENDS (inbound floods are about the target, not the sender)
            continue
        w = out[(h, int(p.ts // window_s))]
        if p.proto == "arp":
            w.arp += 1
        elif p.proto == "icmp":
            w.icmp_dsts.add(p.dst)
        elif p.proto in ("tcp", "udp"):
            w.targets.add((p.dst, p.dport, p.proto))
            if p.proto == "tcp" and p.flags & SYN and not p.flags & ACK:
                w.per_dst_syn[p.dst] += 1
            elif p.proto == "udp":
                w.per_dst_udp[p.dst] += 1
        if p.qname:
            w.dns += 1
            if len(p.qname) >= 60:
                w.long_names += 1
        for nm in (p.qname, p.sni):                                   # names the host looked up or connected to (DNS and TLS server name)
            if nm and len(nm.replace(".", "")) >= 14 and entropy(nm) >= 3.4:
                w.random_names += 1
                if len(w.random_examples) < 3:
                    w.random_examples.append(nm)
    return out


def calibrate(clean_packets, fpr: float = 0.01, window_s: float = 60.0) -> HeuristicConfig:
    """Raise each count threshold to the (1 - fpr) quantile of CLEAN host-windows when that is above the default.
    Uses clean traffic only; no attack data is looked at. Never lowers a default."""
    cfg = HeuristicConfig(window_s=window_s)
    ws = window_features(clean_packets, window_s)

    def q(values, default):
        v = np.asarray(list(values), float)
        return max(default, int(math.floor(np.quantile(v, 1 - fpr))) + 1) if len(v) else default

    cfg.scan_min_targets = q((len(w.targets) for w in ws.values()), cfg.scan_min_targets)
    cfg.flood_min_packets = q((max(list(w.per_dst_syn.values()) + list(w.per_dst_udp.values()) + [0]) for w in ws.values()), cfg.flood_min_packets)
    cfg.arp_min = q((w.arp for w in ws.values()), cfg.arp_min)
    cfg.icmp_sweep_min = q((len(w.icmp_dsts) for w in ws.values()), cfg.icmp_sweep_min)
    cfg.dns_min = q((w.dns for w in ws.values()), cfg.dns_min)
    cfg.dns_random_min = q((w.random_names for w in ws.values()), cfg.dns_random_min)
    cfg.dns_tunnel_min = q((w.long_names for w in ws.values()), cfg.dns_tunnel_min)
    return cfg


def beaconing(packets, cfg: HeuristicConfig):
    """Yield (host, dst, dport, mean gap, cv, n, first ts, last ts) for destinations contacted at very regular intervals.
    Only contacts a host STARTS count (TCP SYN, or any UDP packet it sends), so replies and long transfers do not look periodic."""
    seen: dict = defaultdict(list)
    for p in packets:
        if p.proto not in ("tcp", "udp") or not valid_internal(p.src) or valid_internal(p.dst) or p.dport in cfg.beacon_ignore_ports:
            continue
        if p.proto == "tcp" and not (p.flags & SYN and not p.flags & ACK):
            continue
        seen[(p.src, p.dst, p.dport)].append(p.ts)
    for (h, d, port), ts in seen.items():
        if len(ts) < cfg.beacon_min_events:
            continue
        g = np.diff(np.asarray(ts))
        g = g[g > 0.5]                                             # collapse bursts of the same contact
        if len(g) < cfg.beacon_min_events - 1:
            continue
        mean = float(g.mean())
        cv = float(g.std() / mean) if mean > 0 else 1.0
        if cfg.beacon_min_gap_s <= mean <= cfg.beacon_max_gap_s and cv <= cfg.beacon_cv:
            yield h, d, port, mean, cv, len(g) + 1, ts[0], ts[-1]


# ==== from signatures.py
# NIDS signature and heuristic layer (layer name "rules" in the evidence schema). Own implementation, no machine learning.
#
#     from layered_nids.signatures import scan
#     evidence = scan(packets)                 # list of common.schema.Evidence, sorted by time
#
# Every Evidence carries detail["signature"]: True for a pattern or blocklist hit (a known-bad indicator), False for a behaviour
# heuristic (counts or regularity, which can fire on odd but harmless traffic); and detail["trail"], the key of the rule that fired.

__all__ = ["scan", "HeuristicConfig", "calibrate", "SIGNATURES", "match_request"]
SignatureConfig = HeuristicConfig


def scan(packets, cfg: HeuristicConfig | None = None, blocklists=None, trails=None) -> list[Evidence]:
    cfg = cfg or HeuristicConfig()
    packets = list(packets)
    out: list[Evidence] = []
    ts = lambda w: w * cfg.window_s

    # ---- known-bad indicators (signature = True) --------------------------------------------------------------------------
    hits: dict = {}
    for p in packets:
        w = int(p.ts // cfg.window_s)
        h = pick_internal(p.src, p.dst)
        if not h:
            continue
        for name, sev in match_request(p.httpreq):
            key = (h, w, "sig", name)
            e = hits.setdefault(key, {"n": 0, "score": sev, "first": p, "name": name})
            e["n"] += 1
        if trails is not None:
            for indicator, kind in trails.match(p):
                hits.setdefault((h, w, "trail", indicator), {"n": 0, "score": 0.85, "first": p, "name": indicator, "tkind": kind})["n"] += 1
        if blocklists is not None:
            if p.qname:
                f = blocklists.feeds_for_domain(p.qname)
                if f:
                    hits.setdefault((h, w, "domain", p.qname), {"n": 0, "score": blocklists.confidence(len(f)), "first": p, "name": f"blocklisted domain {p.qname}", "feeds": sorted(f)})["n"] += 1
            if p.proto != "arp":
                other = p.dst if h == p.src else p.src
                f = blocklists.feeds_for_ip(other)
                if f:
                    hits.setdefault((h, w, "ip", other), {"n": 0, "score": blocklists.confidence(len(f)), "first": p, "name": f"blocklisted address {other}", "feeds": sorted(f)})["n"] += 1
    info = trails.describe({e["name"] for (_, _, kind, _), e in hits.items() if kind == "trail"}) if trails is not None and hits else {}
    for (h, w, kind, _), e in hits.items():
        p = e["first"]
        what = f"{e['name']}" + (f" (feeds: {', '.join(e['feeds'])})" if "feeds" in e else "")
        if kind == "trail":
            what = f"known-bad {e['tkind']} {e['name']}" + (f" ({info[e['name']]})" if info.get(e["name"]) else "")
        req = f" request '{p.httpreq[:160]}'" if kind == "sig" and p.httpreq else ""
        score, is_sig = float(e["score"]), True
        if kind == "trail" and (info.get(e["name"]) or "").rstrip().endswith("(suspicious)"):
            score, is_sig = 0.3, False        # "suspicious" indicators include public DNS servers and mass scanners: weak evidence, not a signature hit
        out.append(Evidence("rules", h, ts(w), score, f"{h}: {what}{req}" + (f" ({e['n']} times)" if e["n"] > 1 else ""),
                            {"signature": is_sig, "trail": e["name"], "kind": kind, "count": e["n"], "src": p.src, "dst": p.dst,
                             **({"request": p.httpreq[:300]} if p.httpreq else {})}))

    # ---- behaviour heuristics (signature = False) -------------------------------------------------------------------------
    for (h, w), c in window_features(packets, cfg.window_s).items():
        if len(c.targets) >= cfg.scan_min_targets:
            out.append(Evidence("rules", h, ts(w), count_score(len(c.targets), cfg.scan_min_targets),
                                f"{h} contacted {len(c.targets)} distinct targets in {cfg.window_s:g}s (scan-like)",
                                {"signature": False, "trail": "scan", "targets": len(c.targets)}))
        for kind, per_dst, noun in (("syn_flood", c.per_dst_syn, "TCP connection attempts"), ("udp_flood", c.per_dst_udp, "UDP packets")):
            if per_dst:
                dst, n = max(per_dst.items(), key=lambda kv: kv[1])
                if n >= cfg.flood_min_packets:
                    out.append(Evidence("rules", h, ts(w), count_score(n, cfg.flood_min_packets),
                                        f"{h} sent {n} {noun} to {dst} in {cfg.window_s:g}s (flood-like)",
                                        {"signature": False, "trail": kind, "packets": n, "target": dst}))
        if c.arp >= cfg.arp_min:
            out.append(Evidence("rules", h, ts(w), count_score(c.arp, cfg.arp_min), f"{h} sent {c.arp} ARP packets in {cfg.window_s:g}s (ARP flood or sweep)",
                                {"signature": False, "trail": "arp_flood", "packets": c.arp}))
        if len(c.icmp_dsts) >= cfg.icmp_sweep_min:
            out.append(Evidence("rules", h, ts(w), count_score(len(c.icmp_dsts), cfg.icmp_sweep_min),
                                f"{h} sent ICMP packets to {len(c.icmp_dsts)} different destinations in {cfg.window_s:g}s (ping sweep)",
                                {"signature": False, "trail": "icmp_sweep", "destinations": len(c.icmp_dsts)}))
        if c.dns >= cfg.dns_min:
            out.append(Evidence("rules", h, ts(w), count_score(c.dns, cfg.dns_min), f"{h} sent {c.dns} DNS queries in {cfg.window_s:g}s",
                                {"signature": False, "trail": "dns_burst", "queries": c.dns}))
        if c.long_names >= cfg.dns_tunnel_min:
            out.append(Evidence("rules", h, ts(w), count_score(c.long_names, cfg.dns_tunnel_min),
                                f"{h} sent {c.long_names} very long DNS names in {cfg.window_s:g}s (data smuggled in lookups?)",
                                {"signature": False, "trail": "dns_tunnel", "names": c.long_names}))
        if c.random_names >= cfg.dns_random_min:
            out.append(Evidence("rules", h, ts(w), count_score(c.random_names, cfg.dns_random_min),
                                f"{h} asked for {c.random_names} random-looking names (DNS or TLS) in {cfg.window_s:g}s (e.g. {c.random_examples[0]})",
                                {"signature": False, "trail": "dns_random", "names": c.random_names, "examples": c.random_examples}))
    for h, dst, port, gap, cv, n, t0, t1 in beaconing(packets, cfg):
        out.append(Evidence("rules", h, t1, 0.6, f"{h} contacted {dst}:{port} {n} times about every {gap:.0f}s (spread {cv:.0%}): beacon-like",
                            {"signature": False, "trail": "beaconing", "dst": dst, "port": port, "mean_gap_s": gap, "cv": cv, "events": n, "first": t0}))
    return sorted(out, key=lambda e: (e.ts, e.host, e.reason))
