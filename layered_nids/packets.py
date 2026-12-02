"""Packets: pcap/pcapng reader and parser, streaming statistics, and the correlation grouping used by the packet model.
"""
from __future__ import annotations

import math
import socket
import struct
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from torch import nn


# ==== from packets/pcap.py
# Read packets from a capture file into small records (own parser; scapy is used only to read the file container).
#
# Supported: classic pcap (tested on the Mirai example capture and on files written by our tests) with Ethernet link
# type; IPv4, IPv6, ARP; TCP and UDP ports. pcapng goes through scapy's reader; checked on four labelled pcapng captures (2026-11-23): the packet count equals the label count in each.
# Anything else (other link types, truncated headers) yields a record with the fields it could read and zeros elsewhere,
# so packet numbering stays aligned with any label file.

LINKTYPE_ETHERNET = 1


class Packet(NamedTuple):
    ts: float          # seconds (capture clock)
    size: int          # length on the wire, bytes (not the truncated capture length)
    src_mac: str
    dst_mac: str
    src: str           # source IP, or MAC if the frame has no IP/ARP layer
    dst: str
    proto: str         # 'tcp', 'udp', 'icmp', 'arp', 'ipN' (IP protocol number N), 'eth'
    sport: int
    dport: int
    qname: str = ""    # DNS query name for UDP queries to port 53 (lower-case, no trailing dot), else ""
    flags: int = 0     # TCP flag byte (SYN = 0x02, ACK = 0x10, ...), 0 for other protocols
    httpreq: str = ""  # "METHOD host path" for the first line of a plain HTTP request (at most 300 characters), else ""
    sni: str = ""      # server name (lower-case) of a TLS ClientHello, so encrypted web traffic still shows WHERE it goes, else ""


def tls_sni(payload: bytes) -> str:
    """Server name from a TLS ClientHello that starts this TCP payload, or ''. Bounds-checked; anything unusual gives ''."""
    try:
        if len(payload) < 48 or payload[0] != 0x16 or payload[1] != 0x03 or payload[5] != 0x01:      # handshake record, handshake type ClientHello
            return ""
        i = 5 + 4 + 2 + 32                                                                             # record header, handshake header, version, random
        i += 1 + payload[i]                                                                            # session id
        i += 2 + struct.unpack("!H", payload[i:i + 2])[0]                                              # cipher suites
        i += 1 + payload[i]                                                                            # compression methods
        end = i + 2 + struct.unpack("!H", payload[i:i + 2])[0]
        i += 2
        end = min(end, len(payload))
        while i + 4 <= end:
            etype, elen = struct.unpack("!HH", payload[i:i + 4])
            i += 4
            if etype == 0 and elen >= 5:                                                               # server_name
                nlen = struct.unpack("!H", payload[i + 3:i + 5])[0]
                name = payload[i + 5:i + 5 + nlen]
                if payload[i + 2] == 0 and 0 < nlen <= 253 and len(name) == nlen:
                    return name.decode("ascii", "replace").lower().strip(".")
                return ""
            i += elen
    except (IndexError, struct.error):
        return ""
    return ""


def dns_qname(payload: bytes) -> str:
    """First question name of a DNS query, or '' if this is not a well-formed query (responses are ignored)."""
    if len(payload) < 13 or payload[2] & 0x80 or struct.unpack("!H", payload[4:6])[0] < 1:
        return ""
    labels, i = [], 12
    while i < len(payload):
        n = payload[i]
        if n == 0:
            return ".".join(labels).lower()
        if n & 0xC0 or i + 1 + n > len(payload):          # compression pointer or truncated: give up
            return ""
        labels.append(payload[i + 1:i + 1 + n].decode("ascii", "replace"))
        i += 1 + n
    return ""


_HTTP_METHODS = (b"GET ", b"POST ", b"HEAD ", b"PUT ", b"DELETE ", b"OPTIONS ", b"PATCH ", b"CONNECT ")


def http_request(payload: bytes) -> str:
    """"METHOD host path" from the start of a TCP payload that looks like an HTTP request, else ''. Only the first 600 bytes
    are looked at; a request split over several packets is not reassembled."""
    if not payload.startswith(_HTTP_METHODS):
        return ""
    head = payload[:600].split(b"\r\n\r\n", 1)[0]
    lines = head.split(b"\r\n")
    parts = lines[0].split(b" ")
    if len(parts) < 2:
        return ""
    host = ""
    for ln in lines[1:]:
        if ln[:5].lower() == b"host:":
            host = ln[5:].strip().decode("ascii", "replace").lower()
            break
    return f"{parts[0].decode('ascii', 'replace')} {host} {parts[1].decode('ascii', 'replace')}"[:300]


def _mac(b: bytes) -> str:
    return b.hex(":")


def parse_ethernet(buf: bytes, ts: float, wirelen: int) -> Packet:
    if len(buf) < 14:
        return Packet(ts, wirelen, "", "", "", "", "eth", 0, 0)
    dmac, smac = _mac(buf[0:6]), _mac(buf[6:12])
    et = struct.unpack("!H", buf[12:14])[0]
    off = 14
    if et == 0x8100 and len(buf) >= 18:                    # one VLAN tag
        et = struct.unpack("!H", buf[16:18])[0]
        off = 18
    if et == 0x0800 and len(buf) >= off + 20:              # IPv4
        ihl = (buf[off] & 0x0F) * 4
        p = buf[off + 9]
        src, dst = socket.inet_ntoa(buf[off + 12:off + 16]), socket.inet_ntoa(buf[off + 16:off + 20])
        return _l4(buf, off + ihl, p, ts, wirelen, smac, dmac, src, dst)
    if et == 0x86DD and len(buf) >= off + 40:              # IPv6 (extension headers are not walked)
        p = buf[off + 6]
        src = socket.inet_ntop(socket.AF_INET6, buf[off + 8:off + 24])
        dst = socket.inet_ntop(socket.AF_INET6, buf[off + 24:off + 40])
        return _l4(buf, off + 40, p, ts, wirelen, smac, dmac, src, dst)
    if et == 0x0806 and len(buf) >= off + 28:              # ARP: sender and target protocol addresses
        src, dst = socket.inet_ntoa(buf[off + 14:off + 18]), socket.inet_ntoa(buf[off + 24:off + 28])
        return Packet(ts, wirelen, smac, dmac, src, dst, "arp", 0, 0)
    return Packet(ts, wirelen, smac, dmac, smac, dmac, "eth", 0, 0)


_PROTO = {6: "tcp", 17: "udp", 1: "icmp", 58: "icmp"}


def _l4(buf, off, p, ts, wirelen, smac, dmac, src, dst) -> Packet:
    name = _PROTO.get(p, f"ip{p}")
    sport = dport = flags = 0
    if p in (6, 17) and len(buf) >= off + 4:
        sport, dport = struct.unpack("!HH", buf[off:off + 4])
    qname = dns_qname(buf[off + 8:]) if p == 17 and dport == 53 else ""
    httpreq = sni = ""
    if p == 6 and len(buf) >= off + 20:
        flags = buf[off + 13]
        payload = buf[off + ((buf[off + 12] >> 4) * 4):]
        httpreq = http_request(payload)
        if payload[:1] == b"":
            sni = tls_sni(payload)
    return Packet(ts, wirelen, smac, dmac, src, dst, name, sport, dport, qname, flags, httpreq, sni)


def iter_packets(path: str | Path, limit: int | None = None, start: int = 0) -> Iterator[Packet]:
    """Yield Packet records in file order. `start` skips that many packets without parsing them; `limit` counts packets yielded."""
    from scapy.utils import RawPcapNgReader, RawPcapReader

    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(4)
    ng = magic == b"\x0a\x0d\x0d\x0a"
    reader = RawPcapNgReader(str(p)) if ng else RawPcapReader(str(p))
    n = 0
    try:
        if not ng and getattr(reader, "linktype", LINKTYPE_ETHERNET) != LINKTYPE_ETHERNET:
            raise ValueError(f"unsupported link type {reader.linktype} (only Ethernet)")
        for i, (buf, meta) in enumerate(reader):
            if i < start:
                continue
            if ng:
                res = getattr(meta, "tsresol", 1_000_000) or 1_000_000
                ts = ((meta.tshigh << 32) | meta.tslow) / res
                wl = meta.wirelen
            else:
                ts = meta.sec + meta.usec / 1e6
                wl = meta.wirelen
            yield parse_ethernet(buf, ts, wl or len(buf))
            n += 1
            if limit is not None and n >= limit:
                break
    finally:
        reader.close()


def write_pcap(path: str | Path, packets: list[tuple[float, bytes]]) -> None:
    """Minimal classic-pcap writer (Ethernet, microsecond timestamps). Used by tests and demos."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, LINKTYPE_ETHERNET))
        for ts, data in packets:
            sec = int(ts)
            f.write(struct.pack("<IIII", sec, int(round((ts - sec) * 1e6)), len(data), len(data)))
            f.write(data)


# ==== from packets/stats.py
# Damped incremental statistics: the 'damped statistics' idea, written from the maths in the published method (own code).
#
# A stream summarises everything seen so far, but old packets count less and less. With decay rate lambda and a
# gap dt since the stream was last updated, every sum is first multiplied by gamma = 2 ** (-lambda * dt), then the new
# value x is added:
#
#     w  <- gamma * w  + 1          (how many packets are 'recent'; the effective window)
#     LS <- gamma * LS + x
#     SS <- gamma * SS + x * x
#     mean = LS / w          std = sqrt(|SS / w - mean^2|)
#
# A lambda of 5 forgets fast (half-life 0.2 s), 0.01 forgets slowly (half-life 100 s). Tracking several lambdas gives
# the model both a short-term and a long-term picture of the same traffic. All lambdas are held in one numpy vector.
#
# Two directions of one conversation (a->b sizes x, b->a sizes y) also share a residual sum SR, which gives
# magnitude, radius, covariance and correlation between the two directions.

DEFAULT_LAMBDAS = (5.0, 3.0, 1.0, 0.1, 0.01)
_EPS = 1e-12


class Stream1D:
    """One damped stream. `update(x, t)` returns (weight, mean, std), each a vector with one entry per lambda."""

    __slots__ = ("lam", "w", "ls", "ss", "t")

    def __init__(self, lam: np.ndarray):
        self.lam = lam
        self.w = np.zeros_like(lam)
        self.ls = np.zeros_like(lam)
        self.ss = np.zeros_like(lam)
        self.t = None                       # time of the last update; None until the first one

    def decay_to(self, t: float) -> None:
        if self.t is not None and t > self.t:
            g = np.exp2(-self.lam * (t - self.t))
            self.w *= g
            self.ls *= g
            self.ss *= g
        if self.t is None or t > self.t:
            self.t = t                      # out-of-order packets (t < self.t) are added without decaying

    def update(self, x: float, t: float):
        self.decay_to(t)
        self.w += 1.0
        self.ls += x
        self.ss += x * x
        return self.moments()

    def moments(self):
        w = np.maximum(self.w, _EPS)
        mean = self.ls / w
        std = np.sqrt(np.abs(self.ss / w - mean * mean))
        return self.w.copy(), mean, std


class StreamPair:
    """The two directions of one conversation. Side 0 and side 1 are the two stream owners (e.g. A->B and B->A).

    `update(side, x, t)` updates that side and returns 7 vectors (one entry per lambda):
    weight, mean, std of the updated side, then magnitude, radius, covariance and correlation of the pair."""

    __slots__ = ("lam", "s", "last", "sr", "t")

    def __init__(self, lam: np.ndarray):
        self.lam = lam
        self.s = (Stream1D(lam), Stream1D(lam))
        self.last = [0.0, 0.0]              # last value seen on each side
        self.sr = np.zeros_like(lam)        # damped sum of residual products
        self.t = None

    def update(self, side: int, x: float, t: float):
        me, other = self.s[side], self.s[1 - side]
        if self.t is not None and t > self.t:
            self.sr *= np.exp2(-self.lam * (t - self.t))
        if self.t is None or t > self.t:
            self.t = t
        w, mean, std = me.update(x, t)
        other.decay_to(t)
        _, o_mean, o_std = other.moments()
        r_me = x - mean
        r_other = (self.last[1 - side] - o_mean) if other.t is not None else 0.0
        self.sr += r_me * r_other
        self.last[side] = x
        wsum = np.maximum(w + other.w, _EPS)
        magnitude = np.sqrt(mean * mean + o_mean * o_mean)
        radius = np.sqrt(std * std + o_std * o_std)
        cov = self.sr / wsum
        denom = std * o_std
        corr = np.where(denom > _EPS, cov / np.maximum(denom, _EPS), 0.0)
        return w, mean, std, magnitude, radius, cov, np.clip(corr, -1.0, 1.0)


class StreamTable:
    """Keyed collection of streams with a size cap. Streams idle for `idle_s` seconds are dropped (their statistics
    would have decayed to nothing anyway, apart from the slowest lambda)."""

    def __init__(self, factory, max_items: int = 100_000, idle_s: float = 1800.0, purge_every: int = 20_000):
        self.factory = factory
        self.items: dict = {}
        self.max_items, self.idle_s, self.purge_every = max_items, idle_s, purge_every
        self._n = 0

    def get(self, key, t: float):
        self._n += 1
        if self._n % self.purge_every == 0:
            self._purge(t)
        obj = self.items.get(key)
        if obj is None:
            if len(self.items) >= self.max_items:
                self._purge(t, force=True)
            obj = self.items[key] = self.factory()
        return obj

    def _purge(self, t: float, force: bool = False) -> None:
        cutoff = t - self.idle_s
        keep = {k: v for k, v in self.items.items() if (v.t if hasattr(v, "t") else None) is None or v.t >= cutoff}
        if force and len(keep) >= self.max_items:                 # still full: drop the oldest half
            ordered = sorted(keep.items(), key=lambda kv: kv[1].t if kv[1].t is not None else 0.0)
            keep = dict(ordered[len(ordered) // 2:])
        self.items = keep

    def __len__(self) -> int:
        return len(self.items)


# ==== from packets/ensemble.py
# Ensemble of small autoencoders (the published ensemble-of-autoencoders idea), own PyTorch code.
#
# 1. Features are grouped by correlation (features that move together share an autoencoder), each group at most
#    `max_group` wide. Small groups mean small networks: cheap, and an anomaly in one corner of the feature space is
#    not averaged away by the other 90 features.
# 2. One autoencoder per group is trained on NORMAL data only; its reconstruction RMSE says how unusual that group is.
# 3. An output autoencoder is trained on the vector of group RMSEs. Its own reconstruction RMSE is the anomaly score.
#
# Nothing here has seen an attack. Anomaly means "does not look like the normal traffic we trained on".

def correlation_groups(X: np.ndarray, max_group: int) -> list[np.ndarray]:
    """Split feature indices into groups of at most `max_group`, putting correlated features together."""
    d = X.shape[1]
    if d <= max_group:
        return [np.arange(d)]
    Xc = X - X.mean(0)
    sd = Xc.std(0)
    ok = sd > 1e-9
    corr = np.zeros((d, d))
    corr[np.ix_(ok, ok)] = np.corrcoef(Xc[:, ok].T)
    dist = 1.0 - np.abs(np.nan_to_num(corr))
    np.fill_diagonal(dist, 0.0)
    tree = to_tree(linkage(squareform(dist, checks=False), method="average"))
    groups: list[np.ndarray] = []

    def walk(node):
        if node.get_count() <= max_group:
            groups.append(np.array(sorted(node.pre_order())))
        else:
            walk(node.get_left())
            walk(node.get_right())

    walk(tree)
    return groups


class _AE(nn.Module):
    def __init__(self, n_in: int, ratio: float):
        super().__init__()
        h = max(1, math.ceil(n_in * ratio))
        self.enc = nn.Linear(n_in, h)
        self.dec = nn.Linear(h, n_in)

    def forward(self, x):
        return torch.sigmoid(self.dec(torch.sigmoid(self.enc(x))))


def _rmse(model: _AE, x: torch.Tensor, batch: int = 8192) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            out.append(torch.sqrt(((model(xb) - xb) ** 2).mean(1)))
    return torch.cat(out)


def _train(model: _AE, x: torch.Tensor, epochs: int, batch: int, lr: float, gen: torch.Generator) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(x)
    for _ in range(epochs):
        order = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            xb = x[order[i:i + batch]]
            opt.zero_grad()
            loss = ((model(xb) - xb) ** 2).mean()
            loss.backward()
            opt.step()


class AutoencoderEnsemble:
    def __init__(self, max_group: int = 10, hidden_ratio: float = 0.75, epochs: int = 12, batch: int = 256,
                 lr: float = 5e-3, seed: int = 0):
        self.max_group, self.hidden_ratio, self.epochs, self.batch, self.lr, self.seed = (
            max_group, hidden_ratio, epochs, batch, lr, seed)
        self.groups: list[np.ndarray] = []
        self.nets: list[_AE] = []
        self.out_net: _AE | None = None

    # -- scaling: min-max from normal training data only; values outside the range are NOT clipped, so an
    #    out-of-range feature produces a large reconstruction error (that is the point).
    def _scale(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(((X - self.lo) / self.span).astype(np.float32))

    def _group_rmse(self, Xs: torch.Tensor) -> torch.Tensor:
        cols = [_rmse(net, Xs[:, g]) for net, g in zip(self.nets, self.groups)]
        return torch.stack(cols, dim=1)

    def fit(self, X: np.ndarray) -> "AutoencoderEnsemble":
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.lo = X.min(0)
        self.span = np.where(X.max(0) - self.lo > 1e-9, X.max(0) - self.lo, 1.0)
        Xs = self._scale(X)
        self.groups = correlation_groups(X, self.max_group)
        self.nets = []
        for g in self.groups:
            net = _AE(len(g), self.hidden_ratio)
            _train(net, Xs[:, g], self.epochs, self.batch, self.lr, gen)
            net.eval()
            self.nets.append(net)
        R = self._group_rmse(Xs)
        self.r_hi = R.max(0).values.clamp_min(1e-6)
        self.out_net = _AE(R.shape[1], self.hidden_ratio)
        _train(self.out_net, R / self.r_hi, self.epochs, self.batch, self.lr, gen)
        self.out_net.eval()
        return self

    def score(self, X: np.ndarray, chunk: int = 100_000) -> np.ndarray:
        """Anomaly score per row (higher = more unusual). Same units as the output autoencoder's RMSE."""
        X = np.asarray(X, dtype=np.float64)
        out = []
        for i in range(0, len(X), chunk):                  # chunked so a whole capture fits in memory
            R = self._group_rmse(self._scale(X[i:i + chunk])) / self.r_hi
            out.append(_rmse(self.out_net, R).numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)
