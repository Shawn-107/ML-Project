"""Packet anomaly model: per-packet damped-statistics features and the autoencoder ensemble.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
from torch import nn

from layered_nids.packets import Packet, Stream1D, StreamPair, StreamTable, correlation_groups


# ==== from anomaly/features.py
# NIDS packet features, version 2: one 120-number vector per packet describing the packet AND the recent behaviour of the
# traffic it belongs to. Written from the maths of damped incremental statistics (see packets.py), with extra
# behaviour features that target what the size/timing statistics alone cannot see: scans, TCP-flag abuse and DNS abuse.
#
# Each group below is tracked at every decay rate in `lambdas` (default 4: half-lives of 0.23 s, 0.7 s, 6.9 s and 69 s).
# Per decay rate there are 30 numbers:
#
#   host      (3)  size of packets sent by the source host: weight, mean, std
#   channel   (7)  size of packets src->dst, paired with dst->src: weight, mean, std, magnitude, radius, covariance, correlation
#   jitter    (3)  gap between consecutive packets src->dst: weight, mean, std
#   socket    (7)  as channel, per (ip, port, protocol) pair
#   novelty   (3)  NEW in v2. Per source host: decayed count of never-before-seen (destination, port, protocol) targets, the
#                  same as a share of recent packets, and decayed count of never-before-seen destination addresses.
#                  A scan or a worm spreading is a burst of "new" targets even when every packet looks ordinary.
#   mix       (7)  NEW in v2. Per source host, as shares of recent packets: TCP, UDP, other protocols (ARP, ICMP...),
#                  SYN-without-ACK, RST; plus the decayed count of DNS queries and their mean name entropy
#                  (random-looking names, as made by DGA malware or DNS tunnelling, have high entropy).

DEFAULT_LAMBDAS = (3.0, 1.0, 0.1, 0.01)
PER_LAMBDA = 30
_EPS = 1e-9
_MAX_TARGETS = 4096                      # per source host; the set is cleared when it fills (memory bound)

_SYN, _ACK, _RST = 0x02, 0x10, 0x04


def entropy(name: str) -> float:
    """Shannon entropy (bits per character) of a DNS name without dots; 0 for the empty name."""
    s = name.replace(".", "")
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


class _Novelty:
    """Never-seen-before targets per source host (damped)."""
    __slots__ = ("lam", "w", "n_tgt", "n_dst", "t", "seen_tgt", "seen_dst")

    def __init__(self, lam):
        self.lam = lam
        self.w = np.zeros_like(lam)
        self.n_tgt = np.zeros_like(lam)
        self.n_dst = np.zeros_like(lam)
        self.t = None
        self.seen_tgt: set = set()
        self.seen_dst: set = set()

    def update(self, p: Packet, t: float):
        if self.t is not None and t > self.t:
            g = np.exp2(-self.lam * (t - self.t))
            self.w *= g
            self.n_tgt *= g
            self.n_dst *= g
        if self.t is None or t > self.t:
            self.t = t
        tgt = (p.dst, p.dport, p.proto)
        new_t = tgt not in self.seen_tgt
        new_d = p.dst not in self.seen_dst
        if len(self.seen_tgt) >= _MAX_TARGETS:
            self.seen_tgt.clear()
        if len(self.seen_dst) >= _MAX_TARGETS:
            self.seen_dst.clear()
        self.seen_tgt.add(tgt)
        self.seen_dst.add(p.dst)
        self.w += 1.0
        self.n_tgt += new_t
        self.n_dst += new_d
        return self.n_tgt.copy(), self.n_tgt / np.maximum(self.w, _EPS), self.n_dst.copy()


class _Regular:
    """Regularity of the gaps between a host's own connection starts towards one destination port (damped): recent count, mean gap,
    std of the gaps and their ratio. A beacon phones home on a clock; ordinary browsing does not. Only new contacts update it
    (TCP SYN without ACK, any UDP packet), so replies and long transfers do not look regular."""
    __slots__ = ("lam", "w", "ls", "ss", "t", "last")

    def __init__(self, lam):
        self.lam = lam
        self.w = np.zeros_like(lam)
        self.ls = np.zeros_like(lam)
        self.ss = np.zeros_like(lam)
        self.t = None
        self.last = None

    def update(self, t: float, contact: bool):
        if self.t is not None and t > self.t:
            g = np.exp2(-self.lam * (t - self.t))
            self.w *= g
            self.ls *= g
            self.ss *= g
        if self.t is None or t > self.t:
            self.t = t
        if contact:
            if self.last is not None and t - self.last > 0.5:
                gap = t - self.last
                self.w += 1.0
                self.ls += gap
                self.ss += gap * gap
            if self.last is None or t - self.last > 0.5:
                self.last = t
        w = np.maximum(self.w, _EPS)
        mean = self.ls / w
        std = np.sqrt(np.abs(self.ss / w - mean * mean))
        return self.w.copy(), mean, std, np.where(mean > _EPS, std / np.maximum(mean, _EPS), 0.0)


class _Mix:
    """Protocol, TCP-flag and DNS mix per source host (damped counters)."""
    __slots__ = ("lam", "c", "t")
    # rows: 0 packets, 1 tcp, 2 udp, 3 other, 4 syn-without-ack, 5 rst, 6 dns queries, 7 sum of dns name entropy

    def __init__(self, lam):
        self.lam = lam
        self.c = np.zeros((8, len(lam)))
        self.t = None

    def update(self, p: Packet, t: float):
        if self.t is not None and t > self.t:
            self.c *= np.exp2(-self.lam * (t - self.t))
        if self.t is None or t > self.t:
            self.t = t
        c = self.c
        c[0] += 1.0
        if p.proto == "tcp":
            c[1] += 1.0
            f = p.flags
            if f & _SYN and not f & _ACK:
                c[4] += 1.0
            if f & _RST:
                c[5] += 1.0
        elif p.proto == "udp":
            c[2] += 1.0
        else:
            c[3] += 1.0
        if p.qname:
            c[6] += 1.0
            c[7] += entropy(p.qname)
        n = np.maximum(c[0], _EPS)
        return c[1] / n, c[2] / n, c[3] / n, c[4] / n, c[5] / n, c[6].copy(), c[7] / np.maximum(c[6], _EPS)


def feature_names(lambdas=DEFAULT_LAMBDAS, regularity: bool = False) -> list[str]:
    one = ("weight", "mean", "std")
    two = one + ("magnitude", "radius", "cov", "corr")
    groups = (("host", one), ("channel", two), ("jitter", one), ("socket", two),
              ("novelty", ("new_targets", "new_target_share", "new_destinations")),
              ("mix", ("tcp_share", "udp_share", "other_share", "syn_share", "rst_share", "dns_count", "dns_entropy")))
    if regularity:
        groups = groups + (("regular", ("weight", "mean_gap", "std_gap", "cv")),)
    return [f"{g}_{s}_L{l:g}" for g, stats in groups for s in stats for l in lambdas]


class PacketFeatures:
    """Stateful extractor: call `update(packet)` for packets in capture order; returns the feature vector for that packet."""

    def __init__(self, lambdas=DEFAULT_LAMBDAS, max_streams: int = 100_000, idle_s: float = 1800.0, regularity: bool = False):
        self.lam = np.asarray(lambdas, dtype=np.float64)
        lam = self.lam
        self.hosts = StreamTable(lambda: Stream1D(lam), max_streams, idle_s)
        self.channels = StreamTable(lambda: StreamPair(lam), max_streams, idle_s)
        self.jitter = StreamTable(lambda: Stream1D(lam), max_streams, idle_s)
        self.sockets = StreamTable(lambda: StreamPair(lam), max_streams, idle_s)
        self.novelty = StreamTable(lambda: _Novelty(lam), max_streams, idle_s)
        self.mix = StreamTable(lambda: _Mix(lam), max_streams, idle_s)
        self._last: dict = {}
        self.regularity = regularity
        self.regular = StreamTable(lambda: _Regular(lam), max_streams, idle_s) if regularity else None
        self.n_features = (PER_LAMBDA + (4 if regularity else 0)) * len(self.lam)

    @staticmethod
    def _pair(a, b):
        return ((a, b), 0) if a <= b else ((b, a), 1)

    def update(self, p: Packet) -> np.ndarray:
        t, x = float(p.ts), float(p.size)
        host = self.hosts.get(p.src, t).update(x, t)
        key, side = self._pair(p.src, p.dst)
        chan = self.channels.get(key, t).update(side, x, t)
        dkey = (p.src, p.dst)
        prev = self._last.get(dkey)
        self._last[dkey] = t
        if len(self._last) > 200_000:
            for k in list(self._last)[:100_000]:
                del self._last[k]
        jit = self.jitter.get(dkey, t).update(0.0 if prev is None else max(t - prev, 0.0), t)
        a, b = (p.src, p.sport, p.proto), (p.dst, p.dport, p.proto)
        skey, sside = self._pair(a, b)
        sock = self.sockets.get(skey, t).update(sside, x, t)
        nov = self.novelty.get(p.src, t).update(p, t)
        mix = self.mix.get(p.src, t).update(p, t)
        if self.regularity:
            contact = (p.proto == "tcp" and bool(p.flags & _SYN) and not p.flags & _ACK) or p.proto == "udp"
            reg = self.regular.get((p.src, p.dst, p.dport, p.proto), t).update(t, contact)
            return np.concatenate([*host, *chan, *jit, *sock, *nov, *mix, *reg])
        return np.concatenate([*host, *chan, *jit, *sock, *nov, *mix])

    def run(self, packets) -> np.ndarray:
        rows = [self.update(p) for p in packets]
        return np.asarray(rows, dtype=np.float32).reshape(-1, self.n_features)


# ==== from anomaly/model.py
# NIDS anomaly model: an ensemble of small autoencoders trained on normal traffic only.
#
# Idea (from the published method, own implementation and own choices):
#   1. Features that move together share a small autoencoder (correlation clustering, at most `max_group` features each).
#      Small networks are cheap and one odd corner of the feature space is not averaged away by the other features.
#   2. Each autoencoder learns to rebuild its group on NORMAL data; its reconstruction error (RMSE) says how unusual the group is.
#   3. The group errors are combined into one anomaly score. Two ways, chosen by validation, not by taste:
#        "output_ae"  a final autoencoder over the vector of group errors (what the paper does); score = its RMSE
#        "tail_sum"   NEW: for every group, how rare is this error among normal calibration errors (empirical tail);
#                     score = sum of -log(tail probability) over the `topk` rarest groups. No extra network, explainable
#                     ("these 3 feature groups are each rarer than 1 in 1000"), and the groups responsible are known.
#
# Pre-processing (own choice): non-negative features get log1p (sizes, counts and rates are heavy-tailed), then every feature
# is scaled so its 0.5% and 99.5% training quantiles map to 0 and 1. Values outside that range are NOT clipped to it (only
# capped at +-30 to stay finite), so a feature far outside normal makes a large error.

CAP = 30.0
TOL = 1e-4          # relative tolerance when comparing a group error with the normal errors


class Prep:
    def __init__(self, mode: str = "quantile_log"):
        self.mode = mode

    COUNT_PREFIXES = ("host_weight", "channel_weight", "jitter_weight", "socket_weight", "novelty_new_targets", "novelty_new_destinations", "mix_dns_count")

    def fit(self, X: np.ndarray, names: list | None = None) -> "Prep":
        X = np.asarray(X, dtype=np.float64)
        if self.mode == "mixed":                                    # logs for sizes and gaps, but counts and rates stay linear so a burst keeps its size
            is_count = np.array([n.startswith(self.COUNT_PREFIXES) for n in names]) if names is not None else np.zeros(X.shape[1], bool)   # no names: same as quantile_log
            self.log = (X.min(0) >= 0.0) & ~is_count
            Z = self._log(X)
            self.lo = np.quantile(Z, 0.005, axis=0)
            hi = np.quantile(Z, 0.995, axis=0)
        elif self.mode == "minmax":                                   # plain min-max: large values stay large (sensitive to rate-like attacks)
            self.log = np.zeros(X.shape[1], bool)
            self.lo, hi = X.min(0), X.max(0)
        else:
            self.log = X.min(0) >= 0.0
            Z = self._log(X)
            self.lo = np.quantile(Z, 0.005, axis=0)
            hi = np.quantile(Z, 0.995, axis=0)
        self.span = np.where(hi - self.lo > 1e-9, hi - self.lo, 1.0)
        return self

    def _log(self, X: np.ndarray) -> np.ndarray:
        Z = np.array(X, dtype=np.float64, copy=True)
        Z[:, self.log] = np.log1p(np.maximum(Z[:, self.log], 0.0))
        return Z

    def transform_np(self, X: np.ndarray) -> np.ndarray:
        Z = (self._log(np.asarray(X, dtype=np.float64)) - self.lo) / self.span
        return np.clip(Z, -CAP, CAP).astype(np.float32)

    def transform(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.transform_np(X))

    def state(self) -> dict:
        return {"mode": self.mode, "log": self.log.tolist(), "lo": self.lo.tolist(), "span": self.span.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "Prep":
        p = cls(s.get("mode", "quantile_log"))
        p.log, p.lo, p.span = np.asarray(s["log"], bool), np.asarray(s["lo"]), np.asarray(s["span"])
        return p


class AE(nn.Module):
    def __init__(self, n_in: int, ratio: float):
        super().__init__()
        h = max(1, math.ceil(n_in * ratio))
        self.enc = nn.Linear(n_in, h)
        self.dec = nn.Linear(h, n_in)

    def forward(self, x):
        return torch.sigmoid(self.dec(torch.sigmoid(self.enc(x))))


def rmse(model: AE, x: torch.Tensor, batch: int = 16384) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            out.append(torch.sqrt(((model(xb) - xb) ** 2).mean(1)))
    return torch.cat(out) if out else torch.zeros(0)


def train(model: AE, x: torch.Tensor, epochs: int, batch: int, lr: float, gen: torch.Generator, noise: float = 0.0) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(x)
    for _ in range(epochs):
        order = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            xb = x[order[i:i + batch]]
            inp = xb + noise * torch.randn(xb.shape, generator=gen) if noise > 0 else xb
            opt.zero_grad()
            loss = ((model(inp) - xb) ** 2).mean()
            loss.backward()
            opt.step()


def family_groups(names: list[str]) -> list[np.ndarray]:
    """One group per (feature family, decay rate): e.g. all 'novelty' features at lambda 1. Names look like 'family_stat_L<lambda>'."""
    groups: dict = {}
    for i, n in enumerate(names):
        groups.setdefault((n.split("_", 1)[0], n.rsplit("_L", 1)[1]), []).append(i)
    return [np.asarray(v) for v in groups.values()]


class AnomalyEnsemble:
    def __init__(self, max_group: int = 10, hidden_ratio: float = 0.75, epochs: int = 12, batch: int = 256, lr: float = 5e-3,
                 noise: float = 0.0, score_mode: str = "output_ae", topk: int = 3, seed: int = 0, grouping: str = "correlation",
                 scaling: str = "auto"):
        if score_mode not in ("output_ae", "tail_sum", "hybrid"):
            raise ValueError("score_mode must be 'output_ae', 'tail_sum' or 'hybrid'")
        if grouping not in ("correlation", "family"):
            raise ValueError("grouping must be 'correlation' or 'family'")
        self.cfg = dict(max_group=max_group, hidden_ratio=hidden_ratio, epochs=epochs, batch=batch, lr=lr, noise=noise,
                        score_mode=score_mode, topk=topk, seed=seed, grouping=grouping, scaling=scaling)

    def _group_rmse(self, Z: torch.Tensor) -> torch.Tensor:
        return torch.stack([rmse(net, Z[:, g]) for net, g in zip(self.nets, self.groups)], dim=1)

    def fit(self, X_train: np.ndarray, X_tail: np.ndarray | None = None, names: list | None = None) -> "AnomalyEnsemble":
        """Train on normal rows. `X_tail` (more normal rows, NOT used for training) gives the empirical tail of every group's
        error for score_mode 'tail_sum'; if omitted the training rows are used (optimistic)."""
        c = self.cfg
        self._npc = None                                       # the numpy copy of the weights is rebuilt after (re)training
        torch.manual_seed(c["seed"])
        gen = torch.Generator().manual_seed(c["seed"])
        X_train = np.asarray(X_train, dtype=np.float64)
        mode = c["scaling"]
        if mode == "auto":                                     # "mixed" needs enough normal data to know the real range of counts; small training sets get the robust scaling
            mode = "mixed" if len(X_train) >= 20_000 else "quantile_log"
        self.prep = Prep(mode).fit(X_train, names)
        Z = self.prep.transform(X_train)
        if c["grouping"] == "family":
            if names is None:
                raise ValueError("grouping='family' needs the feature names")
            self.groups = family_groups(names)
        else:
            self.groups = correlation_groups(X_train, c["max_group"])
        self.nets = []
        for g in self.groups:
            net = AE(len(g), c["hidden_ratio"])
            train(net, Z[:, g], c["epochs"], c["batch"], c["lr"], gen, c["noise"])
            net.eval()
            self.nets.append(net)
        R = self._group_rmse(Z)
        if c["score_mode"] in ("output_ae", "hybrid"):
            self.r_hi = R.max(0).values.clamp_min(1e-6)
            self.out_net = AE(R.shape[1], c["hidden_ratio"])
            train(self.out_net, R / self.r_hi, c["epochs"], c["batch"], c["lr"], gen)
            self.out_net.eval()
        if c["score_mode"] in ("tail_sum", "hybrid"):
            ref = self._group_rmse(self.prep.transform(X_tail)) if X_tail is not None else R
            self.tails = np.sort(ref.numpy().astype(np.float64), axis=0)       # per group, ascending
            if c["score_mode"] == "hybrid":                                    # put both scores on one scale: their own tail probability among normal rows
                r = ref.numpy()
                self.refs = np.vstack([np.sort(self._out_score(r)), np.sort(self._tail_score(r))])
        return self

    def _np_nets(self):
        """Weights of every small network as numpy arrays (built once): rebuilding a row with plain numpy is much faster than a torch call per packet."""
        if getattr(self, "_npc", None) is None:
            ex = lambda n: (n.enc.weight.detach().numpy().T.copy(), n.enc.bias.detach().numpy().copy(), n.dec.weight.detach().numpy().T.copy(), n.dec.bias.detach().numpy().copy())
            self._npc = ([ex(n) for n in self.nets], ex(self.out_net) if hasattr(self, "out_net") else None)
        return self._npc

    @staticmethod
    def _ae_rmse_np(w, x):
        We, be, Wd, bd = w
        h = 1.0 / (1.0 + np.exp(-(x @ We + be)))
        y = 1.0 / (1.0 + np.exp(-(h @ Wd + bd)))
        return np.sqrt(((y - x) ** 2).mean(axis=1))

    def _group_errors_np(self, X: np.ndarray) -> np.ndarray:
        Z = self.prep.transform_np(X)
        nets, _ = self._np_nets()
        return np.stack([self._ae_rmse_np(w, Z[:, g]) for w, g in zip(nets, self.groups)], axis=1).astype(np.float32)

    def group_errors(self, X: np.ndarray, chunk: int = 100_000) -> np.ndarray:
        if len(X) <= 256:
            return self._group_errors_np(np.asarray(X, dtype=np.float64))
        out = [self._group_rmse(self.prep.transform(X[i:i + chunk])).numpy() for i in range(0, len(X), chunk)]
        return np.concatenate(out) if out else np.zeros((0, len(self.groups)))

    def _out_score(self, R: np.ndarray) -> np.ndarray:
        if len(R) <= 256:
            return self._ae_rmse_np(self._np_nets()[1], R.astype(np.float32) / self.r_hi.numpy()).astype(np.float64)
        Rt = torch.as_tensor((R.astype(np.float32)) / self.r_hi.numpy())
        return rmse(self.out_net, Rt).numpy().astype(np.float64)

    @staticmethod
    def _surprise(score: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """-log of the share of normal reference scores at least as large (rank scale), continued beyond the largest by log-ratio."""
        n = len(ref)
        at_least = n - np.searchsorted(ref, score * (1.0 - TOL) - 1e-9, side="left")
        return -np.log((at_least + 1.0) / (n + 1.0)) + 2.0 * np.log(np.maximum(score / (max(ref[-1], 1e-9) * (1.0 + TOL) + 1e-9), 1.0))

    def _tail_score(self, R: np.ndarray) -> np.ndarray:
        """Sum of the `topk` largest -log(tail probability) over the groups. A group's error counts as 'as large as' a normal error when it is
        within a tiny tolerance of it: many groups have EXACTLY repeating errors (constant features), and a one-bit rounding difference
        must not turn 'as common as half of all normal packets' into 'rarer than all of them'."""
        n = len(self.tails)
        s = np.empty_like(R, dtype=np.float64)
        for j in range(R.shape[1]):
            r = R[:, j].astype(np.float64)
            at_least = n - np.searchsorted(self.tails[:, j], r * (1.0 - TOL) - 1e-7, side="left")      # normals with error >= this one
            s[:, j] = -np.log((at_least + 1.0) / (n + 1.0))
            s[:, j] += 2.0 * np.log(np.maximum(r / (max(self.tails[-1, j], 1e-9) * (1.0 + TOL) + 1e-7), 1.0))   # keep ranking beyond the largest normal error
        k = min(self.cfg["topk"], s.shape[1])
        return np.sort(s, axis=1)[:, -k:].sum(axis=1)

    def _score_from_errors(self, R: np.ndarray) -> np.ndarray:
        mode = self.cfg["score_mode"]
        if mode == "output_ae":
            return self._out_score(R)
        if mode == "tail_sum":
            return self._tail_score(R)
        return np.maximum(self._surprise(self._out_score(R), self.refs[0]), self._surprise(self._tail_score(R), self.refs[1]))   # hybrid: whichever view is more alarmed

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score per row, higher = more unusual."""
        return self._score_from_errors(self.group_errors(np.asarray(X, dtype=np.float64)))

    def explain(self, x: np.ndarray, names: list[str], top: int = 3) -> list[str]:
        """Which feature groups are the most unusual for ONE row (tail_sum mode): names of the 3 most-different features per group."""
        R = self.group_errors(np.asarray(x, dtype=np.float64).reshape(1, -1))
        order = np.argsort(R[0])[::-1][:top]
        return [", ".join(names[i] for i in self.groups[j][:3]) for j in order]


class TwoViewEnsemble:
    """Two ensembles that look at the same features through different scalings (log+quantile and plain min-max), combined by "whichever view is
    more surprised": each view's score is put on a rank scale against normal reference scores first (-log of the share of normal rows at
    least as high). Same interface as AnomalyEnsemble (fit, score)."""

    def __init__(self, **kw):
        kw.pop("scaling", None)
        self.a = AnomalyEnsemble(scaling="quantile_log", **kw)
        self.b = AnomalyEnsemble(scaling="minmax", **kw)
        self.cfg = dict(self.a.cfg, views=2)

    def fit(self, X_train, X_tail=None, names=None) -> "TwoViewEnsemble":
        self.a.fit(X_train, X_tail, names)
        self.b.fit(X_train, X_tail, names)
        ref = X_tail if X_tail is not None else X_train
        self.refs = [np.sort(self.a.score(ref)), np.sort(self.b.score(ref))]
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(AnomalyEnsemble._surprise(self.a.score(X), self.refs[0]), AnomalyEnsemble._surprise(self.b.score(X), self.refs[1]))
