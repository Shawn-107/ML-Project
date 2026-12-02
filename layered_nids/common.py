"""Shared helpers: paths, internal-host choice, the Evidence schema, metrics (thresholds, calibration) and window statistics.
"""
from __future__ import annotations

import ipaddress
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import betabinom, binom
from sklearn.metrics import average_precision_score, roc_auc_score


# ==== from common/paths.py
# Project paths, so no module hard-codes a location.

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


# ==== from common/hosts.py
# One rule for 'which host does this belong to', shared by every layer so they attribute evidence the same way.

def valid_internal(a: str) -> bool:
    """A real internal unicast address: private, and not unspecified (0.0.0.0), multicast, loopback or reserved (which
    includes 255.255.255.255). MAC addresses and anything that is not an IP are not hosts."""
    try:
        ip = ipaddress.ip_address(a)
    except ValueError:
        return False
    return ip.is_private and not (ip.is_unspecified or ip.is_multicast or ip.is_loopback or ip.is_reserved)


def pick_internal(*addresses: str) -> str:
    """The first valid internal address among `addresses` (in the order given), or '' if there is none."""
    for a in addresses:
        if valid_internal(a):
            return a
    return ""


# ==== from common/schema.py
# The one record every layer emits and the fusion layer consumes.
#
# A layer never raises an alert on its own: it returns Evidence (a score in [0, 1] about one host at one
# time, plus a human-readable reason). Fusion decides when evidence adds up to an alert.

LAYERS = ("rules", "dga", "packets", "flows")


@dataclass(frozen=True)
class Evidence:
    layer: str            # one of LAYERS
    host: str             # the internal host the evidence is about (IP string or any stable id)
    ts: float             # seconds; event time, not wall-clock
    score: float          # 0 = looks normal, 1 = very suspicious; already comparable across layers by calibration
    reason: str           # short sentence a human can read
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.layer not in LAYERS:
            raise ValueError(f"unknown layer {self.layer!r}; expected one of {LAYERS}")
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score must be in [0, 1], got {self.score}")

    def to_dict(self) -> dict:
        return asdict(self)


# ==== from common/metrics.py
# Metrics shared by every layer. Same definitions as the legacy `nids.evaluate` (10 equal-width bins for ECE).

def calibration(y, prob, bins: int = 10) -> dict:
    y, prob = np.asarray(y, dtype=float), np.asarray(prob, dtype=float)
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - prob[m].mean())
    return {"brier": float(np.mean((prob - y) ** 2)), "ece": float(ece)}


def threshold_at_fpr(scores_normal, target_fpr: float) -> float:
    """Smallest threshold t such that the share of NORMAL scores with score >= t is at most target_fpr.
    Flag a sample when score >= t. Ties are handled: the share is measured, not assumed."""
    s = np.sort(np.asarray(scores_normal, dtype=float))
    if len(s) == 0:
        raise ValueError("need at least one normal score to set a threshold")
    allowed = int(np.floor(target_fpr * len(s)))          # how many normals may be flagged
    if allowed == 0:
        return float(np.nextafter(s[-1], np.inf))           # flag nothing among the normals we saw
    t = s[len(s) - allowed]                                  # the allowed-th largest score
    if (s >= t).sum() > allowed:                             # ties push us over the budget: move just above them
        t = float(np.nextafter(t, np.inf))
    return float(t)


def rates(y, scores, threshold: float) -> dict:
    y = np.asarray(y)
    flag = np.asarray(scores) >= threshold
    pos, neg = y == 1, y == 0
    return {
        "recall": float(flag[pos].mean()) if pos.any() else float("nan"),
        "false_alarm_rate": float(flag[neg].mean()) if neg.any() else float("nan"),
        "precision": float(pos[flag].mean()) if flag.any() else float("nan"),
    }


def ranking(y, scores) -> dict:
    y = np.asarray(y)
    if y.min() == y.max():
        return {"auc": float("nan"), "ap": float("nan")}
    return {"auc": float(roc_auc_score(y, scores)), "ap": float(average_precision_score(y, scores))}


# ==== from common/windows.py
# Turn many noisy per-event flags into one piece of Evidence per (host, time window).
#
# Why: at a 3% false-alarm policy, 3 of every 100 normal flows are flagged. If every flag became evidence, a busy host
# would reach an alert just by being busy. So a window's evidence asks "is the number of flags higher than chance?":
#
#     p_value = P( Binomial(n_events, fpr) >= n_flagged )          score = 1 - p_value
#
# One flagged flow among one event scores 1 - fpr (strong); 3 flagged among 100 at fpr 3% scores about 0.42 (weak).
# The same formula is used by L3 (packets/detector.py), so layers are comparable.
#
# Limits: events are treated as independent, and `fpr` is the nominal rate. If the real false-alarm rate on a network
# is higher than the nominal one (as measured for L4 on the shifted UNSW test set: 7.5% vs 3%), scores are too high.
# Pass the measured rate when you have one.

MAX_SCORE = 0.999


def window_score(n_events: int, n_flagged: int, fpr: float, rho: float = 0.0) -> float:
    """Evidence score of one window. rho = 0 is the plain binomial null (flags independent). rho > 0 is a beta-binomial null
    with intra-window correlation rho: flags on normal traffic arrive in bursts, so the same count is less surprising."""
    if n_events <= 0 or n_flagged <= 0:
        return 0.0
    if n_flagged > n_events:
        raise ValueError("n_flagged cannot exceed n_events")
    if rho > 0:
        s = 1.0 / rho - 1.0                                    # alpha + beta of the Beta prior
        p_value = betabinom.sf(n_flagged - 1, n_events, fpr * s, (1.0 - fpr) * s)
    else:
        p_value = binom.sf(n_flagged - 1, n_events, fpr)
    return float(min(MAX_SCORE, 1.0 - p_value))


def window_counts(hosts, ts, flagged, window_s: float) -> dict:
    """(host, window index) -> [events, flagged, last timestamp]."""
    bucket: dict = defaultdict(lambda: [0, 0, -1e300])
    for h, t, f in zip(hosts, ts, flagged):
        b = bucket[(h, int(t // window_s))]
        b[0] += 1
        b[1] += bool(f)
        b[2] = max(b[2], float(t))
    return bucket


def fit_overdispersion(counts, min_events: int = 5) -> tuple[float, float, int]:
    """Estimate (mean flag rate mu, intra-window correlation rho, windows used) from windows of NORMAL traffic.
    Method of moments for a beta-binomial: rho = sum(n_i (f_i - mu)^2 / (mu (1 - mu)) - 1) / sum(n_i - 1). rho is clipped to
    [0, 0.99]; 0 means the flags look independent. Windows with fewer than `min_events` events are ignored."""
    rows = [(n, k) for n, k, _ in counts if n >= min_events]
    if not rows:
        return 0.01, 0.0, 0
    n = np.array([r[0] for r in rows], float)
    k = np.array([r[1] for r in rows], float)
    mu = float(np.clip(k.sum() / n.sum(), 1e-4, 0.5))
    f = k / n
    rho = float(np.sum(n * (f - mu) ** 2 / (mu * (1 - mu)) - 1.0) / np.sum(n - 1.0))
    return mu, float(np.clip(rho, 0.0, 0.99)), len(rows)


def windowed_evidence(layer: str, hosts, ts, flagged, fpr: float, window_s: float, noun: str,
                      min_score: float = 0.5, details=None, rho: float = 0.0) -> list[Evidence]:
    """hosts/ts/flagged are parallel sequences, one entry per event. Returns Evidence for windows scoring >= min_score.
    `details` (optional, parallel) is a list of short strings; the strongest few are put in the evidence detail."""
    if not (0.0 < fpr < 1.0):
        raise ValueError("fpr must be in (0, 1)")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    bucket: dict = defaultdict(lambda: [0, 0, -1e300, []])
    for i, (h, t, f) in enumerate(zip(hosts, ts, flagged)):
        b = bucket[(h, int(t // window_s))]
        b[0] += 1
        b[1] += bool(f)
        b[2] = max(b[2], float(t))
        if f and details is not None and len(b[3]) < 3:
            b[3].append(details[i])
    out = []
    for (h, w), (n, k, last_t, ex) in sorted(bucket.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
        s = window_score(n, k, fpr, rho)
        if s >= min_score:
            out.append(Evidence(layer, str(h), last_t, s, f"{k} of {n} {noun} flagged in {window_s:g}s (about {n * fpr:.1f} expected by chance{', burst-aware' if rho > 0 else ''})",
                                {"window": w, "events": n, "flagged": k, "examples": ex}))
    return out
