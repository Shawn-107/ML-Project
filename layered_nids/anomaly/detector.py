"""Drift-aware alert threshold: keeps the false-alarm rate near its target when traffic slowly changes after calibration.

A fixed threshold is the (1 - fpr) quantile of the CALIBRATION scores. Real traffic drifts, so later normal packets score higher and the
real false-alarm rate creeps above the target (measured: 1.7-3.5% against a 1% target). This module re-estimates the threshold as scoring goes on:
it tracks the (1 - fpr) quantile of RECENT scores, but

  - only scores below `cap` times the current threshold count as "recent normal" (an attack's scores are far above and cannot drag the threshold up);
  - the threshold stays between `lo` and `hi` times the calibrated one (a sustained attack cannot talk the detector into accepting itself);
  - nothing changes until `min_recent` normal-looking scores exist.

Packets are processed in order; the threshold used for packet i only depends on packets before i, so this works for live scoring too.

(This file holds: drift, continual, detector.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from layered_nids.anomaly.model import AnomalyEnsemble, PacketFeatures, feature_names, AE, Prep, TwoViewEnsemble
from layered_nids.common import threshold_at_fpr, pick_internal, fit_overdispersion, window_counts, windowed_evidence


# ==== from anomaly/detector.py

def adaptive_thresholds(scores, thr0: float, fpr: float = 0.01, window: int = 4000, every: int = 200, cap: float = 3.0,
                        lo: float = 0.7, hi: float = 2.5, min_recent: int = 800) -> np.ndarray:
    """One threshold per score (same length). `thr0` is the calibrated threshold."""
    scores = np.asarray(scores, dtype=np.float64)
    out = np.empty(len(scores))
    recent: list = []
    cur = float(thr0)
    for i, s in enumerate(scores):
        out[i] = cur
        if s < cap * cur:
            recent.append(s)
        if len(recent) >= min_recent and i % every == 0:
            cur = float(np.clip(np.quantile(recent[-window:], 1.0 - fpr), lo * thr0, hi * thr0))
    return out


class DriftThreshold:
    """The same rule one score at a time (for streaming): `update(score)` returns the threshold that applies to that score."""

    def __init__(self, thr0: float, fpr: float = 0.01, window: int = 4000, every: int = 200, cap: float = 3.0, lo: float = 0.7, hi: float = 2.5,
                 min_recent: int = 800):
        self.thr0, self.fpr, self.window, self.every, self.cap, self.lo, self.hi, self.min_recent = thr0, fpr, window, every, cap, lo, hi, min_recent
        self.cur = float(thr0)
        self.recent: list = []
        self.i = 0

    def update(self, score: float) -> float:
        thr = self.cur
        if score < self.cap * self.cur:
            self.recent.append(score)
            if len(self.recent) > 2 * self.window:
                del self.recent[:-self.window]
        if len(self.recent) >= self.min_recent and self.i % self.every == 0:
            self.cur = float(np.clip(np.quantile(self.recent[-self.window:], 1.0 - self.fpr), self.lo * self.thr0, self.hi * self.thr0))
        self.i += 1
        return thr


# ==== from anomaly/detector.py
# Continual packet scoring: the detector refits itself on recent clean traffic when the traffic drifts, with guards so attacks cannot teach it.
#
# Why: the normal traffic of a real network changes (new devices, changed habits, a different time of day). A model and threshold fitted once
# then flag more and more normal packets. A threshold correction alone (anomaly/detector.py, bounded 0.7-2.5x) cannot follow a score that grows 30-fold.
#
# Method (time order, chunk by chunk; a chunk is scored ONLY by a model fitted on earlier data, so nothing leaks backwards):
#   1. Score the chunk with the current model and threshold; remember the rows (the last `window` rows are kept).
#   2. Drift check on the window, re-scored by the current model: flagged share above `drift_factor` x the target false-alarm rate = out of date.
#   3. Guard: rows scoring below `slack` x the threshold are "clean enough to learn from". If fewer than `min_clean` of the window are clean, the
#      excess is far from anything the model knows (an attack in progress, not slow drift): NO refit, the old model keeps flagging.
#   4. Refit on the clean rows (oldest 70% train, next 15% tail, newest 15% sets the threshold at the target false-alarm rate on the newest traffic).
# Known limit: an attack that scores below `slack` x the threshold for a long time is learned as normal (slow poisoning). Volumetric attacks score
# hundreds of times above and are never learned.

class ContinualScorer:
    def __init__(self, ens: AnomalyEnsemble, threshold: float, fpr: float = 0.01, names: list | None = None, window: int = 100_000,
                 slack: float = 3.0, min_clean: float = 0.8, drift_factor: float = 3.0, min_refit_rows: int = 20_000):
        self.ens, self.thr, self.fpr, self.names = ens, float(threshold), fpr, names
        self.window, self.slack, self.min_clean, self.drift_factor, self.min_refit_rows = window, slack, min_clean, drift_factor, min_refit_rows
        self.buf: np.ndarray | None = None
        self.seen = 0
        self.log: list[dict] = []

    def _refit(self, Xc: np.ndarray) -> tuple[AnomalyEnsemble, float]:
        n = len(Xc)
        a, b = int(0.70 * n), int(0.85 * n)
        new = AnomalyEnsemble(**self.ens.cfg).fit(Xc[:a], Xc[a:b], names=self.names)
        return new, threshold_at_fpr(new.score(Xc[b:]), self.fpr)

    def process(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score one chunk of feature rows (time order). Returns (scores, thresholds in effect for each row); then updates the model if needed."""
        X = np.asarray(X, dtype=np.float32)
        scores = self.ens.score(X)
        thr_used = np.full(len(X), self.thr)
        self.buf = X if self.buf is None else np.vstack([self.buf, X])[-self.window:]
        self.seen += len(X)
        if len(self.buf) >= self.min_refit_rows:
            sb = self.ens.score(self.buf)
            flagged = float((sb >= self.thr).mean())
            clean = sb < self.slack * self.thr
            share = float(clean.mean())
            entry = {"at_row": self.seen, "flagged_share": round(flagged, 4), "clean_share": round(share, 4), "threshold": self.thr, "refit": False}
            if flagged > self.drift_factor * self.fpr and share >= self.min_clean and clean.sum() >= self.min_refit_rows:
                self.ens, new_thr = self._refit(self.buf[clean])
                entry.update(refit=True, new_threshold=new_thr)
                self.thr = new_thr
            elif flagged > self.drift_factor * self.fpr:
                entry["blocked"] = "too many rows far above the threshold (attack-like), not learned"
            self.log.append(entry)
        return scores, thr_used

    def run(self, X: np.ndarray, chunk: int = 25_000) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """Whole feature matrix in time order -> (scores, thresholds in effect per row, refit log)."""
        S, T = [], []
        for a in range(0, len(X), chunk):
            s, t = self.process(X[a:a + chunk])
            S.append(s), T.append(t)
        return np.concatenate(S), np.concatenate(T), self.log


# ====================================================================================================================================
# Confirmed-clean recalibration: the better fix. The score cannot tell drift from a stealthy attack, so the model learns ONLY from rows that
# something OUTSIDE the score says are clean: windows an operator approved, minus every packet of a host that another layer alerted on.
# ====================================================================================================================================
def vetoed_by_alerts(hosts, ts, evidence, window_s: float = 60.0, pad_s: float = 60.0) -> np.ndarray:
    """True for packets that must NOT be learned from: the packet's host has Evidence (any layer) whose window covers it: Evidence is stamped at the end of its
    window, so packets from window_s + pad_s before the stamp to pad_s after it are hidden. `hosts`/`ts` are per packet (hosts from PacketAnomalyDetector.internal_host), `evidence` a list of common.schema.Evidence."""
    hosts, ts = np.asarray(hosts), np.asarray(ts, dtype=float)
    out = np.zeros(len(ts), dtype=bool)
    by_host: dict = {}
    for e in evidence:
        by_host.setdefault(e.host, []).append(e.ts)
    for h, times in by_host.items():
        m = hosts == h
        if not m.any():
            continue
        et = np.sort(np.asarray(times, dtype=float))
        t = ts[m]
        lo = np.searchsorted(et, t - pad_s, side="left")                 # an evidence time e hides packets in [e - window_s - pad_s, e + pad_s]
        hi = np.searchsorted(et, t + window_s + pad_s, side="right")      # i.e. packet time t is hidden when some e lies in [t - pad_s, t + window_s + pad_s]
        out[m] = hi > lo
    return out


class ConfirmedRecalibrator:
    """Refits on confirmed-clean rows only. `process(X, clean)` scores the chunk with the current model, then adds the rows marked clean to a
    buffer (the newest `window` of them). The model is out of date when more than `drift_factor` x the target false-alarm rate of the CONFIRMED-CLEAN
    buffer is flagged (a false-alarm rate measured on rows known to be clean), at least `min_gap` rows after the previous refit. A refit trains on
    the buffer (oldest 70%, tail 15%, newest 15% sets the threshold at the target rate). An attack is never learned unless someone confirms it clean."""

    def __init__(self, ens: AnomalyEnsemble, threshold: float, fpr: float = 0.01, names: list | None = None, window: int = 60_000,
                 min_rows: int = 20_000, min_gap: int = 50_000, drift_factor: float = 3.0):
        self.ens, self.thr, self.fpr, self.names = ens, float(threshold), fpr, names
        self.window, self.min_rows, self.min_gap, self.drift_factor = window, min_rows, min_gap, drift_factor
        self.buf: np.ndarray | None = None
        self.since = min_gap                      # rows since the last refit
        self.log: list[dict] = []
        self.seen = 0

    def process(self, X: np.ndarray, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        clean = np.asarray(clean, dtype=bool)
        scores = self.ens.score(X)
        thr_used = np.full(len(X), self.thr)
        if clean.any():
            add = X[clean]
            self.buf = add if self.buf is None else np.vstack([self.buf, add])[-self.window:]
        self.since += len(X)
        self.seen += len(X)
        if self.buf is not None and len(self.buf) >= self.min_rows and self.since >= self.min_gap:
            flagged = float((self.ens.score(self.buf) >= self.thr).mean())
            entry = {"at_row": self.seen, "flagged_share_of_clean": round(flagged, 4), "threshold": self.thr, "refit": False}
            if flagged > self.drift_factor * self.fpr:
                n = len(self.buf)
                a, b = int(0.70 * n), int(0.85 * n)
                new = AnomalyEnsemble(**self.ens.cfg).fit(self.buf[:a], self.buf[a:b], names=self.names)
                self.thr = threshold_at_fpr(new.score(self.buf[b:]), self.fpr)
                self.ens, self.since = new, 0
                entry.update(refit=True, new_threshold=self.thr)
            self.log.append(entry)
        return scores, thr_used

    def run(self, X: np.ndarray, clean: np.ndarray, chunk: int = 25_000) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        S, T = [], []
        for a in range(0, len(X), chunk):
            s, t = self.process(X[a:a + chunk], clean[a:a + chunk])
            S.append(s), T.append(t)
        return np.concatenate(S), np.concatenate(T), self.log


# ==== from anomaly/detector.py
# NIDS packet anomaly detector: features + autoencoder ensemble + threshold policy + per-host evidence.
#
#     det = PacketAnomalyDetector(fpr=0.01).fit(train_packets, calibration_packets)   # normal traffic only, in time order
#     score = det.process(packet)                                                     # one packet at a time (live)
#     scores = det.score_packets(packets)                                             # or a whole batch
#     evidence = det.evidence(packets, scores, window_s=60.0)                         # per (host, window) Evidence
#
# Threshold policy: the score that at most `fpr` of CALIBRATION packets (normal, held out from training) exceed.
# Evidence per (host, window) asks whether the number of flagged packets is higher than chance (binomial or, when the
# calibration windows show bursty false alarms, beta-binomial); see common.py.
# Feature statistics start empty after load(); call `warm(packets)` with recent normal traffic before scoring live packets.

def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PacketAnomalyDetector:
    def __init__(self, fpr: float = 0.01, window_s: float = 60.0, regularity: bool = False, **model_kw):
        self.regularity = regularity
        self.fpr = fpr
        self.window_s = window_s
        self.model_kw = model_kw
        self.features = PacketFeatures(regularity=regularity)
        self.ens: AnomalyEnsemble | None = None
        self.threshold: float | None = None
        self.mu: float = fpr
        self.rho: float = 0.0

    # ------------------------------------------------------------------------------------------------ host rule
    @staticmethod
    def internal_host(p) -> str:
        """The internal host a packet belongs to (common.py rule), or '' when it has none."""
        return pick_internal(p.src, p.dst)

    # ------------------------------------------------------------------------------------------------ training
    def fit(self, train_packets, calibration_packets) -> "PacketAnomalyDetector":
        train, calib = list(train_packets), list(calibration_packets)
        X_tr = self.features.run(train)
        X_ca = self.features.run(calib)                                    # statistics keep running: no cold start at calibration
        half = len(X_ca) // 2
        tail_part, thr_part = X_ca[:half], X_ca[half:]                     # the empirical tail and the threshold use different data
        kw = dict(self.model_kw)
        two = kw.pop("views", 1) == 2
        self.ens = (TwoViewEnsemble if two else AnomalyEnsemble)(**kw).fit(X_tr, tail_part, names=feature_names(regularity=self.regularity))
        s_thr = self.ens.score(thr_part)
        self.calib_scores = s_thr                                            # kept so a drift correction can compare later scores with these
        self.threshold = threshold_at_fpr(s_thr, self.fpr)
        s_all = self.ens.score(X_ca)                                       # burstiness of false alarms on normal windows
        hosts = [self.internal_host(p) for p in calib]
        ts = np.array([p.ts for p in calib])
        keep = np.array([h != "" for h in hosts])
        flagged = s_all >= self.threshold
        counts = window_counts(np.array(hosts)[keep], ts[keep], flagged[keep], self.window_s).values()
        self.mu, self.rho, _ = fit_overdispersion(counts)
        return self

    # ------------------------------------------------------------------------------------------------ scoring
    def _need(self):
        if self.ens is None:
            raise RuntimeError("call fit() or load() first")

    def process(self, p) -> float:
        """Score one packet; packets must arrive in capture order."""
        self._need()
        return float(self.ens.score(self.features.update(p).astype(np.float32).reshape(1, -1))[0])      # float32 like the batch path, so both give the same steps of the tail score

    def warm(self, packets) -> None:
        """Feed normal packets to the statistics without scoring (after load, or to refresh state)."""
        for p in packets:
            self.features.update(p)

    def score_packets(self, packets) -> np.ndarray:
        self._need()
        return self.ens.score(self.features.run(packets))

    def flag(self, scores: np.ndarray, adaptive: bool = False) -> np.ndarray:
        """Packets whose score reaches the threshold. adaptive=True re-estimates the threshold as scoring goes on (anomaly/detector.py)."""
        scores = np.asarray(scores)
        return scores >= (adaptive_thresholds(scores, self.threshold, self.fpr) if adaptive else self.threshold)

    def evidence(self, packets, scores, window_s: float | None = None, min_score: float = 0.5, burst_aware: bool = True, adaptive: bool = False):
        """Evidence (layer 'packets') per (internal host, window). Packets with no internal host are ignored."""
        w = window_s or self.window_s
        hosts = np.array([self.internal_host(p) for p in packets])
        keep = hosts != ""
        ts = np.array([p.ts for p in packets])
        flagged = self.flag(scores, adaptive)
        rho = self.rho if burst_aware else 0.0
        return windowed_evidence("packets", hosts[keep], ts[keep], flagged[keep], max(self.mu, 1e-4) if rho > 0 else self.fpr,
                                 w, "packets", min_score, rho=rho)

    # ------------------------------------------------------------------------------------------------ save / load
    @staticmethod
    def _dump_ens(e, d: Path) -> dict:
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"nets": [n.state_dict() for n in e.nets],
                    "out_net": e.out_net.state_dict() if hasattr(e, "out_net") else None}, d / "weights.pt")
        np.savez(d / "arrays.npz", tails=getattr(e, "tails", np.zeros(0)), r_hi=e.r_hi.numpy() if hasattr(e, "r_hi") else np.zeros(0),
                 refs=getattr(e, "refs", np.zeros(0)))
        return {"cfg": e.cfg, "groups": [g.tolist() for g in e.groups], "prep": e.prep.state()}

    @staticmethod
    def _load_ens(m: dict, d: Path) -> AnomalyEnsemble:
        cfg = {k: v for k, v in m["cfg"].items() if k != "views"}
        e = AnomalyEnsemble(**cfg)
        e.prep = Prep.from_state(m["prep"])
        e.groups = [np.asarray(g) for g in m["groups"]]
        w = torch.load(d / "weights.pt", weights_only=True)                # tensors only: no pickled code
        hr = cfg["hidden_ratio"]
        e.nets = []
        for g, sd in zip(e.groups, w["nets"]):
            net = AE(len(g), hr)
            net.load_state_dict(sd)
            net.eval()
            e.nets.append(net)
        a = np.load(d / "arrays.npz")
        if w["out_net"] is not None:
            e.out_net = AE(len(e.groups), hr)
            e.out_net.load_state_dict(w["out_net"])
            e.out_net.eval()
            e.r_hi = torch.as_tensor(a["r_hi"])
        if len(a["tails"]):
            e.tails = a["tails"]
        if len(a["refs"]):
            e.refs = a["refs"]
        return e

    def save(self, directory) -> Path:
        self._need()
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        e = self.ens
        two = isinstance(e, TwoViewEnsemble)
        subs = {"a": self._dump_ens(e.a, d / "a"), "b": self._dump_ens(e.b, d / "b")} if two else {"main": self._dump_ens(e, d / "main")}
        files = [f"{k}/{n}" for k in subs for n in ("weights.pt", "arrays.npz")]
        if two:
            np.savez(d / "views.npz", ra=e.refs[0], rb=e.refs[1])
            files.append("views.npz")
        meta = {"fpr": self.fpr, "window_s": self.window_s, "threshold": self.threshold, "mu": self.mu, "rho": self.rho,
                "views": 2 if two else 1, "subs": subs, "n_features": self.features.n_features, "feature_names": feature_names(),
                "sha256": {f: _sha(d / f) for f in files}}
        (d / "meta.json").write_text(json.dumps(meta))
        return d

    @classmethod
    def load(cls, directory) -> "PacketAnomalyDetector":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        for name, digest in meta["sha256"].items():
            if _sha(d / name) != digest:
                raise ValueError(f"{name} failed its integrity check (changed since it was saved)")
        subs = meta["subs"]
        if meta["views"] == 2:
            e = TwoViewEnsemble(**{k: v for k, v in subs["a"]["cfg"].items() if k not in ("scaling", "views")})
            e.a, e.b = cls._load_ens(subs["a"], d / "a"), cls._load_ens(subs["b"], d / "b")
            v = np.load(d / "views.npz")
            e.refs = [v["ra"], v["rb"]]
            model_kw = {k: x for k, x in subs["a"]["cfg"].items() if k not in ("scaling", "views")}
            model_kw["views"] = 2
        else:
            e = cls._load_ens(subs["main"], d / "main")
            model_kw = dict(subs["main"]["cfg"])
        det = cls(meta["fpr"], meta["window_s"], **model_kw)
        det.ens, det.threshold, det.mu, det.rho = e, meta["threshold"], meta["mu"], meta["rho"]
        return det

    def score_continual(self, packets, chunk: int = 25_000, **kw):
        """Score packets in capture order with a model that refits itself when the traffic drifts (anomaly/detector.py).
        Returns (scores, thresholds in effect per packet, refit log). The saved model is left unchanged."""

        self._need()
        X = self.features.run(packets)
        sc = ContinualScorer(self.ens, self.threshold, self.fpr, names=feature_names(regularity=self.regularity), **kw)
        return sc.run(X, chunk)
