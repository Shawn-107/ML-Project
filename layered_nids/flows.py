"""Flow-feature helpers used for the NetFlow model: evaluation, the gradient-boosting wrapper and the NetFlow sample loader.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit

from layered_nids.common import calibration, threshold_at_fpr, DATA, REPORTS


# ==== from flows/evaluate.py
# Metrics for the flow candidates. Threshold = policy on VALIDATION Normal flows only; the official test set is used
# once, to report. Everything is reported next to its false-alarm rate (never accuracy alone).

TARGETS = (0.01, 0.03)
FOCUS = ("Fuzzers", "Reconnaissance")      # the two families the legacy model is weakest on


def evaluate_scores(s_val, y_val, s_test, y_test, cat_test, targets=TARGETS, calibrated: bool = True) -> dict:
    """Return headline numbers at each false-alarm policy. `s_val`/`y_val` set the threshold; test is only scored."""
    s_val, s_test = np.asarray(s_val, float), np.asarray(s_test, float)
    out = {"auc_test": float(roc_auc_score(y_test, s_test)), "auc_val": float(roc_auc_score(y_val, s_val))}
    if calibrated:
        out["calibration_test"] = calibration(y_test, s_test)
    for t in targets:
        thr = threshold_at_fpr(s_val[y_val == 0], t)
        flag = s_test >= thr
        pos, neg = y_test == 1, y_test == 0
        rec, fa = float(flag[pos].mean()), float(flag[neg].mean())
        out[f"fpr_{int(round(t * 100))}pct"] = {
            "threshold": thr, "accuracy": float((flag == pos).mean()), "recall": rec, "false_alarm_rate": fa,
            "balanced_accuracy": (rec + 1 - fa) / 2.0,
            "precision": float(pos[flag].mean()) if flag.any() else float("nan"),
            "flagged_by_family": {c: float(flag[cat_test == c].mean()) for c in sorted(set(cat_test)) if c != "Normal"},
        }
    return out


def mean_std(runs: list[dict]) -> dict:
    """Aggregate a list of evaluate_scores() dicts (e.g. several seeds) into mean +- std for the headline numbers."""
    def ms(vals):
        v = np.asarray(vals, float)
        return {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}

    out = {"auc_test": ms([r["auc_test"] for r in runs]), "auc_val": ms([r["auc_val"] for r in runs])}
    if "calibration_test" in runs[0]:
        out["brier"] = ms([r["calibration_test"]["brier"] for r in runs])
        out["ece"] = ms([r["calibration_test"]["ece"] for r in runs])
    for pol in [k for k in runs[0] if k.startswith("fpr_")]:
        out[pol] = {k: ms([r[pol][k] for r in runs]) for k in ("accuracy", "recall", "false_alarm_rate", "balanced_accuracy")}
        fams = runs[0][pol]["flagged_by_family"]
        out[pol]["flagged_by_family"] = {c: ms([r[pol]["flagged_by_family"][c] for r in runs]) for c in fams}
    return out


# ==== from flows/models.py
# Candidate improvements for the flow classifier. Each is a small wrapper with fit / score (attack score in [0, 1])
# so they can be blended, stacked and compared on identical splits.
#
#   HGB            - gradient boosting (sklearn HistGradientBoosting), binary attack/normal.
#   MultiClass     - 10-way classifier (Normal + 9 attack families) collapsed to attack score = 1 - P(Normal).
#   LogitStacker   - logistic regression over the logit of several model scores (a LEARNED blend instead of 0.5/0.5).
#   IsoNovelty     - isolation forest fitted on Normal flows only; high score = unlike Normal.
#   KMeansNovelty  - distance to the nearest K-Means centre of Normal flows (k chosen by silhouette, syllabus Unit 3).

def _logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class HGB:
    name = "gb"

    def __init__(self, seed: int = 0, max_iter: int = 300, lr: float = 0.08, l2: float = 1.0,
                 max_leaf_nodes: int = 31, min_samples_leaf: int = 20):
        self.m = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=lr, l2_regularization=l2,
                                                max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                                random_state=seed)

    def fit(self, X, y, cats=None, w=None):
        self.m.fit(X, y, sample_weight=w)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class RF:
    """Same settings as the legacy forest (150 trees, min leaf 2, balanced classes), but accepts sample weights."""
    name = "rf"

    def __init__(self, seed: int = 0, trees: int = 150):
        self.m = RandomForestClassifier(trees, min_samples_leaf=2, class_weight="balanced", n_jobs=2, random_state=seed)

    def fit(self, X, y, cats=None, w=None):
        self.m.fit(X, y, sample_weight=w)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class MultiClass:
    """kind='hgb' or 'rf'. Trained on the attack family labels; the attack score is 1 - P(Normal)."""

    def __init__(self, kind: str = "hgb", seed: int = 0, normal: str = "Normal"):
        self.kind, self.normal = kind, normal
        self.name = f"{kind}_multi"
        if kind == "hgb":
            self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, l2_regularization=1.0,
                                                    early_stopping=True, validation_fraction=0.1,
                                                    n_iter_no_change=15, random_state=seed)
        elif kind == "rf":
            self.m = RandomForestClassifier(150, min_samples_leaf=2, class_weight="balanced_subsample",
                                            n_jobs=2, random_state=seed)
        else:
            raise ValueError(kind)

    def fit(self, X, y=None, cats=None):
        if cats is None:
            raise ValueError("MultiClass needs the attack-family labels (cats)")
        self.m.fit(X, cats)
        self.i_normal = list(self.m.classes_).index(self.normal)
        return self

    def score(self, X):
        return 1.0 - self.m.predict_proba(X)[:, self.i_normal]

    def family_proba(self, X):
        return dict(zip(self.m.classes_, self.m.predict_proba(X).T))


class LogitStacker:
    """Learned combination of base-model scores. Fit on rows the base models did NOT train on."""
    name = "stack"

    def __init__(self, C: float = 1.0):
        self.m = LogisticRegression(C=C, max_iter=1000)

    def fit(self, S, y):
        self.m.fit(_logit(S), y)
        return self

    def score(self, S):
        return self.m.predict_proba(_logit(S))[:, 1]

    @property
    def weights(self):
        return self.m.coef_.ravel().tolist(), float(self.m.intercept_[0])


class IsoNovelty:
    name = "isoforest"

    def __init__(self, seed: int = 0, trees: int = 200):
        self.m = IsolationForest(n_estimators=trees, max_samples=4096, random_state=seed, n_jobs=2)

    def fit(self, X_normal):
        self.m.fit(X_normal)
        return self

    def score(self, X):
        return -self.m.score_samples(X)          # higher = more anomalous


class KMeansNovelty:
    name = "kmeans"

    def __init__(self, ks=(4, 8, 16, 32), seed: int = 0, sil_sample: int = 5000):
        self.ks, self.seed, self.sil_sample = ks, seed, sil_sample
        self.k_ = None

    def fit(self, X_normal):
        rng = np.random.default_rng(self.seed)
        sub = X_normal[rng.choice(len(X_normal), min(self.sil_sample, len(X_normal)), replace=False)]
        best = (-2.0, None)
        self.silhouettes_ = {}
        for k in self.ks:
            km = MiniBatchKMeans(k, random_state=self.seed, n_init=3, batch_size=2048).fit(X_normal)
            s = silhouette_score(sub, km.predict(sub))
            self.silhouettes_[k] = float(s)
            if s > best[0]:
                best = (s, km)
        self.k_, self.km = best[1].n_clusters, best[1]
        return self

    def score(self, X):
        return self.km.transform(X).min(axis=1)


# ==== from flows/netflow.py
# Flow model on NetFlow-style features that can ALSO be computed from live packets.
#
#    python -m layered_nids.flows  ->  reports/flows/netflow.json
#
# Data: NF-ToN-IoT-v2 (NetFlow v2 features from nProbe; the file on disk from the earlier project). Question: if we restrict the
# model to features a packet-to-flow builder can compute exactly from packets (so a CSV and a live capture go through the SAME model),
# how much detection do we lose compared with all 40 features, and how well does it find attack families it never saw?
#
# Protocol: a random sample of rows; exact duplicate feature rows removed; the split is BY SOURCE HOST (train / validation / test hosts
# are disjoint, so the model is tested on hosts it never saw); thresholds from validation benign flows; test scored once.
# Not claimed: that a live builder reproduces nProbe's flows exactly (flow timeouts and a few definitions are nProbe's own).

def _netflow_csv() -> Path:
    """NF-ToN-IoT v2 file: NIDS_NETFLOW_CSV, else data/netflow/NF-ToN-IoT-v2-test.csv, else the earlier project's copy if it exists on this machine."""
    import os
    env = os.environ.get("NIDS_NETFLOW_CSV")
    if env:
        return Path(env)
    local = DATA / "netflow" / "NF-ToN-IoT-v2-test.csv"
    old = Path(r"C:\ML project\data\crossds\nfton\NF-ToN-IoT-v2-test.csv")
    return local if local.exists() or not old.exists() else old


CSV = _netflow_csv()
ID_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]
LABELS = ["Label", "Attack"]
# Computable exactly from packet headers by definition (sizes, counts, flag union, TTL, window, ICMP type, duration, protocol, dst port):
PACKET_FEATURES = [
    "PROTOCOL", "L4_DST_PORT", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE"]


FLAG_BITS = {"FIN": 1, "SYN": 2, "RST": 4, "PSH": 8, "ACK": 16, "URG": 32}


def derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extra features computed ONLY from the packet-computable columns above (so a live builder can produce them exactly):
    the individual TCP flag bits (a tree cannot read them from the combined number), and simple ratios and rates."""
    out = pd.DataFrame(index=df.index)
    for col in ("TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"):
        v = df[col].to_numpy(dtype=np.int64)
        for name, bit in FLAG_BITS.items():
            out[f"{col}_{name}"] = ((v & bit) > 0).astype(np.float32)
    dur_s = np.maximum(df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64) / 1000.0, 1e-3)
    ip, op = df["IN_PKTS"].to_numpy(dtype=np.float64), df["OUT_PKTS"].to_numpy(dtype=np.float64)
    ib, ob = df["IN_BYTES"].to_numpy(dtype=np.float64), df["OUT_BYTES"].to_numpy(dtype=np.float64)
    out["in_bytes_per_pkt"] = ib / np.maximum(ip, 1)
    out["out_bytes_per_pkt"] = ob / np.maximum(op, 1)
    out["pkts_in_over_out"] = ip / (op + 1.0)
    out["bytes_in_over_out"] = ib / (ob + 1.0)
    out["pkts_per_s"] = (ip + op) / dur_s
    out["in_bytes_per_s"] = ib / dur_s
    out["out_bytes_per_s"] = ob / dur_s
    out["one_way"] = (op == 0).astype(np.float32)
    return out


def load_sample(frac: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keep = lambda i: i > 0 and rng.random() > frac          # row 0 is the header
    return pd.read_csv(CSV, skiprows=keep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.2, help="share of rows to read")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPORTS / "flows" / "netflow.json"))
    a = ap.parse_args(argv)
    t0 = time.time()
    df = load_sample(a.frac, a.seed)
    all_features = [c for c in df.columns if c not in ID_COLS + LABELS]
    n0 = len(df)
    df = df.drop_duplicates(subset=all_features + ["IPV4_SRC_ADDR"]).reset_index(drop=True)   # exact repeats from the same host
    print(f"rows read {n0:,}; after removing exact repeats {len(df):,}; attack share {df['Label'].mean():.3f}; hosts {df['IPV4_SRC_ADDR'].nunique()}", flush=True)

    groups = df["IPV4_SRC_ADDR"].to_numpy()
    tr_idx, rest = next(GroupShuffleSplit(1, train_size=0.7, random_state=a.seed).split(df, groups=groups))
    va_rel, te_rel = next(GroupShuffleSplit(1, train_size=0.5, random_state=a.seed).split(rest, groups=groups[rest]))
    va_idx, te_idx = rest[va_rel], rest[te_rel]
    assert not (set(groups[tr_idx]) & set(groups[te_idx])) and not (set(groups[tr_idx]) & set(groups[va_idx]))
    y, cat = df["Label"].to_numpy(), df["Attack"].to_numpy()
    print(f"hosts: train {len(set(groups[tr_idx]))}, validation {len(set(groups[va_idx]))}, test {len(set(groups[te_idx]))} (disjoint)", flush=True)

    out = {"rows": {"read": n0, "after_dedupe": len(df), "train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
           "attack_counts_test": {k: int(v) for k, v in pd.Series(cat[te_idx]).value_counts().items()}, "models": {}, "loao": {}}
    derived = derived_features(df)
    variants = (("all_40_features", all_features, None), ("packet_computable_24", PACKET_FEATURES, None),
                ("packet_computable_plus_derived", PACKET_FEATURES, derived))
    for name, cols, extra in variants:
        X = df[cols].to_numpy(dtype=np.float32)
        if extra is not None:
            X = np.hstack([X, extra.to_numpy(dtype=np.float32)])
        cols = list(cols) + ([] if extra is None else list(extra.columns))
        m = HGB(a.seed, max_iter=300).fit(X[tr_idx], y[tr_idx])
        sv, st = m.score(X[va_idx]), m.score(X[te_idx])
        r = evaluate_scores(sv, y[va_idx], st, y[te_idx], cat[te_idx])
        out["models"][name] = {"n_features": len(cols), **r}
        p1, p3 = r["fpr_1pct"], r["fpr_3pct"]
        print(f"{name:24s} test AUC {r['auc_test']:.4f} | 1%: recall {p1['recall']:.3f} (false alarms {p1['false_alarm_rate']:.4f}) | "
              f"3%: recall {p3['recall']:.3f} (false alarms {p3['false_alarm_rate']:.4f}) | brier {r['calibration_test']['brier']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        print("   flagged by attack at 3%:", {k: round(v, 3) for k, v in p3["flagged_by_family"].items()}, flush=True)

    # unseen attack families, packet-computable features only: train WITHOUT family A, test on A and on benign test hosts
    X = np.hstack([df[PACKET_FEATURES].to_numpy(dtype=np.float32), derived.to_numpy(dtype=np.float32)])   # best packet-computable variant
    from layered_nids.common import threshold_at_fpr
    for fam in sorted(set(cat) - {"Benign"}):
        trm = tr_idx[cat[tr_idx] != fam]
        vam = va_idx[cat[va_idx] != fam]
        if (cat[te_idx] == fam).sum() < 20:
            continue
        m = HGB(a.seed, max_iter=200).fit(X[trm], y[trm])
        thr = threshold_at_fpr(m.score(X[vam])[y[vam] == 0], 0.03)
        s_te = m.score(X[te_idx])
        is_f, is_b = cat[te_idx] == fam, y[te_idx] == 0
        out["loao"][fam] = {"n_test": int(is_f.sum()), "detected": float((s_te[is_f] >= thr).mean()), "false_alarm": float((s_te[is_b] >= thr).mean())}
        print(f"   unseen {fam:12s} n={int(is_f.sum()):6d} detected {out['loao'][fam]['detected']:.3f}  false alarms {out['loao'][fam]['false_alarm']:.3f}", flush=True)
    out["loao_mean_detected"] = float(np.mean([v["detected"] for v in out["loao"].values()]))
    out["wall_seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"unseen-family mean detection (packet-computable + derived features): {out['loao_mean_detected']:.3f}\nwrote {a.out}")


if __name__ == "__main__":
    main()
