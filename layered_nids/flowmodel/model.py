"""Data contract: the 11 raw inputs the final model needs (3 categorical + 8 numeric), chosen by forward selection.

(This file holds: contract, features, kmeans_np, models, thresholds, split, adapt, bundle, train, fit.)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==== from flowmodel/contract.py

CATEGORICAL = ["proto", "service", "state"]
NUMERIC = ["dbytes", "smean", "dload", "ackdat", "ct_src_dport_ltm", "sbytes", "dmean", "spkts"]
FEATURES = CATEGORICAL + NUMERIC
SCHEMA_VERSION = 2   # 2 = single gradient-boosting model (1 was the ANN + forest + boosting blend)
POLICIES = {"fpr_1pct": 0.01, "fpr_3pct": 0.03, "fpr_5pct": 0.05}   # target false-alarm rate on validation Normal flows
DEFAULT_POLICY = "fpr_3pct"
NOVELTY_TARGET = 0.01


# ==== from flowmodel/features.py
# Input validation and the single preprocessing used for training AND serving.

class SchemaError(ValueError):
    """Incoming flows do not match the data contract."""


def coerce(flows) -> pd.DataFrame:
    if isinstance(flows, pd.DataFrame):
        df = flows.copy()
    elif isinstance(flows, dict):
        df = pd.DataFrame([flows])
    elif isinstance(flows, (list, tuple)):
        if not flows or not all(isinstance(f, dict) for f in flows):
            raise SchemaError("flows must be a non-empty list of objects")
        df = pd.DataFrame(list(flows))
    else:
        raise SchemaError(f"unsupported input type: {type(flows).__name__}")
    if len(df) == 0:
        raise SchemaError("no flows given")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SchemaError(f"missing required fields: {missing}")
    df = df[FEATURES].copy()
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip().str.lower()
    try:
        df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as e:
        raise SchemaError(f"non-numeric value in a numeric field: {e}") from e
    v = df[NUMERIC].to_numpy(float)
    if not np.isfinite(v).all():
        raise SchemaError("numeric fields must be finite (no NaN/inf/empty values)")
    df[NUMERIC] = np.clip(v, 0, None)            # flow counters are never negative
    return df.reset_index(drop=True)


class Preprocessor:
    """one-hot categoricals (unseen categories ignored) + log1p + standard scaling, fitted on training rows only"""

    def fit(self, df):
        self.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[CATEGORICAL])
        self.sc = StandardScaler().fit(self._n(df))
        return self

    @staticmethod
    def _n(df):
        return np.log1p(np.clip(df[NUMERIC].to_numpy(float), 0, None))

    def transform(self, df):
        return np.hstack([self.oh.transform(df[CATEGORICAL]), self.sc.transform(self._n(df))]).astype(np.float32)


# ==== from flowmodel/kmeans_np.py

def _d2(X, C):
    return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]

class KMeansNP:
    """Plain numpy K-Means (k-means++ init, Lloyd iterations). sklearn's version is blocked by Windows policy."""
    def __init__(self, k, iters=50, seed=0, tol=1e-4):
        self.k, self.iters, self.seed, self.tol = k, iters, seed, tol
    def fit(self, X):
        rng = np.random.RandomState(self.seed); n = len(X)
        C = [X[rng.randint(n)]]
        for _ in range(1, self.k):
            d = np.maximum(_d2(X, np.array(C)).min(1), 0); C.append(X[rng.choice(n, p=d / d.sum())])
        C = np.array(C); prev = None
        for _ in range(self.iters):
            d = _d2(X, C); lab = d.argmin(1); inertia = d[np.arange(n), lab].sum()
            for j in range(self.k):
                m = lab == j
                if m.any(): C[j] = X[m].mean(0)
            if prev is not None and abs(prev - inertia) <= self.tol * prev: break
            prev = inertia
        self.centers_, self.inertia_ = C, inertia; return self
    def distance(self, X):
        return np.sqrt(np.maximum(_d2(X, self.centers_).min(1), 0))
    def predict(self, X):
        return _d2(X, self.centers_).argmin(1)

def silhouette(X, lab, n=4000, seed=0):
    rng = np.random.RandomState(seed); i = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ls = X[i], lab[i]; D = np.sqrt(np.maximum(_d2(Xs, Xs), 0)); s = []
    ks = np.unique(ls)
    if len(ks) < 2: return float('nan')
    for a in range(len(Xs)):
        same = ls == ls[a]; same[a] = False
        if not same.any(): continue
        A = D[a, same].mean(); B = min(D[a, ls == k].mean() for k in ks if k != ls[a])
        s.append((B - A) / max(A, B))
    return float(np.mean(s))


# ==== from flowmodel/models.py
# The model: gradient boosting (HistGradientBoosting). Settings were chosen on the held-out-cluster validation
# (final/reports/leakfree_unsw.json); in the comparison of all candidates it was the best single model across datasets.

def make_hgb(seed=0, fast=False):
    return HistGradientBoostingClassifier(max_iter=30 if fast else 300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=5.0, min_samples_leaf=20 if fast else 100,
                                          class_weight="balanced", early_stopping=True, random_state=seed)


def p1(model, X):
    return model.predict_proba(X)[:, 1]


# ==== from flowmodel/thresholds.py
# Threshold tuning on LABELLED flows from the user's own network (recalibration).

def labelled_threshold(scores, y, fpr_cap: float = 0.08, min_flows: int = 200, min_per_class: int = 20) -> float:
    """Best-accuracy threshold subject to a false-alarm cap on the labelled flows."""
    scores, y = np.asarray(scores, float), np.asarray(y)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    if len(y) < min_flows or n0 < min_per_class or n1 < min_per_class:
        raise ValueError(f"need >= {min_flows} labelled flows with >= {min_per_class} of each class "
                         f"(got {len(y)}: {n0} normal, {n1} attack)")
    best_t, best_acc = None, -1.0
    for t in np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 401))):
        pred = scores >= t
        if (pred & (y == 0)).sum() / n0 > fpr_cap:
            continue
        acc = float((pred == (y == 1)).mean())
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    if best_t is None:                      # even the strictest candidate exceeds the cap -> flag (almost) nothing
        best_t = float(np.nextafter(scores.max(), np.inf))
    return best_t


# ==== from flowmodel/split.py
# Leak-safe train/validation split: K-Means groups the flows and WHOLE clusters go to validation, so a near-copy of a training
# flow cannot sit in validation. Thresholds set there give false alarms close to the target (owner's earlier project).

class Prep:
    """One-hot for categoricals, signed log + standard scaling for numbers. Fitted on the rows given."""

    def __init__(self, cat, num):
        self.cat, self.num = list(cat), list(num)

    def _n(self, df):
        x = df[self.num].to_numpy(float)
        return np.sign(x) * np.log1p(np.abs(x))

    def _c(self, df):
        return df[self.cat].astype(str).apply(lambda s: s.str.strip().str.lower())

    def fit(self, df):
        self.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._c(df)) if self.cat else None
        self.sc = StandardScaler().fit(self._n(df))
        return self

    def transform(self, df):
        parts = [self.sc.transform(self._n(df))]
        if self.oh is not None:
            parts.insert(0, self.oh.transform(self._c(df)))
        return np.hstack(parts).astype(np.float32)


def grouped_split(df, cat, num, label="y", frac=0.2, k=60, seed=0):
    """Returns (train, val). `label` is the 0/1 column."""
    rng = np.random.RandomState(seed)
    Z = Prep(cat, num).fit(df).transform(df)
    km = KMeansNP(k, seed=seed).fit(Z[rng.permutation(len(Z))[:20000]])
    g = km.predict(Z)
    inval, tot = np.zeros(len(df), bool), 0
    for c in rng.permutation(k):
        m = g == c
        if tot + m.sum() > frac * len(df) * 1.15:
            continue
        inval |= m
        tot += int(m.sum())
        if tot >= frac * len(df):
            break
    return df[~inval].reset_index(drop=True), df[inval].reset_index(drop=True)


# ==== from flowmodel/adapt.py
# Label-free threshold adaptation (OPTIONAL, use with care).
# Idea: the alert threshold is set on a validation set. If your own traffic looks different, the false-alarm rate drifts away from the target.
# A domain classifier learns how your unlabelled flows differ from the validation flows; validation Normal flows that look like your traffic
# are weighted up, and the threshold is re-set on that weighted set. No labels of yours are used.
# Tested (final/reports/adapt_unsw.json, adapt_shift_more.json): false alarms moved closer to the target on UNSW and on one of two CIC test sets,
# did nothing on NSL-KDD and made one CIC set worse (new attack types look like a shift too). It is therefore opt-in and never applied silently.

MIN_FLOWS = 500
MAX_TARGET = 20000


def shift_weights(Xs, Xt, seed=0):
    """-> (weights for the rows of Xs, domain-classifier AUC; 0.5 means the two sets look alike)"""
    Z = np.vstack([Xs, Xt])
    dom = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    idx = np.random.RandomState(seed).permutation(len(Z))
    p = np.empty(len(Z))
    half = len(Z) // 2
    for a, c in ((idx[:half], idx[half:]), (idx[half:], idx[:half])):      # 2-fold cross-fitting, so a flow is never scored by a model that saw it
        p[c] = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed).fit(Z[a], dom[a]).predict_proba(Z[c])[:, 1]
    ps = np.clip(p[:len(Xs)], 1e-4, 1 - 1e-4)
    w = ps / (1 - ps) * (len(Xs) / len(Xt))
    return np.minimum(w, np.quantile(w, 0.99)), float(roc_auc_score(dom, p))


def weighted_threshold(scores, w, target):
    """score above which a weighted share `target` of the (Normal) flows lies"""
    o = np.argsort(scores)
    cs = np.cumsum(w[o]) / w.sum()
    k = np.searchsorted(cs, 1 - target)
    return float(np.asarray(scores)[o][min(k, len(o) - 1)])


# ==== from flowmodel/bundle.py
# Bundle = everything needed to serve; saved with a sha256 sidecar and a schema/version check.

log = logging.getLogger(__name__)
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "models" / "csv" / "unsw_flow_model.joblib"


@dataclass
class Bundle:
    prep: object
    model: object
    kmeans: object
    thresholds: dict
    novelty_threshold: float
    background: pd.DataFrame
    meta: dict
    adapt_ref: object = None          # validation features/scores used by Detector.adapt (None in older bundles)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _meta(path):
    return Path(path).with_suffix(".meta.json")


def save_bundle(b: Bundle, path=DEFAULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(b, tmp, compress=3)
    tmp.replace(path)
    meta = dict(b.meta, sha256=_sha(path), thresholds=b.thresholds, novelty_threshold=b.novelty_threshold)
    _meta(path).write_text(json.dumps(meta, indent=2, default=float))
    return path


def load_bundle(path=DEFAULT_PATH, verify=True) -> Bundle:
    """SECURITY: bundles are pickles - only load files you trained. The checksum detects corruption, not a malicious author."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model bundle not found: {path}")
    if verify:
        if not _meta(path).exists():
            raise RuntimeError(f"missing {_meta(path).name}; cannot verify bundle")
        if json.loads(_meta(path).read_text()).get("sha256") != _sha(path):
            raise RuntimeError("bundle checksum mismatch: file corrupted or modified after training")
    b = joblib.load(path)
    if b.meta.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"bundle schema v{b.meta.get('schema_version')} != code schema v{SCHEMA_VERSION}")
    if b.meta.get("sklearn") != sklearn.__version__:
        log.warning("bundle trained with scikit-learn %s, running %s", b.meta.get("sklearn"), sklearn.__version__)
    return b


# ==== from flowmodel/train.py
# Training: fit on the training split, set thresholds on the held-out-cluster validation split (never on test data).

def fpr_threshold(scores, y, target):
    neg = np.sort(np.asarray(scores)[np.asarray(y) == 0])
    return float(neg[int(np.clip((1 - target) * len(neg), 0, len(neg) - 1))])


def jitter(df, sigma, seed):
    """multiplicative log-normal measurement noise on the numeric inputs (robustness augmentation)"""
    out = df.copy()
    out[NUMERIC] = out[NUMERIC].to_numpy(float) * np.exp(np.random.RandomState(seed).normal(0, sigma, (len(out), len(NUMERIC))))
    return out


VOLUME = ["sbytes", "dbytes", "spkts", "dload"]    # traffic-volume inputs (packet sizes stay the same when a network is busier or quieter)


def scale_volume(df, factor):
    out = df.copy()
    out[VOLUME] = out[VOLUME].to_numpy(float) * factor
    return out


def train(tr: pd.DataFrame, va: pd.DataFrame, seed=0, fast=False, label="y", noise=None, volume=None) -> Bundle:
    """tr/va: frames with the FEATURES columns (lower-case categoricals) and a 0/1 label column.
    noise : optional tuple of sigmas; for each, a jittered copy of half the training rows is added to the fitting data.
    volume: optional tuple of factors; for each, a copy of half the training rows with the volume inputs multiplied by it is added."""
    pre = Preprocessor().fit(tr[FEATURES])
    extra = [jitter(tr.sample(frac=0.5, random_state=i), s, i) for i, s in enumerate(noise or ())]
    extra += [scale_volume(tr.sample(frac=0.5, random_state=100 + i), f) for i, f in enumerate(volume or ())]
    fit_df = pd.concat([tr] + extra, ignore_index=True) if extra else tr
    Xtr, Xv = pre.transform(fit_df[FEATURES]), pre.transform(va[FEATURES])
    ytr, yv = fit_df[label].to_numpy(), va[label].to_numpy()
    model = make_hgb(seed, fast).fit(Xtr, ytr)
    sv = p1(model, Xv)
    thresholds = {p: fpr_threshold(sv, yv, t) for p, t in POLICIES.items()}
    # K-Means novelty: a separate "unusual traffic" flag, not part of the alert decision
    Zn = Xtr[ytr == 0]
    Zn = Zn[np.random.RandomState(seed).permutation(len(Zn))[:6000]]
    sil = {k: silhouette(Zn, KMeansNP(k, seed=seed).fit(Zn).predict(Zn), n=1500) for k in ((3,) if fast else (4, 8, 12))}
    km = KMeansNP(max(sil, key=sil.get), seed=seed).fit(Zn)
    nov_thr = fpr_threshold(km.distance(Xv), yv, NOVELTY_TARGET)
    meta = dict(schema_version=SCHEMA_VERSION, model="gradient boosting (HistGradientBoosting)", trained_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                features=FEATURES, default_policy=DEFAULT_POLICY, n_train=len(tr), n_val=len(va), fast=fast,
                noise_augmentation=list(noise) if noise else None, volume_augmentation=list(volume) if volume else None, n_trees=int(model.n_iter_),
                kmeans_k=int(km.k), kmeans_silhouette={int(k): float(v) for k, v in sil.items()},
                val_auc=float(roc_auc_score(yv, sv)), train_auc=float(roc_auc_score(ytr[:30000], p1(model, Xtr[:30000]))))
    bg = tr[tr[label] == 0][FEATURES].sample(min(200, int((tr[label] == 0).sum())), random_state=seed).reset_index(drop=True)
    ref = dict(X=Xv.astype(np.float32), normal=(yv == 0), scores=sv.astype(np.float32))   # validation reference for Detector.adapt (no labels are kept beyond the normal flag)
    return Bundle(pre, model, km, thresholds, nov_thr, bg, meta, ref)


# ==== from flowmodel/fit.py
# Train the flow model on the cleaned UNSW-NB15 official training data (legacy `nids` splits), cluster-grouped validation.
#
# python -m layered_nids.flowmodel.model        # saves models/csv/unsw_flow_model.joblib (+ .meta.json with SHA-256)

def load_frames():
    """(train, validation, test) frames: legacy cleaned splits; train+validation are re-split by whole K-Means clusters."""
    from nids.config import BINARY, CATEGORICAL, CONTINUOUS, Config
    from nids.data import load_splits
    sp = load_splits(Config())
    for d in (sp.train, sp.val, sp.test):
        d["y"] = d["label"]
    tr, va = grouped_split(pd.concat([sp.train, sp.val], ignore_index=True), CATEGORICAL, CONTINUOUS + BINARY)
    return tr, va, sp.test.reset_index(drop=True)


def fit_and_save(path=DEFAULT_PATH, seed: int = 0):
    t0 = time.time()
    tr, va, te = load_frames()
    b = train(tr, va, seed=seed)
    save_bundle(b, path)
    p = p1(b.model, b.prep.transform(te[FEATURES]))
    y = te["y"].to_numpy()
    print(f"trained in {time.time() - t0:.0f}s on {len(tr):,} rows (validation {len(va):,}); test AUC {roc_auc_score(y, p):.4f}")
    for name, thr in b.thresholds.items():
        f = p >= thr
        print(f"  {name}: threshold {thr:.3f} | accuracy {(f == (y == 1)).mean():.3f} recall {f[y == 1].mean():.3f} false alarms {f[y == 0].mean():.3f}")
    return b


if __name__ == "__main__":
    # run through the importable copy, so the saved model records layered_nids.flowmodel.model.<Class> (not __main__.<Class>)
    import layered_nids.flowmodel.model as _m
    _m.fit_and_save()
