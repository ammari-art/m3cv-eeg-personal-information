#!/usr/bin/env python3
"""
eeg_auth_m3cv.py - Experiments for:
"A Lightweight Few-Channel EEG Authentication Framework with Genetic Channel
Selection and Anomaly-Based Anti-Spoofing: A Cross-Session Study on M3CV"

Run on Kaggle (competition: eeg-biometric-competition) or locally:
    python eeg_auth_m3cv.py --root /kaggle/input/eeg-biometric-competition --out results
Quick smoke test (few subjects, 1 fold, 1 seed):
    python eeg_auth_m3cv.py --root ... --out results_dbg --max-subjects 15 --folds 1 --seeds 0 --epochs 5

Expected layout under --root (searched recursively):
    Enrollment_Info.csv, Calibration_Info.csv, Testing_Info.csv
    Enrollment/<EpochID>.mat, Calibration/<EpochID>.mat, Testing/<EpochID>.mat
Each .mat holds 'epoch_data' = (channels x samples), first 64 rows = EEG at 250 Hz.

Outputs (one CSV per paper table) in --out:
    table3_channels.csv, table4_selection.csv, table5_models.csv,
    table6_paradigms.csv, table7_pad.csv, pad_iforest.csv, table8_ablation.csv,
    efficiency.csv, ga_subsets.csv, fig_det.png, fig_channels.png, testing_scores.csv
"""
import argparse, copy, glob, json, os, random, re, time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import io as sio, signal, stats
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 250
WIN = 2 * FS          # 2-s windows
HOP = WIN // 2        # 50 % overlap
PTP_UV = 150.0        # artefact threshold (µV)
WIN_STRIDE = 1        # set from --window-stride; raise to trade data volume for RAM
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
MUSE = ["AF7", "AF8", "TP9", "TP10"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = None      # set from --root; used to look for a channel-label file


# ----------------------------------------------------------------------------- utils
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def eer(genuine, impostor):
    y = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    s = np.r_[genuine, impostor]
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i]), fpr, fnr, thr


def frr_at_far(fpr, fnr, far):
    ok = fpr <= far
    return float(fnr[ok].min()) if ok.any() else 1.0


def bootstrap_ci(per_subj_vals, n=1000, rng=None):
    rng = rng or np.random.default_rng(0)
    v = np.asarray(per_subj_vals)
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ----------------------------------------------------------------------------- data
def find(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def col(df, key):
    for c in df.columns:
        if key in c.lower():
            return c
    return None


def load_info(root, subset):
    df = pd.read_csv(find(root, f"{subset}_Info.csv"))
    meta = {"id": col(df, "epoch"), "subj": col(df, "subject"), "task": col(df, "task")}
    folder = os.path.dirname(find(root, f"{subset}_Info.csv"))
    d = os.path.join(folder, subset)
    if not os.path.isdir(d):
        d = os.path.dirname(glob.glob(os.path.join(root, "**", subset, "*.mat"), recursive=True)[0])
    return df, meta, d


def channel_names():
    """Try TorchEEG's M3CV constants; else channels.txt next to this script."""
    try:
        from torcheeg.datasets.constants.personal_identification import m3cv as C
        for name in dir(C):
            if "CHANNEL_LIST" in name:
                return list(getattr(C, name))
        for name in dir(C):
            if "LOCATION_DICT" in name:
                return list(getattr(C, name).keys())
    except Exception:
        pass
    base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    p = os.path.join(base, "channels.txt")
    if os.path.exists(p):
        return [l.strip() for l in open(p) if l.strip()]
    # Last resort: scan the dataset for a small file that lists electrode labels.
    probe = {"FP1", "FPZ", "FP2", "CZ", "PZ", "OZ", "TP9", "TP10", "AF7", "AF8"}
    for f in glob.glob(os.path.join(DATA_ROOT or "", "**", "*.*"), recursive=True):
        if os.path.splitext(f)[1].lower() not in (".m", ".txt", ".csv", ".loc", ".locs", ".ced"):
            continue
        try:
            if os.path.getsize(f) > 200_000:
                continue
            txt = open(f, errors="ignore").read()
        except OSError:
            continue
        toks = re.findall(r"[A-Za-z]{1,2}[0-9z]{1,2}", txt)
        hits = {t.upper() for t in toks} & probe
        if len(hits) >= 5:
            seen, out = set(), []
            for t in toks:
                u = t.upper()
                if u not in seen:
                    seen.add(u); out.append(t)
            if len(out) >= 64:
                print(f"Channel names read from {os.path.basename(f)}")
                return out[:64]
    print("WARNING: channel names unavailable; Muse layout comparison will be skipped.")
    return None


_b, _a = signal.butter(4, [1, 40], btype="band", fs=FS)
_bn, _an = signal.iirnotch(50, 30, fs=FS)
_SOS_ALPHA = signal.butter(4, [8, 13], "band", fs=FS, output="sos")


def preprocess(x, car, stride=1):
    """x: (64, T) -> list of windows (64, WIN). stride>1 keeps every stride-th window,
    which cuts memory: stride 2 = no overlap, stride 4 = a window every 4 s."""
    x = x[:64].astype(np.float64)
    x = signal.filtfilt(_b, _a, x, axis=1)
    x = signal.filtfilt(_bn, _an, x, axis=1)
    if car:
        x = x - x.mean(0, keepdims=True)
    out = []
    for s in range(0, x.shape[1] - WIN + 1, HOP * stride):
        out.append(x[:, s:s + WIN])
    return out


def iter_epochs(root, subset, subjects=None, max_per_subj=None):
    df, m, d = load_info(root, subset)
    if subjects is not None and m["subj"]:
        df = df[df[m["subj"]].isin(subjects)]
    if max_per_subj and m["subj"]:
        df = df.groupby(m["subj"]).head(max_per_subj)
    for _, r in df.iterrows():
        f = os.path.join(d, f"{r[m['id']]}.mat")
        if not os.path.exists(f):
            continue
        x = sio.loadmat(f)["epoch_data"]
        yield (r[m["id"]], r[m["subj"]] if m["subj"] else None,
               r[m["task"]] if m["task"] else "all", x)


def ar_coefs(x, p=6):
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + p] / len(x)
    R = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)])
    try:
        return np.linalg.solve(R + 1e-8 * np.eye(p), r[1:p + 1])
    except np.linalg.LinAlgError:
        return np.zeros(p)


def fast_features(w):
    """w: (C, WIN) -> (C, 11) log band power (5) + AR(6)."""
    f, p = signal.welch(w, fs=FS, nperseg=FS, axis=1)
    bp = np.stack([np.log(p[:, (f >= lo) & (f < hi)].mean(1) + 1e-12) for lo, hi in BANDS], 1)
    ar = np.stack([ar_coefs(c) for c in w])
    return np.concatenate([bp, ar], 1).astype(np.float32)


def build(root, subset, subjects, chans, car, keep_feats, max_per_subj, stride=None):
    """Returns dict with windows for `chans` (N, k, WIN), labels, epoch ids, tasks, and
    optionally 64-ch fast features (N, 64, 11). Artefact rejection on chosen chans."""
    if stride is None:                      # 64-ch runs are memory-heavy: thin them out
        stride = 4 if (chans is None or len(chans) > 8) else WIN_STRIDE
    X, F64, y, ep, tk = [], [], [], [], []
    for eid, sid, task, x in iter_epochs(root, subset, subjects, max_per_subj):
        for w in preprocess(x, car, stride):
            sub = w[chans] if chans is not None else w
            if np.ptp(sub, axis=1).max() > PTP_UV:
                continue
            if keep_feats:
                F64.append(fast_features(w))
            if chans is not None:
                z = (sub - sub.mean(1, keepdims=True)) / (sub.std(1, keepdims=True) + 1e-6)
                X.append(z.astype(np.float16))      # half precision halves RAM
            y.append(sid); ep.append(eid); tk.append(task)
    out = {"y": np.array(y), "ep": np.array(ep), "task": np.array(tk)}
    if X:
        out["X"] = np.stack(X)
    if F64:
        out["F64"] = np.stack(F64)
    return out


# ----------------------------------------------------------------------------- GA (RQ1)
def lda_eer(Ftr, ytr, Fva, yva):
    sc = StandardScaler().fit(Ftr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Ftr), ytr)
    S = lda.decision_function(sc.transform(Fva))
    cls = list(lda.classes_)
    idx = np.array([cls.index(v) for v in yva])
    gen = S[np.arange(len(S)), idx]
    mask = np.ones_like(S, bool); mask[np.arange(len(S)), idx] = False
    return eer(gen, S[mask])[0]


def ga_select(F64, y, ep, k, rng, pop=40, gens=30, lam=0.02):
    # temporal-ish split of session-1 epochs: first half of each subject's epochs -> train
    tr = np.zeros(len(y), bool)
    for s in np.unique(y):
        eps = pd.unique(ep[y == s]); half = set(eps[: len(eps) // 2])
        tr |= (y == s) & np.isin(ep, list(half))
    cache = {}

    def fit(ind):
        key = tuple(sorted(ind))
        if key not in cache:
            A = F64[:, list(key)].reshape(len(F64), -1)
            cache[key] = 1 - lda_eer(A[tr], y[tr], A[~tr], y[~tr]) - lam * len(key) / 4
        return cache[key]

    def rand_ind():
        return list(rng.choice(64, k, replace=False))

    P = [rand_ind() for _ in range(pop)]
    for _ in range(gens):
        fits = [fit(i) for i in P]
        order = np.argsort(fits)[::-1]
        new = [P[order[0]], P[order[1]]]                         # elitism 2
        while len(new) < pop:
            a, b = [P[max(rng.choice(pop, 3), key=lambda j: fits[j])] for _ in range(2)]
            child = [a[i] if rng.random() < .5 else b[i] for i in range(k)] if rng.random() < .8 else list(a)
            child = list(dict.fromkeys(child))                   # repair duplicates
            while len(child) < k:
                c = int(rng.integers(64))
                if c not in child:
                    child.append(c)
            if rng.random() < .2:
                pos = int(rng.integers(k)); c = int(rng.integers(64))
                if c not in child:
                    child[pos] = c
            new.append(child)
        P = new
    best = max(P, key=fit)
    return sorted(int(c) for c in best), fit(best)


# ----------------------------------------------------------------------------- models (RQ2)
class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__(); self.f = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())
    def forward(self, x):
        return x * self.f(x.mean(-1)).unsqueeze(-1)


def dsconv(cin, cout, k):
    return nn.Sequential(nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin, bias=False),
                         nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.ELU(),
                         nn.AvgPool1d(4), nn.Dropout(0.25))


class LiteEEGID(nn.Module):
    def __init__(self, k, emb=128, use_se=True):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(k, 16, 25, padding=12, bias=False), nn.BatchNorm1d(16), nn.ELU(),
                               dsconv(16, 32, 15), dsconv(32, 64, 9))
        self.se = SE(64) if use_se else nn.Identity()
        self.emb = nn.Sequential(nn.Linear(128, emb), nn.BatchNorm1d(emb))
    def forward(self, x):
        h = self.se(self.f(x))
        h = torch.cat([h.mean(-1), h.std(-1)], 1)
        return F.normalize(self.emb(h), dim=1)


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018) with an embedding output."""
    def __init__(self, k, emb=128):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (k, 1), groups=8, bias=False), nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(0.25),
            nn.Conv2d(16, 16, (1, 16), padding=(0, 8), groups=16, bias=False), nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.25), nn.Flatten())
        with torch.no_grad():
            n = self.b(torch.zeros(1, 1, k, WIN)).shape[1]
        self.emb = nn.Linear(n, emb)
    def forward(self, x):
        return F.normalize(self.emb(self.b(x.unsqueeze(1))), dim=1)


class ArcFace(nn.Module):
    def __init__(self, emb, n, s=30.0, m=0.3):
        super().__init__(); self.W = nn.Parameter(torch.randn(n, emb) * 0.01); self.s, self.m = s, m
    def forward(self, z, y):
        cos = F.linear(z, F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        th = torch.acos(cos)
        tgt = torch.cos(th + self.m)
        oh = F.one_hot(y, cos.shape[1]).bool()
        return F.cross_entropy(self.s * torch.where(oh, tgt, cos), y)


def augment(x):
    sh = np.random.randint(-50, 51)
    x = torch.roll(x, sh, -1) * torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.9, 1.1)
    return x + 0.1 * torch.randn_like(x)        # SNR ~20 dB on z-scored data


def train_net(net, X, y, n_cls, epochs, use_arc=True, use_aug=True, bs=256):
    net = net.to(DEV)
    head = nn.Linear(128, n_cls).to(DEV)
    arc = ArcFace(128, n_cls).to(DEV)
    params = list(net.parameters()) + list(head.parameters()) + (list(arc.parameters()) if use_arc else [])
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, yt = torch.tensor(np.ascontiguousarray(X)), torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; xb, yb = Xt[b].to(DEV).float(), yt[b].to(DEV)
            if use_aug:
                xb = augment(xb)
            z = net(xb)
            loss = F.cross_entropy(head(z), yb) + (arc(z, yb) if use_arc else 0)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def embed(net, X, bs=1024):
    net = net.to(DEV).eval()
    return np.concatenate([net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(DEV)).cpu().numpy()
                           for i in range(0, len(X), bs)])


# ----------------------------------------------------------------------------- scoring
def trial_level(Z, y, ep):
    """Average window embeddings per epoch (trial)."""
    keys = pd.unique(ep)
    Zt = np.stack([Z[ep == k].mean(0) for k in keys])
    Zt /= np.linalg.norm(Zt, axis=1, keepdims=True) + 1e-9
    yt = np.array([y[ep == k][0] for k in keys])
    return Zt, yt, keys


def templates(Z, y):
    cls = np.unique(y)
    T = np.stack([Z[y == c].mean(0) for c in cls]); T /= np.linalg.norm(T, axis=1, keepdims=True)
    return cls, T


def verify_scores(Zp, yp, cls, T, impostor_mask=None):
    """Genuine: probe vs own template. Impostor: probe vs every other template,
    plus unseen-subject probes vs all templates (zero-effort open-set)."""
    S = Zp @ T.T
    idx = {c: i for i, c in enumerate(cls)}
    gen, imp, per_subj = [], [], defaultdict(lambda: ([], []))
    for i, (s, lab) in enumerate(zip(S, yp)):
        if lab in idx:
            gen.append(s[idx[lab]]); per_subj[lab][0].append(s[idx[lab]])
            o = np.delete(s, idx[lab]); imp.extend(o)
        else:
            imp.extend(s)
            for c, v in zip(cls, s):
                per_subj[c][1].append(v)
        if lab in idx:
            for c, v in zip(cls, s):
                if c != lab:
                    per_subj[c][1].append(v)
    return np.array(gen), np.array(imp), S, per_subj


def full_metrics(Zp, yp, cls, T, tau=None):
    gen, imp, S, per = verify_scores(Zp, yp, cls, T)
    e, thr, fpr, fnr, _ = eer(gen, imp)
    known = np.isin(yp, cls)
    pred = cls[S[known].argmax(1)]
    top5 = np.mean([yp[known][i] in cls[np.argsort(-S[known][i])[:5]] for i in range(known.sum())])
    per_eer = [eer(np.array(g), np.array(im))[0] for g, im in per.values() if len(g) and len(im)]
    return {"top1": float((pred == yp[known]).mean()), "top5": float(top5),
            "f1": float(f1_score(yp[known], pred, average="macro")),
            "eer": e, "far@frr5": float(fpr[np.argmin(np.abs(fnr - .05))]),
            "frr@far1": frr_at_far(fpr, fnr, .01), "frr@far0.1": frr_at_far(fpr, fnr, .001),
            "auc": float(roc_auc_score(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp])),
            "per_subject_eer": per_eer, "roc": (fpr, fnr)}


# ----------------------------------------------------------------------------- attacks + PAD (RQ3)
def attack(kind, Xt, Xother, rng):
    """Forged windows pass through the same per-window z-scoring as genuine input."""
    Xa = _attack(kind, Xt, Xother, rng)
    Xa = (Xa - Xa.mean(-1, keepdims=True)) / (Xa.std(-1, keepdims=True) + 1e-6)
    return Xa.astype(np.float16)


def _attack(kind, Xt, Xother, rng):
    Xt = np.asarray(Xt, np.float32); Xother = np.asarray(Xother, np.float32)
    """Xt: target windows (n, k, WIN); returns forged windows of same shape."""
    if kind == "A1":    # noisy replay: coloured (1/f) noise at 10 dB SNR + gain
        n = rng.standard_normal(Xt.shape); n = np.cumsum(n, -1); n -= n.mean(-1, keepdims=True)
        n *= np.sqrt(Xt.var(-1, keepdims=True) / (n.var(-1, keepdims=True) * 10))
        return (Xt + n) * rng.uniform(0.8, 1.2, (len(Xt), 1, 1))
    if kind == "A2":    # phase-randomised surrogate (Theiler 1992)
        Fx = np.fft.rfft(Xt, axis=-1)
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, Fx.shape)); ph[..., 0] = 1
        return np.fft.irfft(np.abs(Fx) * ph, n=Xt.shape[-1], axis=-1)
    if kind == "A3":    # multivariate AR(10) fitted on target, white-noise driven
        p, k = 10, Xt.shape[1]
        D = np.concatenate([w.T for w in Xt[:200]])                    # (T, k)
        Y = D[p:]; Z = np.concatenate([D[p - i - 1:-i - 1] for i in range(p)], 1)
        A, *_ = np.linalg.lstsq(Z, Y, rcond=None); res = Y - Z @ A; sd = res.std(0)
        out = np.zeros_like(Xt)
        for n in range(len(Xt)):
            buf = list(Xt[n, :, :p].T)
            for t in range(p, WIN + p):
                buf.append(np.concatenate(buf[-p:][::-1]) @ A + sd * rng.standard_normal(k))
            out[n] = np.array(buf[p:p + WIN]).T
        return out
    if kind == "A4":    # spectral morphing: other subject's window -> target's mean spectrum
        src = Xother[rng.choice(len(Xother), len(Xt))]
        Fs = np.fft.rfft(src, axis=-1)
        tgt = np.abs(np.fft.rfft(Xt, axis=-1)).mean(0, keepdims=True)
        return np.fft.irfft(tgt * np.exp(1j * np.angle(Fs)), n=WIN, axis=-1)
    raise ValueError(kind)


def integrity_features(X):
    """X: (n, k, WIN) -> (n, 12) signal-integrity statistics, averaged over channels."""
    X = np.asarray(X, np.float32)
    d1 = np.diff(X, axis=-1); d2 = np.diff(d1, axis=-1)
    act = X.var(-1); mob = np.sqrt(d1.var(-1) / (act + 1e-9)); comp = np.sqrt(d2.var(-1) / (d1.var(-1) + 1e-9)) / (mob + 1e-9)
    f, P = signal.welch(X, fs=FS, nperseg=FS, axis=-1); Pn = P / P.sum(-1, keepdims=True)
    sent = -(Pn * np.log(Pn + 1e-12)).sum(-1)
    kurt = stats.kurtosis(X, axis=-1); skew = stats.skew(X, axis=-1)
    zcr = (np.diff(np.sign(X), axis=-1) != 0).mean(-1); ll = np.abs(d1).mean(-1)
    m = (f >= 2) & (f <= 40); slope = np.polyfit(np.log(f[m]), np.log(P[..., m].reshape(-1, m.sum()).T + 1e-12), 1)[0].reshape(P.shape[:-1])
    a = P[..., (f >= 8) & (f < 13)].mean(-1); t = P[..., (f >= 4) & (f < 8)].mean(-1); at = np.log(a / (t + 1e-12))
    # bicoherence proxy: normalised third-order moment of the analytic envelope (quadratic phase coupling)
    env = np.abs(signal.hilbert(X, axis=-1)); bic = stats.skew(env, axis=-1)
    if X.shape[1] > 1:
        Xf = signal.sosfiltfilt(_SOS_ALPHA, X, axis=-1); iu = np.triu_indices(X.shape[1], 1)
        coh = np.array([np.corrcoef(w)[iu].mean() for w in Xf])
    else:
        coh = np.zeros(len(X))
    feats = [act, mob, comp, sent, kurt, skew, bic, zcr, ll, slope, at]
    return np.concatenate([np.stack([v.mean(1) for v in feats], 1), coh[:, None]], 1)


class PAD:
    def __init__(self, kind="maha"):
        self.kind, self.models = kind, {}
    def fit(self, Z, I, y):
        for c in np.unique(y):
            V = np.concatenate([Z[y == c], np.log(np.abs(I[y == c]) + 1e-6)], 1)
            if self.kind == "maha":
                lw = LedoitWolf().fit(V); self.models[c] = (lw.location_, lw.precision_)
            else:
                self.models[c] = IsolationForest(n_estimators=200, random_state=0).fit(V)
        return self
    def score(self, Z, I, claimed):
        V = np.concatenate([Z, np.log(np.abs(I) + 1e-6)], 1); out = np.empty(len(V))
        for i, (v, c) in enumerate(zip(V, claimed)):
            m = self.models[c]
            if self.kind == "maha":
                d = v - m[0]; out[i] = np.sqrt(d @ m[1] @ d)
            else:
                out[i] = -m.score_samples(v[None])[0]
        return out


# ----------------------------------------------------------------------------- baselines
def bp_features(X):
    X = np.asarray(X, np.float32)
    f, P = signal.welch(X, fs=FS, nperseg=FS, axis=-1)
    return np.concatenate([np.log(P[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in BANDS], 1)


def classical(model, Xtr, ytr, Xte, yte, ep_te, cls_known):
    A, B = bp_features(Xtr), bp_features(Xte)
    sc = StandardScaler().fit(A)
    clf = (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if model == "lda"
           else SVC(kernel="rbf", C=10, probability=True, random_state=0)).fit(sc.transform(A), ytr)
    t0 = time.perf_counter(); S = clf.decision_function(sc.transform(B)) if model == "lda" else clf.predict_proba(sc.transform(B))
    lat = (time.perf_counter() - t0) / len(B) * 1e3
    keys = pd.unique(ep_te); St = np.stack([S[ep_te == k].mean(0) for k in keys]); yt = np.array([yte[ep_te == k][0] for k in keys])
    cls = clf.classes_; idx = {c: i for i, c in enumerate(cls)}
    gen, imp = [], []
    for s, lab in zip(St, yt):
        if lab in idx:
            gen.append(s[idx[lab]]); imp.extend(np.delete(s, idx[lab]))
        else:
            imp.extend(s)
    known = np.isin(yt, cls)
    nparams = (clf.coef_.size + clf.intercept_.size) if model == "lda" else int(clf.support_vectors_.size)
    return {"top1": float((cls[St[known].argmax(1)] == yt[known]).mean()), "eer": eer(np.array(gen), np.array(imp))[0],
            "params": nparams, "latency_ms": lat}


def latency(net, k, reps=200):
    net = copy.deepcopy(net).cpu().eval()      # a copy: never move the training model
    torch.set_num_threads(1); x = torch.randn(1, k, WIN)
    with torch.no_grad():
        for _ in range(20): net(x)
        t0 = time.perf_counter()
        for _ in range(reps): net(x)
    torch.set_num_threads(os.cpu_count() or 1)
    return (time.perf_counter() - t0) / reps * 1e3


def macs(net, k):
    net = copy.deepcopy(net).cpu().eval()      # a copy: never move the training model
    tot = 0
    def hook(m, i, o):
        nonlocal tot
        if isinstance(m, nn.Conv1d):
            tot += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            tot += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    with torch.no_grad(): net(torch.randn(1, k, WIN))
    for h in hs: h.remove()
    return tot


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--max-subjects", type=int)
    ap.add_argument("--max-epochs-per-subject", type=int)
    ap.add_argument("--window-stride", type=int, default=1,
                    help="keep every N-th 2-s window (1 = 50%% overlap, 2 = no overlap, 4 = one per 4 s). "
                         "Raise it if the notebook runs out of RAM; 64-channel runs always use at least 4.")
    ap.add_argument("--skip-64ch", action="store_true",
                    help="omit the full-montage reference row (the single heaviest configuration)")
    ap.add_argument("--ga-json", help='reuse a previous seeded GA result, e.g. \'{"1":[20],"2":[8,55]}\'')
    ap.add_argument("--random-subsets", type=int, default=10,
                    help="random k=4 subsets for the Table 4 baseline (each one costs a full data build)")
    ap.add_argument("--score-testing", action="store_true",
                    help="also train on all subjects and score the blind Testing set for the leaderboard")
    ap.add_argument("--ga-runs", type=int, default=5); ap.add_argument("--skip-ga", action="store_true",
                    help="reuse ga_subsets.csv from a previous run")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global WIN_STRIDE, DATA_ROOT; WIN_STRIDE = max(1, a.window_stride); DATA_ROOT = a.root
    names = channel_names()
    if names:
        print("Channel order:", ", ".join(names[:8]), "...")
    ch_idx = {n.upper(): i for i, n in enumerate(names)} if names else {}
    muse = [ch_idx[c] for c in MUSE if c in ch_idx] if names else []

    df_c, mc, _ = load_info(a.root, "Calibration")
    df_e, me, _ = load_info(a.root, "Enrollment")
    # Competition split: Enrollment = session 1, 95 subjects (training + gallery).
    # Calibration = session 2, only 20 of those subjects (the labelled cross-session probes).
    # Testing = session 2, 86 subjects with hidden identities incl. 11 intruders (leaderboard only).
    enroll_subj = sorted(set(df_e[me["subj"]]))
    eval_subj = sorted(set(enroll_subj) & set(df_c[mc["subj"]]))
    if a.max_subjects:
        enroll_subj = sorted(set(enroll_subj[: a.max_subjects]) | set(eval_subj[: max(4, a.max_subjects // 4)]))
        eval_subj = [s for s in eval_subj if s in set(enroll_subj)][: max(4, a.max_subjects // 4)]
    known = enroll_subj                       # gallery = every enrolled subject
    print(f"{len(enroll_subj)} enrolled (session 1); {len(eval_subj)} with labelled session 2; device={DEV}")
    if len(eval_subj) < 8:
        print("WARNING: few cross-session subjects; EER confidence intervals will be wide.")

    # ---------------- GA on session-1 features (all known subjects; no session-2 data used)
    ga_path = os.path.join(a.out, "ga_subsets.csv")
    if a.ga_json:
        best_fixed = {int(k): v for k, v in json.loads(a.ga_json).items()}
        G = pd.DataFrame([{"k": k, "run": 0, "subset": json.dumps(v), "fitness": float("nan"),
                           "names": json.dumps([names[c] for c in v]) if names else ""}
                          for k, v in best_fixed.items()])
        G.to_csv(ga_path, index=False)
        print("Using supplied GA subsets (seeded GA reproduces these):", best_fixed)
    elif a.skip_ga and os.path.exists(ga_path):
        G = pd.read_csv(ga_path)
    else:
        print("Extracting 64-ch fast features from Enrollment ...")
        E = build(a.root, "Enrollment", enroll_subj, None, False, True, a.max_epochs_per_subject)
        # Diagnostic: the distributed data is re-referenced to TP9/TP10, so those two channels
        # carry mirrored (or near-zero) signal. Flag any channel with collapsed variance.
        v = E["F64"][:, :, :5].var(axis=(0, 2))
        diag = pd.DataFrame({"channel": names[:64] if names else range(64), "feature_variance": v})
        diag.to_csv(os.path.join(a.out, "channel_variance.csv"), index=False)
        flat = diag[diag.feature_variance < 0.05 * diag.feature_variance.median()]
        if len(flat):
            print("Channels with collapsed variance (likely the reference):\n", flat.to_string(index=False))
        rows = []
        for k in (1, 2, 3, 4):
            for r in range(a.ga_runs):
                sub, fit = ga_select(E["F64"], E["y"], E["ep"], k, np.random.default_rng(100 + r))
                rows.append({"k": k, "run": r, "subset": json.dumps(sub), "fitness": fit,
                             "names": json.dumps([names[c] for c in sub]) if names else ""})
                print(f"  GA k={k} run={r}: {sub} fitness={fit:.4f}")
        G = pd.DataFrame(rows); G.to_csv(ga_path, index=False)
        # random-subset baseline (k=4) with the same fast surrogate, for Table 4 context
        del E
    best = {k: json.loads(Counter(G[G.k == k].subset).most_common(1)[0][0]) for k in (1, 2, 3, 4)}
    if "E" in dir():
        pass
    freq = Counter(c for s in G.subset for c in json.loads(s))
    configs = {f"{k} (GA)": best[k] for k in (4, 3, 2, 1)}
    if not a.skip_64ch:
        configs = {"64 (all)": list(range(64)), **configs}
    if len(muse) == 4:
        configs["Muse-equivalent"] = muse

    # Folds rotate over the subjects that have a labelled session 2: each fold is held out of
    # training and enrolment and supplies unseen-impostor probes.
    a.folds = min(a.folds, len(eval_subj))
    folds = np.array_split(np.random.default_rng(0).permutation(eval_subj), a.folds)
    R = defaultdict(list)          # (table, row) -> list of metric dicts
    det = {}
    def write_tables(surrogate=None, rnd=None):
        """Write every CSV from whatever has been accumulated so far."""
        surrogate = surrogate or {}; rnd = rnd or []
        def ms(vals):
            v = np.array(vals, float); return f"{100 * v.mean():.2f} ± {100 * v.std():.2f}"

        t3 = []
        for cname, chans in configs.items():
            if cname == "Muse-equivalent": continue
            L = R[("t3", cname)]
            t3.append({"Channels": cname, "Electrodes": ", ".join(names[c] for c in chans) if names and len(chans) <= 4 else "",
                       "Top-1 (%)": ms([m["top1"] for m in L]), "Top-5 (%)": ms([m["top5"] for m in L]),
                       "EER (%)": ms([m["eer"] for m in L]), "FRR@FAR1% (%)": ms([m["frr@far1"] for m in L]),
                       "FRR@FAR0.1% (%)": ms([m["frr@far0.1"] for m in L]), "AUC": f"{np.mean([m['auc'] for m in L]):.4f}"})
        pd.DataFrame(t3).to_csv(os.path.join(a.out, "table3_channels.csv"), index=False)

        t4 = []
        ga_subj = np.concatenate([m["per_subject_eer"] for m in R[("t3", "4 (GA)")]])
        for nm, key in (("GA (proposed)", "4 (GA)"), ("Muse-equivalent", "Muse-equivalent")):
            L = R[("t3", key)]
            if not L: continue
            ps = np.concatenate([m["per_subject_eer"] for m in L])
            row = {"Strategy": nm, "Electrodes": ", ".join(names[c] for c in configs[key]) if names else str(configs[key]),
                   "EER LiteEEG-ID (%)": ms([m["eer"] for m in L]),
                   "95% CI": "[{:.2f}, {:.2f}]".format(*[100 * x for x in bootstrap_ci(ps)]),
                   "EER LDA surrogate (%)": f"{100 * surrogate.get(nm, np.nan):.2f}"}
            if nm != "GA (proposed)":
                n = min(len(ps), len(ga_subj)); w = stats.wilcoxon(ga_subj[:n], ps[:n])
                row["p vs GA (Wilcoxon)"] = f"{w.pvalue:.4g}"
                row["rank-biserial r"] = f"{1 - 2 * w.statistic / (n * (n + 1) / 2):.3f}"
            t4.append(row)
        t4.append({"Strategy": "Random (mean of 50)", "EER LDA surrogate (%)": f"{100 * np.mean(rnd):.2f} ± {100 * np.std(rnd):.2f}",
                   "p vs GA (one-sample, LDA)": f"{stats.wilcoxon(np.array(rnd) - surrogate.get('GA (proposed)', np.nan)).pvalue:.4g}"})
        pd.DataFrame(t4).to_csv(os.path.join(a.out, "table4_selection.csv"), index=False)
        # NOTE: apply Holm correction across the p-values of Table 4 when reporting.

        t5 = []
        for nm in ("Band power + LDA", "Band power + SVM (RBF)", "EEGNet-8,2", "LiteEEG-ID (proposed)"):
            L = R[("t5", nm)]
            if L:
                t5.append({"Model": nm, "Parameters": int(np.mean([m["params"] for m in L])), "Top-1 (%)": ms([m["top1"] for m in L]),
                           "EER (%)": ms([m["eer"] for m in L]), "CPU latency (ms/window)": f"{np.mean([m['latency_ms'] for m in L]):.2f}"})
        pd.DataFrame(t5).to_csv(os.path.join(a.out, "table5_models.csv"), index=False)

        t6 = defaultdict(dict)
        for (tb, key), L in R.items():
            if tb == "t6":
                task, mode = key.split("|"); t6[task][f"{mode} EER (%)"] = ms([m["eer"] for m in L])
        pd.DataFrame([{"Paradigm": t, **v} for t, v in t6.items()]).to_csv(os.path.join(a.out, "table6_paradigms.csv"), index=False)

        for tb, fn in (("t7", "table7_pad.csv"), ("iforest", "pad_iforest.csv")):
            rows = []
            for (t, an), L in R.items():
                if t == tb:
                    rows.append({"Attack": an, **{c.upper() + " (%)": ms([m[c] for m in L]) for c in ("apcer", "bpcer", "acer")},
                                 "Accepted by verifier alone (%)": ms([m["verifier_only"] for m in L])})
            if rows:
                D = pd.DataFrame(rows); D.to_csv(os.path.join(a.out, fn), index=False)

        full = R[("t8", "Full model")]
        base = np.mean([m["eer"] for m in full]) if full else np.nan
        t8 = []
        for nm in ("Full model", "- ArcFace loss (CE only)", "- Squeeze-excitation", "- Augmentation", "- Artefact rejection"):
            L = R[("t8", nm)]
            if L:
                t8.append({"Variant": nm, "EER (%)": ms([m["eer"] for m in L]),
                           "Δ EER (pp)": "" if nm == "Full model" else f"{100 * (np.mean([m['eer'] for m in L]) - base):+.2f}"})
        pd.DataFrame(t8).to_csv(os.path.join(a.out, "table8_ablation.csv"), index=False)

        if full:
            net = LiteEEGID(4)
            pd.DataFrame([{"parameters": sum(p.numel() for p in net.parameters()), "MACs (M)": macs(net, 4) / 1e6,
                           "size float32 (kB)": sum(p.numel() for p in net.parameters()) * 4 / 1024,
                           "CPU latency (ms/window)": np.mean([m["latency_ms"] for m in full])}]).to_csv(
                os.path.join(a.out, "efficiency.csv"), index=False)



    for seed in a.seeds:
        for fi, held in enumerate(folds):
            seed_all(seed); rng = np.random.default_rng(seed * 100 + fi)
            train_s = [s for s in enroll_subj if s not in set(held)]
            print(f"\n=== seed {seed} fold {fi}: train {len(train_s)} / held-out {len(held)} ===")
            for cname, chans in configs.items():
              try:
                car = cname.startswith("64")
                tr = build(a.root, "Enrollment", train_s, chans, car, False, a.max_epochs_per_subject)
                ca = build(a.root, "Calibration", eval_subj, chans, car, False, a.max_epochs_per_subject)
                # split calibration trials per subject: first half -> threshold tuning, second -> test
                tune = np.zeros(len(ca["y"]), bool)
                for s in np.unique(ca["y"]):
                    eps = pd.unique(ca["ep"][ca["y"] == s]); tune |= np.isin(ca["ep"], eps[: len(eps) // 2])
                te = {k: v[~tune] for k, v in ca.items()}; tu = {k: v[tune] for k, v in ca.items()}
                lab = {s: i for i, s in enumerate(train_s)}; ytr = np.array([lab[s] for s in tr["y"]])
                k = len(chans)
                variants = {"full": {}}
                if cname == "4 (GA)":
                    variants.update({"-arc": {"use_arc": False}, "-se": {"use_se": False},
                                     "-aug": {"use_aug": False}, "eegnet": {"eegnet": True}})
                for vname, opt in variants.items():
                    net = EEGNet(k) if opt.get("eegnet") else LiteEEGID(k, use_se=opt.get("use_se", True))
                    net = train_net(net, tr["X"], ytr, len(train_s), a.epochs,
                                    opt.get("use_arc", True), opt.get("use_aug", True))
                    Ztr, ytr_t, _ = trial_level(embed(net, tr["X"]), tr["y"], tr["ep"])
                    cls, T = templates(Ztr, ytr_t)
                    Zte, yte, ep_te = trial_level(embed(net, te["X"]), te["y"], te["ep"])
                    m = full_metrics(Zte, yte, cls, T)
                    m["params"] = sum(p.numel() for p in net.parameters())
                    m["latency_ms"] = latency(net, k)
                    if vname == "full":
                        R[("t3", cname)].append(m)
                        if cname == "4 (GA)":
                            m["macs"] = macs(net, k); R[("t5", "LiteEEG-ID (proposed)")].append(m)
                            R[("t8", "Full model")].append(m); det["LiteEEG-ID"] = m["roc"]
                            # per-paradigm EER (within task; templates from all tasks)
                            for t in np.unique(te["task"]):
                                sel = np.isin(ep_te, pd.unique(te["ep"][te["task"] == t]))
                                if sel.sum() > 5:
                                    R[("t6", f"{t}|within")].append(full_metrics(Zte[sel], yte[sel], cls, T))
                            # cross-task: templates from resting-state only
                            rest = [t for t in np.unique(tr["task"]) if "rest" in str(t).lower()]
                            if rest:
                                rsel = np.isin(tr["ep"], pd.unique(tr["ep"][np.isin(tr["task"], rest)]))
                                Zr, yr, _ = trial_level(embed(net, tr["X"][rsel]), tr["y"][rsel], tr["ep"][rsel])
                                cr, Tr = templates(Zr, yr)
                                for t in np.unique(te["task"]):
                                    if t in rest: continue
                                    sel = np.isin(ep_te, pd.unique(te["ep"][te["task"] == t]))
                                    if sel.sum() > 5:
                                        R[("t6", f"{t}|cross")].append(full_metrics(Zte[sel], yte[sel], cr, Tr))
                            # ---------- PAD (RQ3)
                            Zw_tr = embed(net, tr["X"]); I_tr = integrity_features(tr["X"])
                            # window-level threshold (PAD operates per window)
                            kn_w = np.isin(tu["y"], cls); Zu = embed(net, tu["X"][kn_w]); Su = Zu @ T.T
                            iu = np.searchsorted(cls, tu["y"][kn_w]); gu = Su[np.arange(len(Su)), iu]
                            mu = np.ones_like(Su, bool); mu[np.arange(len(Su)), iu] = False
                            tau = eer(gu, Su[mu])[1]
                            for kind in ("maha", "iforest"):
                                pad = PAD(kind).fit(Zw_tr, I_tr, tr["y"])
                                kn = np.isin(tu["y"], cls)
                                g_tu = pad.score(embed(net, tu["X"][kn]), integrity_features(tu["X"][kn]), tu["y"][kn])
                                thr = np.percentile(g_tu, 95)
                                kt = np.isin(te["y"], cls); Xg = te["X"][kt]; yg = te["y"][kt]
                                Zg = embed(net, Xg); sg = (Zg * T[np.searchsorted(cls, yg)]).sum(1)
                                bpcer = float(np.mean((pad.score(Zg, integrity_features(Xg), yg) > thr) | (sg < tau)))
                                attacks = {}
                                uk = ~kt
                                if uk.any():   # zero-effort: unseen subject claims a random enrolled identity
                                    claim = rng.choice(cls, uk.sum()); attacks["Zero-effort (unseen subjects)"] = (te["X"][uk], claim)
                                for A in ("A1", "A2", "A3", "A4"):
                                    Xa, ca_ = [], []
                                    for c in rng.choice(cls, min(20, len(cls)), replace=False):
                                        src = te["X"][te["y"] == c][:30]
                                        if len(src) == 0: continue
                                        other = te["X"][te["y"] != c]
                                        Xa.append(attack(A, src, other, rng)); ca_ += [c] * len(src)
                                    attacks[{"A1": "A1 Noisy replay", "A2": "A2 Phase surrogate",
                                             "A3": "A3 AR synthesis", "A4": "A4 Spectral morphing"}[A]] = (np.concatenate(Xa).astype(np.float32), np.array(ca_))
                                for an, (Xa, cl) in attacks.items():
                                    Za = embed(net, Xa); sa = (Za * T[np.searchsorted(cls, cl)]).sum(1)
                                    pa = pad.score(Za, integrity_features(Xa), cl)
                                    acc_ver = float(np.mean(sa >= tau)); apcer = float(np.mean((sa >= tau) & (pa <= thr)))
                                    R[("t7" if kind == "maha" else "iforest", an)].append(
                                        {"apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2, "verifier_only": acc_ver})
                    elif vname == "eegnet":
                        R[("t5", "EEGNet-8,2")].append(m); det["EEGNet-8,2"] = m["roc"]
                    else:
                        R[("t8", {"-arc": "- ArcFace loss (CE only)", "-se": "- Squeeze-excitation",
                                  "-aug": "- Augmentation"}[vname])].append(m)
                if cname == "4 (GA)":
                    for mdl, nm in (("lda", "Band power + LDA"), ("svm", "Band power + SVM (RBF)")):
                        R[("t5", nm)].append(classical(mdl, tr["X"], tr["y"], te["X"], te["y"], te["ep"], train_s))
                    # ablation: no artefact rejection
                    global PTP_UV
                    old, PTP_UV = PTP_UV, np.inf
                    tr2 = build(a.root, "Enrollment", train_s, chans, False, False, a.max_epochs_per_subject)
                    ytr2 = np.array([lab[s] for s in tr2["y"]])
                    net = train_net(LiteEEGID(k), tr2["X"], ytr2, len(train_s), a.epochs)
                    PTP_UV = old
                    Ztr, yt2, _ = trial_level(embed(net, tr2["X"]), tr2["y"], tr2["ep"]); cls, T = templates(Ztr, yt2)
                    R[("t8", "- Artefact rejection")].append(full_metrics(*trial_level(embed(net, te["X"]), te["y"], te["ep"])[:2], cls, T))

              except Exception:
                import traceback
                print(f"!! configuration {cname} failed on seed {seed} fold {fi}; continuing\n",
                      traceback.format_exc(), flush=True)
            write_tables()      # checkpoint: every fold's results land on disk immediately
            print(f"--- tables written after seed {seed} fold {fi} ---", flush=True)

    # ---------------- random-subset baseline (cross-session, LDA on band power, 50 subsets)
    rnd = []
    rr = np.random.default_rng(7)
    print(f"Random-subset baseline: building the 64-channel set once for {a.random_subsets} subsets ...", flush=True)
    trA = build(a.root, "Enrollment", enroll_subj, list(range(64)), False, False, a.max_epochs_per_subject)
    caA = build(a.root, "Calibration", eval_subj, list(range(64)), False, False, a.max_epochs_per_subject)
    for _ in range(a.random_subsets):
        sub = sorted(rr.choice(64, 4, replace=False).tolist())
        rnd.append(classical("lda", trA["X"][:, sub], trA["y"], caA["X"][:, sub],
                             caA["y"], caA["ep"], known)["eer"])
    # GA and Muse under the same LDA surrogate, so the random comparison is like-for-like
    surrogate = {}
    for nm, sub in (("GA (proposed)", best[4]), ("Muse-equivalent", muse)):
        if len(sub) == 4:
            surrogate[nm] = classical("lda", trA["X"][:, sub], trA["y"], caA["X"][:, sub],
                                      caA["y"], caA["ep"], known)["eer"]
    del trA, caA

    write_tables(surrogate, rnd)

    # ---------------- figures
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from scipy.stats import norm
        fig, ax = plt.subplots(figsize=(5, 5))
        for nm, (fpr, fnr) in det.items():
            ok = (fpr > 1e-4) & (fnr > 1e-4); ax.plot(norm.ppf(fpr[ok]), norm.ppf(fnr[ok]), label=nm)
        t = [0.001, 0.01, 0.05, 0.2, 0.5]; ax.set_xticks(norm.ppf(t)); ax.set_xticklabels([f"{100*x:g}" for x in t])
        ax.set_yticks(norm.ppf(t)); ax.set_yticklabels([f"{100*x:g}" for x in t])
        ax.set_xlabel("False acceptance rate (%)"); ax.set_ylabel("False rejection rate (%)"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_det.png"), dpi=300)
        if names:
            try:
                import mne
                info = mne.create_info(names[:64], FS, "eeg"); info.set_montage("standard_1005", on_missing="ignore")
                v = np.array([freq.get(i, 0) for i in range(64)], float)
                fig, ax = plt.subplots(figsize=(4, 4)); mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="Blues")
                ax.set_title("GA selection frequency"); fig.savefig(os.path.join(a.out, "fig_channels.png"), dpi=300)
            except Exception as e:
                print("topomap skipped:", e)
        pd.DataFrame({"channel": names[:64] if names else range(64), "times_selected": [freq.get(i, 0) for i in range(64)]}).to_csv(
            os.path.join(a.out, "channel_frequency.csv"), index=False)
    except Exception as e:
        print("figures skipped:", e)

    # ---------------- blind Testing set: similarity of each trial to every enrolled template
    try:
        if not a.score_testing:
            raise RuntimeError("skipped (pass --score-testing to score the blind Testing set)")
        chans = best[4]
        tr = build(a.root, "Enrollment", known, chans, False, False, None)
        lab = {s: i for i, s in enumerate(known)}
        net = train_net(LiteEEGID(4), tr["X"], np.array([lab[s] for s in tr["y"]]), len(known), a.epochs)
        Ztr, ytr_t, _ = trial_level(embed(net, tr["X"]), tr["y"], tr["ep"]); cls, T = templates(Ztr, ytr_t)
        ts = build(a.root, "Testing", None, chans, False, False, None)
        Zt, _, keys = trial_level(embed(net, ts["X"]), ts["ep"], ts["ep"])
        S = Zt @ T.T
        out = pd.DataFrame(S, columns=[f"sim_{c}" for c in cls]); out.insert(0, "EpochID", keys)
        out.insert(1, "pred_subject", cls[S.argmax(1)]); out.insert(2, "max_sim", S.max(1))
        out.to_csv(os.path.join(a.out, "testing_scores.csv"), index=False)
        print("Map testing_scores.csv to the competition's sample_submission format for the leaderboard.")
    except Exception as e:
        print("Testing-set scoring skipped:", e)
    print("\nDone. Tables written to", a.out)


if __name__ == "__main__":
    main()
