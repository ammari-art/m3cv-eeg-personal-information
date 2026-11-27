#!/usr/bin/env python3
"""
stage3.py - experiments requested by the IJIES reviewers (paper 20267863).

Needs eeg_auth_m3cv.py (the framework, unchanged) in the same folder.

Prespecified revised protocol (replaces the run-3 protocol for every new table):
  * Folds: the 20 subjects with a labelled session 2 are permuted with seed 0 and split into
    5 folds of 4 (same permutation as run 3). In fold f, fold f is the TEST-UNKNOWN group and
    fold (f+1) mod 5 is the DEV-UNKNOWN group. Both are removed from training, from channel
    selection and from the gallery, so the gallery holds 87 identities and 12 subjects supply
    known cross-session probes.
  * Session 1 of every training subject is split by trial order: first 75 % -> training,
    channel selection and templates; last 25 % -> source-side validation (never trained on).
  * Session 2 (Calibration) of each subject is split by trial order: first half -> TUNE,
    second half -> TEST.
  * Windows: 2 s (500 samples) with a 1000-sample (4 s) hop for EVERY montage (stride 4), and
    artefact rejection (peak-to-peak > 150 uV) on all 64 channels, so every montage sees the
    same windows and trials. Reference: "none" = as distributed, "car" = common average of the
    64 channels, "ea" = as distributed + session-wise Euclidean alignment.
  * Channel selection is nested: the GA runs inside each fold on the training part only.
  * Thresholds are frozen before testing: tau_tgt from the TUNE half (labelled target data),
    tau_src from source validation of training subjects that are not eval subjects (source-only).

Jobs (each saved on completion; a re-run skips finished jobs):
  ga        nested GA per fold (k = 3, 4 by default)
  surr      LDA band-power surrogate per fold: nested GA vs 50 random subsets (k = 3 and 4),
            ANOVA top-k (Chen et al. 2026 style ranking), run-3 subsets, all 64 channels
  lite      LiteEEG-ID per seed x fold x montage x reference; cross-session, within-session
            (matched) and open-set probe sets; frozen thresholds; optional PAD with counts
  base      spectral baselines per fold: Chen-style rel-PSD + DE + log-var features and the
            published band-power features, with LDA / SVM / LR

Usage on Kaggle (GPU):
  python stage3.py --root /kaggle/input/<data> --out /kaggle/working/s3 --smoke   # 10 minutes
  python stage3.py --root /kaggle/input/<data> --out /kaggle/working/s3            # full, resumable
  python stage3.py --out /kaggle/working/s3 --report                                # tables
"""
import argparse, importlib.util, json, os, sys, time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import signal, stats


# ----------------------------------------------------------------------------- framework
def load_framework():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "eeg_auth_m3cv.py"), "/kaggle/working/eeg_auth_m3cv.py", "eeg_auth_m3cv.py"):
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("eeg_auth_m3cv", p)
            m = importlib.util.module_from_spec(spec); sys.modules["eeg_auth_m3cv"] = m
            spec.loader.exec_module(m); return m
    raise FileNotFoundError("eeg_auth_m3cv.py must sit next to stage3.py")


fw = None
WIN = 500
FS = 250
V3_GA = {1: [20], 2: [8, 55], 3: [1, 8, 55], 4: [30, 55, 59, 62]}
CHEN_BANDS = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- data cache
class Cache:
    """Raw filtered windows (n, 64, 500) float16 on disk + per-window metadata."""

    def __init__(self, d, tag):
        self.meta = pd.read_csv(os.path.join(d, f"{tag}_meta.csv"))
        n = len(self.meta)
        self.X = np.memmap(os.path.join(d, f"{tag}_X.f16"), np.float16, "r", shape=(n, 64, WIN))
        fp = os.path.join(d, f"{tag}_F64.f32")
        self.F64 = np.memmap(fp, np.float32, "r", shape=(n, 64, 11)) if os.path.exists(fp) else None


def build_cache(root, subset, subjects, d, stride, with_f64, max_epochs=None):
    tag = f"{subset}_s{stride}"
    if os.path.exists(os.path.join(d, f"{tag}_meta.csv")):
        return Cache(d, tag)
    log(f"building cache {tag} ...")
    os.makedirs(d, exist_ok=True)
    fx = open(os.path.join(d, f"{tag}_X.f16.part"), "wb")
    ff = open(os.path.join(d, f"{tag}_F64.f32.part"), "wb") if with_f64 else None
    rows, counts = [], []
    probe_cfgs = {"64": list(range(64)), **{f"v3GA{k}": v for k, v in V3_GA.items()}}
    order = defaultdict(int)
    for i, (eid, sid, task, x) in enumerate(fw.iter_epochs(root, subset, subjects, max_epochs)):
        ws = fw.preprocess(x, False, 1)                      # every 250-sample hop
        ptp = np.array([np.ptp(w, axis=1) for w in ws]) if ws else np.zeros((0, 64))
        # retained-window counts as run 3 would have seen them (per-config rejection)
        for cname, ch in probe_cfgs.items():
            for st in (1, 2, 4):
                sel = ptp[::st]
                counts.append({"subset": subset, "subj": sid, "epoch": eid, "task": task,
                               "config": cname, "stride": st, "windows": len(sel),
                               "kept": int((sel[:, ch].max(1) <= fw.PTP_UV).sum()) if len(sel) else 0})
        r = order[sid]; order[sid] += 1
        for j in range(0, len(ws), stride):
            if ptp[j].max() > fw.PTP_UV:                    # common rejection on all 64 channels
                continue
            fx.write(ws[j].astype(np.float16).tobytes())
            if ff is not None:
                ff.write(fw.fast_features(ws[j]).astype(np.float32).tobytes())
            rows.append({"epoch": eid, "subj": sid, "task": task, "trial_rank": r})
        if i % 500 == 0:
            log(f"  {subset}: {i} epochs, {len(rows)} windows kept")
    fx.close()
    os.replace(os.path.join(d, f"{tag}_X.f16.part"), os.path.join(d, f"{tag}_X.f16"))
    if ff is not None:
        ff.close(); os.replace(os.path.join(d, f"{tag}_F64.f32.part"), os.path.join(d, f"{tag}_F64.f32"))
    pd.DataFrame(counts).to_csv(os.path.join(d, f"{subset}_retained_counts.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(d, f"{tag}_meta.csv"), index=False)
    return Cache(d, tag)


def split_parts(meta, frac, a, b):
    """Label each window by trial order within subject: first `frac` of trials -> a, rest -> b."""
    part = np.empty(len(meta), object)
    for s, g in meta.groupby("subj", sort=False):
        eps = pd.unique(g.epoch)
        n = max(1, int(np.floor(len(eps) * frac))) if len(eps) > 1 else len(eps)
        first = set(eps[:n])
        part[g.index] = np.where(g.epoch.isin(first), a, b)
    return part


# ----------------------------------------------------------------------------- inputs
def ea_matrix(X, rows, chans, ref, chunk=4096):
    R = np.zeros((len(chans), len(chans)))
    for i in range(0, len(rows), chunk):
        w = raw_windows(X, rows[i:i + chunk], chans, ref)
        R += np.einsum("nct,ndt->cd", w, w) / WIN
    R /= max(1, len(rows))
    e, V = np.linalg.eigh(R + 1e-9 * np.eye(len(chans)))
    return (V / np.sqrt(np.maximum(e, 1e-12))) @ V.T


def raw_windows(X, rows, chans, ref):
    w = np.asarray(X[rows], np.float32)
    if ref == "car":
        w = w - w.mean(1, keepdims=True)
    return w[:, chans]


def make_input(X, rows, chans, ref, P=None, chunk=4096, want_raw=False):
    out = np.empty((len(rows), len(chans), WIN), np.float16)
    raw = np.empty((len(rows), len(chans), WIN), np.float32) if want_raw else None
    for i in range(0, len(rows), chunk):
        w = raw_windows(X, rows[i:i + chunk], chans, "car" if ref == "car" else "none")
        if P is not None:
            w = np.einsum("cd,ndt->nct", P, w)
        if want_raw:
            raw[i:i + len(w)] = w
        out[i:i + len(w)] = ((w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-6)).astype(np.float16)
    return (out, raw) if want_raw else out


def zscore(w):
    w = np.asarray(w, np.float32)
    return ((w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-6)).astype(np.float16)


# ----------------------------------------------------------------------------- metrics
def score_parts(S, y, cls):
    idx = {c: i for i, c in enumerate(cls)}
    known = np.array([v in idx for v in y])
    gen, imp_k, imp_u = [], [], []
    for s, lab, kn in zip(S, y, known):
        if kn:
            j = idx[lab]; gen.append(s[j]); imp_k.append(np.delete(s, j))
        else:
            imp_u.append(s)
    gen = np.array(gen)
    imp_k = np.concatenate(imp_k) if imp_k else np.zeros(0)
    imp_u = np.concatenate(imp_u) if imp_u else np.zeros(0)
    return gen, imp_k, imp_u, known


def vmetrics(S, y, cls):
    gen, imp_k, imp_u, known = score_parts(S, y, cls)
    imp = np.r_[imp_k, imp_u]
    out = {"n_genuine": len(gen), "n_impostor_enrolled": len(imp_k), "n_impostor_unknown": len(imp_u),
           "n_probe_trials_known": int(known.sum()), "n_probe_trials_unknown": int((~known).sum())}
    if len(gen) < 2 or len(imp) < 2:
        return out
    e, thr, fpr, fnr, _ = fw.eer(gen, imp)
    Sk, yk = S[known], y[known]
    order = np.argsort(-Sk, 1)
    out.update({"eer": e, "eer_threshold": thr,
                "auc": float(fw.roc_auc_score(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp])),
                "frr@far1_sweep": fw.frr_at_far(fpr, fnr, .01), "frr@far0.1_sweep": fw.frr_at_far(fpr, fnr, .001),
                "top1": float((cls[order[:, 0]] == yk).mean()),
                "top5": float(np.mean([yk[i] in cls[order[i, :5]] for i in range(len(yk))]))})
    return out


def thresholds(S, y, cls):
    gen, imp_k, imp_u, _ = score_parts(S, y, cls)
    imp = np.r_[imp_k, imp_u]
    if len(gen) < 2 or len(imp) < 2:
        return {}
    return {"eer": float(fw.eer(gen, imp)[1]), "far1": float(np.quantile(imp, 0.99)),
            "far0.1": float(np.quantile(imp, 0.999))}


def frozen(S, y, cls, taus, prefix):
    gen, imp_k, imp_u, _ = score_parts(S, y, cls)
    imp = np.r_[imp_k, imp_u]
    out = {}
    for name, t in taus.items():
        out[f"{prefix}_{name}_far"] = float((imp >= t).mean()) if len(imp) else np.nan
        out[f"{prefix}_{name}_frr"] = float((gen < t).mean()) if len(gen) else np.nan
        out[f"{prefix}_{name}_far_unknown"] = float((imp_u >= t).mean()) if len(imp_u) else np.nan
    return out


def open_set(S_dev_unk, S_known, y_known, S_unk, cls, prefix, fpirs=(0.01, 0.05, 0.10)):
    out = {}
    if len(S_dev_unk) == 0 or len(S_known) == 0:
        return out
    mdev = S_dev_unk.max(1)
    pred = cls[S_known.argmax(1)]; mk = S_known.max(1)
    mu = S_unk.max(1) if len(S_unk) else np.zeros(0)
    for p in fpirs:
        t = float(np.quantile(mdev, 1 - p))
        out[f"{prefix}_dir@fpir{int(p * 100)}"] = float(((pred == y_known) & (mk >= t)).mean())
        out[f"{prefix}_fpir_test@fpir{int(p * 100)}"] = float((mu >= t).mean()) if len(mu) else np.nan
    return out


# ----------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.a = a
        df_e, me, _ = fw.load_info(a.root, "Enrollment")
        df_c, mc, _ = fw.load_info(a.root, "Calibration")
        enroll = sorted(set(df_e[me["subj"]])); ev = sorted(set(enroll) & set(df_c[mc["subj"]]))
        if a.smoke:
            ev = ev[:10]; enroll = sorted(set(ev) | set([s for s in enroll if s not in ev][:10]))
        self.enroll, self.eval = enroll, ev
        self.folds = [list(f) for f in np.array_split(np.random.default_rng(0).permutation(ev), 5)]
        mx = 6 if a.smoke else None
        need_f64 = any(not os.path.exists(os.path.join(a.out, "ga", f"f{f}.json")) for f in a.folds)
        self.E = build_cache(a.root, "Enrollment", enroll, a.cache, a.stride, need_f64, mx)
        self.C = build_cache(a.root, "Calibration", ev, a.cache, a.stride, False, mx)
        self.E.meta["part"] = split_parts(self.E.meta, 0.75, "train", "val")
        self.C.meta["part"] = split_parts(self.C.meta, 0.5, "tune", "test")
        log(f"{len(enroll)} enrolled, {len(ev)} eval; cache: session 1 {len(self.E.meta)} windows, "
            f"session 2 {len(self.C.meta)} windows")

    def roles(self, f):
        test_unk = self.folds[f]; dev_unk = self.folds[(f + 1) % len(self.folds)]
        out = set(test_unk) | set(dev_unk)
        train = [s for s in self.enroll if s not in out]
        known = [s for s in self.eval if s not in out]
        return {"test_unknown": list(test_unk), "dev_unknown": list(dev_unk), "train": train,
                "known_eval": known, "train_noneval": [s for s in train if s not in set(self.eval)]}

    def rows(self, cache, subjects, part=None):
        m = cache.meta
        sel = m.subj.isin(subjects)
        if part is not None:
            sel &= m.part == part
        return np.flatnonzero(sel.values)

    def chans(self, cfg, f):
        if cfg == "64":
            return list(range(64))
        if cfg.startswith("v3GA"):
            return V3_GA[int(cfg[-1])]
        if cfg.startswith("GA"):
            g = json.load(open(self.path("ga", f"f{f}")))
            return g["selected"][str(int(cfg[2:]))]
        raise ValueError(cfg)

    def path(self, kind, key, ext="json"):
        d = os.path.join(self.a.out, kind); os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{key}.{ext}")


# ----------------------------------------------------------------------------- job: nested GA
def job_ga(ctx, f):
    R = ctx.roles(f); a = ctx.a
    rows = ctx.rows(ctx.E, R["train"], "train")
    F = np.asarray(ctx.E.F64[rows]); m = ctx.E.meta.iloc[rows]
    y, ep = m.subj.values, m.epoch.values
    runs, sel = [], {}
    for k in a.ga_ks:
        for r in range(a.ga_runs):
            sub, fit = fw.ga_select(F, y, ep, k, np.random.default_rng(100 + r), pop=a.ga_pop, gens=a.ga_gens)
            runs.append({"k": k, "run": r, "seed": 100 + r, "subset": sub, "fitness": float(fit)})
            log(f"  GA fold {f} k={k} run {r}: {sub} fitness {fit:.4f}")
        K = [x for x in runs if x["k"] == k]
        cnt = Counter(tuple(x["subset"]) for x in K)
        mean_fit = {s: np.mean([x["fitness"] for x in K if tuple(x["subset"]) == s]) for s in cnt}
        # tie-break rule (prespecified): most frequent subset; then highest mean fitness; then smallest indices
        best = sorted(cnt, key=lambda s: (-cnt[s], -mean_fit[s], s))[0]
        sel[str(k)] = list(best)
    jdump({"fold": f, "roles": R, "runs": runs, "selected": sel,
           "tie_break": "most frequent; then highest mean fitness; then lexicographically smallest",
           "data": "session-1 training part (first 75% of trials) of the fold's training subjects only"},
          ctx.path("ga", f"f{f}"))


# ----------------------------------------------------------------------------- job: surrogate
def anova_rank(Xz, y, chunk=2048):
    bp = np.concatenate([fw.bp_features(Xz[i:i + chunk]) for i in range(0, len(Xz), chunk)])   # (n, 5*64)
    F, _ = __import__("sklearn.feature_selection", fromlist=["f_classif"]).f_classif(bp, y)
    F = np.nan_to_num(F).reshape(5, 64).mean(0)
    return list(np.argsort(-F))


def job_surr(ctx, f):
    R = ctx.roles(f); a = ctx.a
    tr = ctx.rows(ctx.E, R["train"], "train")
    te = np.r_[ctx.rows(ctx.C, R["known_eval"], "test"), ctx.rows(ctx.C, R["test_unknown"], "test")]
    ytr = ctx.E.meta.subj.values[tr]; yte = ctx.C.meta.subj.values[te]; epte = ctx.C.meta.epoch.values[te]
    X64tr = make_input(ctx.E.X, tr, list(range(64)), "none"); X64te = make_input(ctx.C.X, te, list(range(64)), "none")
    rk = anova_rank(X64tr, ytr)

    def ev(sub):
        r = fw.classical("lda", X64tr[:, sub], ytr, X64te[:, sub], yte, epte, None)
        return float(r["eer"]), float(r["top1"])

    rng = np.random.default_rng(7)
    rand = {k: [sorted(rng.choice(64, k, replace=False).tolist()) for _ in range(a.n_random)] for k in (3, 4)}
    res = {"fold": f, "subsets": {}, "random": {}}
    for k in (3, 4):
        for name, sub in ((f"GA{k} nested", ctx.chans(f"GA{k}", f)), (f"v3GA{k}", V3_GA[k]), (f"ANOVA top-{k}", sorted(rk[:k]))):
            e, t1 = ev(sub); res["subsets"][name] = {"channels": sub, "eer": e, "top1": t1}
        res["random"][str(k)] = [{"channels": s, "eer": ev(s)[0]} for s in rand[k]]
        ga = res["subsets"][f"GA{k} nested"]["eer"]; re_ = np.array([x["eer"] for x in res["random"][str(k)]])
        res["subsets"][f"GA{k} nested"]["share_of_random_beaten"] = float((re_ > ga).mean())
        log(f"  surrogate fold {f} k={k}: nested GA {100 * ga:.2f}% vs random mean {100 * re_.mean():.2f}%")
    e, t1 = ev(list(range(64))); res["subsets"]["all 64"] = {"eer": e, "top1": t1}
    res["protocol"] = ("LDA (lsqr, shrinkage auto) on log band power (5 bands) of per-window z-scored windows, "
                       "reference as distributed; trained on the fold's training part, scored on TEST trials of "
                       "known eval subjects plus the fold's test-unknown subjects (open-set impostors)")
    jdump(res, ctx.path("surr", f"f{f}"))


# ----------------------------------------------------------------------------- job: LiteEEG-ID
def matched_within(ctx, R, rng):
    """Session-1 probes matched per subject and task to the cross-session TEST probes."""
    C, E = ctx.C.meta, ctx.E.meta
    rows = []
    for s in R["known_eval"] + R["test_unknown"]:
        need = C[(C.subj == s) & (C.part == "test")].groupby("task").epoch.nunique()
        unseen = s in set(R["test_unknown"])          # never trained on: all of session 1 is available
        pool = E[(E.subj == s) & ((E.part == "val") | unseen)]
        for t, n in need.items():
            eps = pd.unique(pool[pool.task == t].epoch)
            take = rng.choice(eps, min(n, len(eps)), replace=False) if len(eps) else []
            rows.extend(np.flatnonzero(E.epoch.isin(take).values & (E.subj == s).values))
    return np.array(sorted(set(rows)), int)


class Det:
    def __init__(self, kind):
        self.kind, self.m = kind, {}

    def fit(self, V, y, which):
        for c in which:
            Vc = V[y == c]
            if len(Vc) < 3:
                continue
            if self.kind == "maha":
                lw = fw.LedoitWolf().fit(Vc); self.m[c] = (lw.location_, lw.precision_)
            else:
                self.m[c] = fw.IsolationForest(n_estimators=200, random_state=0).fit(Vc)
        return self

    def score(self, V, claimed):
        out = np.full(len(V), np.inf)
        for c in np.unique(claimed):
            if c not in self.m:
                continue
            i = claimed == c
            if self.kind == "maha":
                d = V[i] - self.m[c][0]; out[i] = np.sqrt(np.einsum("ni,ij,nj->n", d, self.m[c][1], d))
            else:
                out[i] = -self.m[c].score_samples(V[i])
        return out


def pad_features(Z, raw, variant):
    if variant == "emb":
        return Z
    I = fw.integrity_features(zscore(raw) if variant == "emb+int_z" else raw)
    return np.concatenate([Z, np.log(np.abs(I) + 1e-6)], 1)


def run_pad(ctx, net, cls, T, chans, ref, P1, P2, R, rows, rng):
    E, C = ctx.E, ctx.C
    targets = [c for c in R["known_eval"] if c in set(cls)]
    tix = {c: i for i, c in enumerate(cls)}

    def inp(cache, r, P):
        return make_input(cache.X, r, chans, ref, P, want_raw=True)

    def sims(Z, claimed):
        return (Z * T[[tix[c] for c in claimed]]).sum(1)

    # window-level tau on TUNE windows of known eval subjects (as in run 3)
    Xu, Ru = inp(C, rows["tune"], P2); yu = C.meta.subj.values[rows["tune"]]
    Zu = fw.embed(net, Xu); Su = Zu @ T.T; iu = np.array([tix[c] for c in yu])
    gu = Su[np.arange(len(Su)), iu]; mk = np.ones_like(Su, bool); mk[np.arange(len(Su)), iu] = False
    tau = float(fw.eer(gu, Su[mk])[1])
    # detector training data: session-1 training windows of the target subjects
    trr = ctx.rows(E, targets, "train"); Xt, Rt = inp(E, trr, P1); yt = E.meta.subj.values[trr]; Zt = fw.embed(net, Xt)
    # genuine TEST windows
    gr = ctx.rows(C, targets, "test"); Xg, Rg = inp(C, gr, P2); yg = C.meta.subj.values[gr]; Zg = fw.embed(net, Xg)
    # attacks (generated on raw-scale windows; the network always sees z-scored input)
    att = {}
    Xa, ya = [], []
    for kind, label in (("A1", "A1 Noisy replay"), ("A2", "A2 Phase surrogate"), ("A3", "A3 AR synthesis"),
                        ("A4", "A4 Spectral morphing")):
        Xa, ya = [], []
        for c in targets:
            src = Rg[yg == c][:30]
            if len(src) == 0:
                continue
            other = Rg[yg != c]
            Xa.append(fw._attack(kind, src, other if len(other) else src, rng).astype(np.float32)); ya += [c] * len(src)
        if Xa:
            att[label] = (np.concatenate(Xa), np.array(ya))
    for label, part in (("A5a Replay of enrolment (training) windows", "train"),
                        ("A5b Replay of held-out session-1 windows", "val")):
        rr = np.concatenate([ctx.rows(E, [c], part)[:30] for c in targets])
        if len(rr):
            _, raw = inp(E, rr, P1); att[label] = (raw, E.meta.subj.values[rr])
    ur = ctx.rows(C, R["test_unknown"], "test")
    if len(ur):
        _, raw = inp(C, ur, P2); att["Zero-effort (unknown subjects)"] = (raw, rng.choice(targets, len(ur)))
    Za = {k: fw.embed(net, zscore(v[0])) for k, v in att.items()}
    out = []
    for variant in ctx.a.pad_variants:
        Vt = pad_features(Zt, Rt, variant); Vu = pad_features(Zu, Ru, variant); Vg = pad_features(Zg, Rg, variant)
        for kind in ("maha", "iforest"):
            det = Det(kind).fit(Vt, yt, targets)
            kn = np.isin(yu, targets)
            thr = float(np.percentile(det.score(Vu[kn], yu[kn]), 95))
            sg_ = sims(Zg, yg); dg = det.score(Vg, yg)
            row = {"variant": variant, "detector": kind, "tau": tau, "thr": thr, "genuine_n": len(yg),
                   "genuine_rej_verifier": int((sg_ < tau).sum()), "genuine_rej_detector": int((dg > thr).sum()),
                   "genuine_rej_joint": int(((sg_ < tau) | (dg > thr)).sum()), "attacks": {}}
            for lab, (raw, cl) in att.items():
                sa = sims(Za[lab], cl); da = det.score(pad_features(Za[lab], raw, variant), cl)
                av, ad = sa >= tau, da <= thr
                row["attacks"][lab] = {"n": len(cl), "acc_verifier": int(av.sum()), "acc_detector": int(ad.sum()),
                                       "acc_joint": int((av & ad).sum()),
                                       "verifier_accept_detector_reject": int((av & ~ad).sum())}
            out.append(row)
    return out


def job_lite(ctx, seed, f, cfg, ref, do_pad):
    a = ctx.a; R = ctx.roles(f); E, C = ctx.E, ctx.C
    chans = ctx.chans(cfg, f); k = len(chans)
    rows = {"train": ctx.rows(E, R["train"], "train"),
            "src_val": ctx.rows(E, R["train_noneval"], "val"),
            "src_dev_unk": ctx.rows(E, R["dev_unknown"]),
            "tune": ctx.rows(C, R["known_eval"], "tune"),
            "tgt_dev_unk": ctx.rows(C, R["dev_unknown"]),
            "test": np.r_[ctx.rows(C, R["known_eval"], "test"), ctx.rows(C, R["test_unknown"], "test")],
            "within": matched_within(ctx, R, np.random.default_rng(1000 + f))}
    P1 = P2 = None
    if ref == "ea":
        P1 = ea_matrix(E.X, rows["train"], chans, "none")
        P2 = ea_matrix(C.X, ctx.rows(C, ctx.eval), chans, "none")     # transductive, no labels used
    fw.seed_all(seed)
    Xtr = make_input(E.X, rows["train"], chans, ref, P1)
    ytr_s = E.meta.subj.values[rows["train"]]; lab = {s: i for i, s in enumerate(R["train"])}
    t0 = time.time()
    net = fw.train_net(fw.LiteEEGID(k), Xtr, np.array([lab[s] for s in ytr_s]), len(R["train"]), a.epochs)
    train_min = (time.time() - t0) / 60
    Zt, yt, _ = fw.trial_level(fw.embed(net, Xtr), ytr_s, E.meta.epoch.values[rows["train"]])
    cls, T = fw.templates(Zt, yt)
    del Xtr
    S = {}
    for name, r in rows.items():
        if name == "train" or len(r) == 0:
            continue
        cache, P = (E, P1) if name in ("src_val", "src_dev_unk", "within") else (C, P2)
        Zp, yp, keys = fw.trial_level(fw.embed(net, make_input(cache.X, r, chans, ref, P)),
                                      cache.meta.subj.values[r], cache.meta.epoch.values[r])
        task = cache.meta.drop_duplicates("epoch").set_index("epoch").task.reindex(keys).values
        S[name] = (Zp @ T.T, yp, keys, task)
    res = {"seed": seed, "fold": f, "config": cfg, "ref": ref, "channels": chans, "gallery": len(cls),
           "epochs": a.epochs, "stride": a.stride, "train_minutes": train_min,
           "n_train_windows": int(len(rows["train"])), "roles": R}
    tau_src = thresholds(*S["src_val"][:2], cls); tau_tgt_v = thresholds(*S["tune"][:2], cls)
    if "tgt_dev_unk" in S:   # target-side verification thresholds also see dev-unknown impostors
        Sj = np.r_[S["tune"][0], S["tgt_dev_unk"][0]]; yj = np.r_[S["tune"][1], S["tgt_dev_unk"][1]]
        tau_tgt_v = thresholds(Sj, yj, cls)
    res["tau_src"], res["tau_tgt"] = tau_src, tau_tgt_v
    for name in ("test", "within"):
        if name in S:
            Sx, yx = S[name][:2]
            res[name] = {**vmetrics(Sx, yx, cls), **frozen(Sx, yx, cls, tau_src, "src"),
                         **frozen(Sx, yx, cls, tau_tgt_v, "tgt")}
    kn = np.isin(S["test"][1], cls)
    res["open_set"] = {}
    if "tgt_dev_unk" in S:
        res["open_set"].update(open_set(S["tgt_dev_unk"][0], S["test"][0][kn], S["test"][1][kn], S["test"][0][~kn], cls, "tgt"))
    if "src_dev_unk" in S:
        res["open_set"].update(open_set(S["src_dev_unk"][0], S["test"][0][kn], S["test"][1][kn], S["test"][0][~kn], cls, "src"))
    if do_pad:
        res["pad"] = run_pad(ctx, net, cls, T, chans, ref, P1, P2, R, rows, np.random.default_rng(seed * 100 + f))
    res["params_encoder"] = int(sum(p.numel() for p in net.parameters()))
    res["latency_ms_encoder_1thread"] = float(fw.latency(net, k))
    key = f"s{seed}_f{f}_{cfg}_{ref}"
    np.savez_compressed(ctx.path("scores", key, "npz"), cls=cls,
                        **{f"{n}_{p}": v for n, t in S.items() for p, v in zip(("S", "y", "ep", "task"), t)})
    log(f"  lite {key}: cross EER {100 * res['test'].get('eer', np.nan):.2f}%, "
        f"within EER {100 * res.get('within', {}).get('eer', np.nan):.2f}% ({train_min:.1f} min training)")
    jdump(res, ctx.path("lite", key))


# ----------------------------------------------------------------------------- job: baselines
def chen_features(raw):
    """Chen et al. (2026) style: per window mean-subtracted; 7-band relative PSD, differential entropy, log-variance."""
    w = raw - raw.mean(-1, keepdims=True)
    f, P = signal.welch(w, fs=FS, nperseg=FS, axis=-1)
    df = f[1] - f[0]
    bp = np.stack([P[..., (f >= lo) & (f < hi)].sum(-1) * df for lo, hi in CHEN_BANDS], -1)   # (n, k, 7)
    rel = bp / (bp.sum(-1, keepdims=True) + 1e-12)
    de = 0.5 * np.log(2 * np.pi * np.e * (bp + 1e-12))
    lv = np.log(w.var(-1) + 1e-12)[..., None]
    return np.concatenate([rel, de, lv], -1).reshape(len(w), -1).astype(np.float32)


def trial_feats(cache, rows, chans, ref, P, kind, chunk=4096):
    F = []
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        z, raw = make_input(cache.X, r, chans, ref, P, want_raw=True)
        F.append(chen_features(raw) if kind == "chen" else fw.bp_features(z))
    F = np.concatenate(F); m = cache.meta.iloc[rows]
    keys = pd.unique(m.epoch.values)
    g = pd.DataFrame(F).groupby(m.epoch.values).mean().reindex(keys)
    return g.values, m.drop_duplicates("epoch").set_index("epoch").subj.reindex(keys).values


def job_base(ctx, f):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    a = ctx.a; R = ctx.roles(f); E, C = ctx.E, ctx.C
    res = {"fold": f, "rows": []}
    for cfg in a.base_configs:
        chans = ctx.chans(cfg, f)
        for ref in a.base_refs:
            P1 = P2 = None
            if ref == "ea":
                P1 = ea_matrix(E.X, ctx.rows(E, R["train"], "train"), chans, "none")
                P2 = ea_matrix(C.X, ctx.rows(C, ctx.eval), chans, "none")
            for kind in ("chen", "bp5z"):
                A, ya = trial_feats(E, ctx.rows(E, R["train"], "train"), chans, ref, P1, kind)
                V, yv = trial_feats(E, ctx.rows(E, R["train_noneval"], "val"), chans, ref, P1, kind)
                Tu, yu = trial_feats(C, ctx.rows(C, R["known_eval"], "tune"), chans, ref, P2, kind)
                te = np.r_[ctx.rows(C, R["known_eval"], "test"), ctx.rows(C, R["test_unknown"], "test")]
                B, yb = trial_feats(C, te, chans, ref, P2, kind)
                sc = StandardScaler().fit(A)
                grids = {"LDA": [None], "SVM": a.svm_grid, "LR": [0.1, 1.0, 10.0]}
                for mname, grid in grids.items():
                    best = None
                    for c in grid:   # hyperparameter chosen by source-validation accuracy (as Chen et al.)
                        clf = (LDA(solver="lsqr", shrinkage="auto") if mname == "LDA" else
                               SVC(kernel="rbf", C=c, gamma="scale", decision_function_shape="ovr") if mname == "SVM" else
                               LR(C=c, max_iter=3000)).fit(sc.transform(A), ya)
                        acc = float((clf.predict(sc.transform(V)) == yv).mean())
                        if best is None or acc > best[0]:
                            best = (acc, c, clf)
                    clf = best[2]; cls = clf.classes_
                    Sb = clf.decision_function(sc.transform(B)); St = clf.decision_function(sc.transform(Tu))
                    Sv = clf.decision_function(sc.transform(V))
                    row = {"config": cfg, "channels": chans, "ref": ref, "features": kind, "model": mname,
                           "hyper_C": best[1], "src_val_acc": best[0],
                           **vmetrics(Sb, yb, cls), **frozen(Sb, yb, cls, thresholds(Sv, yv, cls), "src"),
                           **frozen(Sb, yb, cls, thresholds(St, yu, cls), "tgt")}
                    res["rows"].append(row)
                    log(f"  base fold {f} {cfg}/{ref}/{kind}/{mname}: EER {100 * row.get('eer', np.nan):.2f}%")
    jdump(res, ctx.path("base", f"f{f}"))


# ----------------------------------------------------------------------------- runner
def plan(a):
    jobs = [("ga", (f,)) for f in a.folds] + [("surr", (f,)) for f in a.folds]   # channel search first
    for si, seed in enumerate(a.seeds):
        for f in a.folds:
            for spec in a.lite:
                cfg, ref = spec.split(":")[:2]; pad = spec.endswith(":pad")
                jobs.append(("lite", (seed, f, cfg, ref, pad)))
            if si == 0 and not a.no_base:
                jobs.append(("base", (f,)))
    return jobs


def run(a):
    ctx = Ctx(a)
    import platform, sklearn, scipy
    try:
        import torch; tv = torch.__version__; gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        tv, gpu = "unavailable", "unknown"
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()) \
        if os.path.exists("/proc/cpuinfo") else platform.processor()
    jdump({"versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "torch": tv}, "cpu": cpu, "gpu": gpu},
          os.path.join(a.out, "environment.json"))
    jdump({"enrolled": ctx.enroll, "eval": ctx.eval, "folds": ctx.folds,
           "roles": {f: ctx.roles(f) for f in range(5)}, "args": vars(a)}, os.path.join(a.out, "manifest.json"))
    import shutil
    for s in ("Enrollment", "Calibration"):      # keep the retained-window counts with the results
        src = os.path.join(a.cache, f"{s}_retained_counts.csv")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f"retained_counts_{s}.csv"))
    for m, nm in ((ctx.E.meta, "session1"), (ctx.C.meta, "session2")):
        m.groupby(["subj", "part"]).agg(windows=("epoch", "size"), trials=("epoch", "nunique")).reset_index().to_csv(
            os.path.join(a.out, f"manifest_{nm}_counts.csv"), index=False)
    for kind, args in plan(a):
        key = {"ga": lambda f: f"f{f}", "surr": lambda f: f"f{f}", "base": lambda f: f"f{f}",
               "lite": lambda s, f, c, r, p: f"s{s}_f{f}_{c}_{r}"}[kind](*args)
        if os.path.exists(ctx.path(kind, key)):
            continue
        if (time.time() - T0) / 3600 > a.max_hours:
            log(f"time budget of {a.max_hours} h reached; re-run the same command to continue"); break
        if kind in ("surr", "lite") and not os.path.exists(ctx.path("ga", f"f{args[0] if kind == 'surr' else args[1]}")):
            job_ga(ctx, args[0] if kind == "surr" else args[1])
        log(f"job {kind} {key}")
        try:
            {"ga": job_ga, "surr": job_surr, "lite": job_lite, "base": job_base}[kind](ctx, *args)
        except Exception:
            import traceback
            log(f"!! job {kind} {key} failed:\n{traceback.format_exc()}")
    log("all scheduled jobs finished or skipped")


# ----------------------------------------------------------------------------- report
def weighted_eer(gen, gw, imp, iw):
    s = np.r_[gen, imp]; lab = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    o = np.argsort(-s); s, lab = s[o], lab[o]
    W = np.concatenate([gw, iw], -1)[..., o]
    G = W * lab; I = W * (1 - lab)
    tpr = np.cumsum(G, -1) / (G.sum(-1, keepdims=True) + 1e-12)
    fpr = np.cumsum(I, -1) / (I.sum(-1, keepdims=True) + 1e-12)
    d = np.abs((1 - tpr) - fpr); j = d.argmin(-1)
    if W.ndim == 1:
        return float((fpr[j] + 1 - tpr[j]) / 2)
    r = np.arange(len(j)); return (fpr[r, j] + 1 - tpr[r, j]) / 2


def job_score_arrays(npz, probe="test"):
    z = np.load(npz, allow_pickle=True); cls = z["cls"]; S = z[f"{probe}_S"]; y = z[f"{probe}_y"]
    idx = {c: i for i, c in enumerate(cls)}
    gen, gsub, imp, isub = [], [], [], []
    for s, lab in zip(S, y):
        if lab in idx:
            j = idx[lab]; gen.append(s[j]); gsub.append(lab); o = np.delete(s, j)
        else:
            o = s
        imp.append(o); isub += [lab] * len(o)
    return np.array(gen), np.array(gsub), np.concatenate(imp), np.array(isub)


def bootstrap_diff(out, keysA, keysB, subjects, B=1000, probe="test", seed=0):
    """Subject-level cluster bootstrap over the eval subjects, paired across configurations:
    every replicate reweights the same subjects in every job of both configurations."""
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects)) for _ in range(B)])
    sidx = {s: i for i, s in enumerate(subjects)}

    def mean_eer(keys):
        acc = np.zeros(B); n = 0
        for k in keys:
            p = os.path.join(out, "scores", f"{k}.npz")
            if not os.path.exists(p):
                continue
            g, gs, im, is_ = job_score_arrays(p, probe)
            gi = np.array([sidx[s] for s in gs]); ii = np.array([sidx[s] for s in is_])
            for b0 in range(0, B, 50):
                c = cnt[b0:b0 + 50]
                acc[b0:b0 + 50] += weighted_eer(g, c[:, gi].astype(float), im, c[:, ii].astype(float))
            n += 1
        return acc / max(n, 1), n

    a_, na = mean_eer(keysA)
    if keysB is None:
        return np.percentile(a_, [2.5, 97.5]), na
    b_, nb = mean_eer(keysB)
    return np.percentile(a_ - b_, [2.5, 97.5]), min(na, nb)


def ms(v, scale=100):
    v = np.array([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    return "n/a" if len(v) == 0 else (f"{scale * v.mean():.2f} ± {scale * v.std():.2f}" if len(v) > 1 else f"{scale * v.mean():.2f}")


def report(a):
    out = a.out
    man = json.load(open(os.path.join(out, "manifest.json"))); subjects = man["eval"]
    md = ["# Stage-3 results\n", "All rates in %. Mean ± SD over the completed seed × fold jobs; "
          f"95% CIs from a subject-level cluster bootstrap over the {len(subjects)} eval subjects "
          f"({a.boot} replicates).\n"]
    L = [json.load(open(os.path.join(out, "lite", f))) for f in sorted(os.listdir(os.path.join(out, "lite")))] \
        if os.path.isdir(os.path.join(out, "lite")) else []
    if L:
        rows = []
        groups = defaultdict(list)
        for r in L:
            groups[(r["config"], r["ref"])].append(r)
        for (cfg, ref), G in groups.items():
            keys = [f"s{r['seed']}_f{r['fold']}_{cfg}_{ref}" for r in G]
            ci, _ = bootstrap_diff(out, keys, None, subjects, a.boot)
            for probe in ("test", "within"):
                P = [r.get(probe, {}) for r in G]
                rows.append({"montage": cfg, "reference": ref, "probes": "cross-session" if probe == "test" else "within-session (matched)",
                             "jobs": len(G), "EER": ms([p.get("eer") for p in P]),
                             "EER 95% CI": f"[{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]" if probe == "test" else "",
                             "AUC": ms([p.get("auc") for p in P], 1), "Top-1": ms([p.get("top1") for p in P]),
                             "Top-5": ms([p.get("top5") for p in P]),
                             "FRR@FAR1 (sweep)": ms([p.get("frr@far1_sweep") for p in P]),
                             "FAR / FRR at tau_tgt(EER)": f"{ms([p.get('tgt_eer_far') for p in P])} / {ms([p.get('tgt_eer_frr') for p in P])}",
                             "FAR / FRR at tau_src(EER)": f"{ms([p.get('src_eer_far') for p in P])} / {ms([p.get('src_eer_frr') for p in P])}",
                             "FRR at tau_tgt(FAR1)": ms([p.get("tgt_far1_frr") for p in P]),
                             "genuine / impostor scores per job": f"{int(np.mean([p.get('n_genuine', 0) for p in P]))} / "
                                                                   f"{int(np.mean([p.get('n_impostor_enrolled', 0) + p.get('n_impostor_unknown', 0) for p in P]))}"})
        T = pd.DataFrame(rows); T.to_csv(os.path.join(out, "R1_verification.csv"), index=False)
        md += ["## R1. Verification by montage and reference (cross-session vs matched within-session)\n", T.to_markdown(index=False), ""]
        # paired differences
        diffs = []
        base = ("64", "none")
        for (cfg, ref) in groups:
            if (cfg, ref) == base or base not in groups:
                continue
            common = sorted({(r["seed"], r["fold"]) for r in groups[(cfg, ref)]} & {(r["seed"], r["fold"]) for r in groups[base]})
            if not common:
                continue
            kA = [f"s{s}_f{f}_{cfg}_{ref}" for s, f in common]; kB = [f"s{s}_f{f}_64_none" for s, f in common]
            ci, n = bootstrap_diff(out, kA, kB, subjects, a.boot)
            dA = {(r["seed"], r["fold"]): r["test"].get("eer") for r in groups[(cfg, ref)]}
            dB = {(r["seed"], r["fold"]): r["test"].get("eer") for r in groups[base]}
            d = [dA[c] - dB[c] for c in common]
            diffs.append({"comparison": f"{cfg}/{ref} − 64/none", "paired jobs": len(common),
                          "mean ΔEER (pp)": f"{100 * np.mean(d):+.2f}", "95% CI (pp)": f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]"})
        within = []
        for (cfg, ref), G in groups.items():
            d = [r["test"].get("eer", np.nan) - r["within"].get("eer", np.nan) for r in G if "within" in r]
            within.append({"montage": cfg, "reference": ref, "cross − within EER (pp)": ms(d)})
        if diffs:
            D = pd.DataFrame(diffs); D.to_csv(os.path.join(out, "R2_paired_differences.csv"), index=False)
            md += ["## R2. Paired cross-session EER differences against 64 channels (reference as distributed)\n", D.to_markdown(index=False), ""]
        W = pd.DataFrame(within); W.to_csv(os.path.join(out, "R3_session_shift.csv"), index=False)
        md += ["## R3. Session-shift effect (same models, cross − within)\n", W.to_markdown(index=False), ""]
        os_rows = []
        for (cfg, ref), G in groups.items():
            o = {"montage": cfg, "reference": ref}
            for side in ("tgt", "src"):
                for p in (1, 5, 10):
                    o[f"DIR@FPIR{p} ({side} dev)"] = ms([r["open_set"].get(f"{side}_dir@fpir{p}") for r in G])
                    o[f"test FPIR ({side}, nominal {p})"] = ms([r["open_set"].get(f"{side}_fpir_test@fpir{p}") for r in G])
            os_rows.append(o)
        O = pd.DataFrame(os_rows); O.to_csv(os.path.join(out, "R4_open_set.csv"), index=False)
        md += ["## R4. Open-set identification (thresholds from the dev-unknown group)\n", O.T.to_markdown(), ""]
        pad = defaultdict(lambda: defaultdict(int))
        for r in L:
            for p in r.get("pad", []):
                key = (r["config"], r["ref"], p["variant"], p["detector"])
                for c in ("genuine_n", "genuine_rej_verifier", "genuine_rej_detector", "genuine_rej_joint"):
                    pad[key + ("Genuine",)][c] += p[c]
                for an, v in p["attacks"].items():
                    for c, x in v.items():
                        pad[key + (an,)][c] += x
        prow = []
        for k_, v in pad.items():
            cfg, ref, var, det, an = k_
            if an == "Genuine":
                n = v["genuine_n"]
                prow.append({"montage": cfg, "ref": ref, "PAD features": var, "detector": det, "probe": "Bona fide", "N": n,
                             "verifier-only (%)": f"{100 * v['genuine_rej_verifier'] / max(n, 1):.2f} rejected",
                             "detector-only (%)": f"{100 * v['genuine_rej_detector'] / max(n, 1):.2f} rejected",
                             "joint (%)": f"{100 * v['genuine_rej_joint'] / max(n, 1):.2f} rejected (BPCER)"})
            else:
                n = v["n"]
                prow.append({"montage": cfg, "ref": ref, "PAD features": var, "detector": det, "probe": an, "N": n,
                             "verifier-only (%)": f"{100 * v['acc_verifier'] / max(n, 1):.2f} accepted",
                             "detector-only (%)": f"{100 * v['acc_detector'] / max(n, 1):.2f} accepted",
                             "joint (%)": f"{100 * v['acc_joint'] / max(n, 1):.2f} accepted (APCER)",
                             "removed by gate": v["verifier_accept_detector_reject"]})
        if prow:
            Pd = pd.DataFrame(prow); Pd.to_csv(os.path.join(out, "R5_pad_counts.csv"), index=False)
            md += ["## R5. PAD, pooled probe counts over jobs (window level)\n", Pd.to_markdown(index=False), ""]
    S = [json.load(open(os.path.join(out, "surr", f))) for f in sorted(os.listdir(os.path.join(out, "surr")))] \
        if os.path.isdir(os.path.join(out, "surr")) else []
    if S:
        rows = []
        for k in ("3", "4"):
            rows.append({"strategy": f"Random k={k} (n per fold = {len(S[0]['random'][k])})",
                         "EER": ms([np.mean([x['eer'] for x in s["random"][k]]) for s in S]),
                         "share of random subsets beaten by nested GA": ""})
            for nm in (f"GA{k} nested", f"v3GA{k}", f"ANOVA top-{k}"):
                rows.append({"strategy": nm, "EER": ms([s["subsets"][nm]["eer"] for s in S]),
                             "share of random subsets beaten by nested GA": ms([s["subsets"][nm].get("share_of_random_beaten") for s in S])
                             if "nested" in nm else ""})
        rows.append({"strategy": "All 64", "EER": ms([s["subsets"]["all 64"]["eer"] for s in S])})
        Sd = pd.DataFrame(rows); Sd.to_csv(os.path.join(out, "R6_selection_surrogate.csv"), index=False)
        md += ["## R6. Channel selection under the LDA surrogate (open-set, nested, per fold)\n", Sd.to_markdown(index=False), ""]
        G = [json.load(open(os.path.join(out, "ga", f))) for f in sorted(os.listdir(os.path.join(out, "ga")))]
        md += ["### Nested GA selections\n", pd.DataFrame([{"fold": g["fold"], **{f"k={k}": v for k, v in g["selected"].items()}} for g in G]).to_markdown(index=False), ""]
    Bs = [json.load(open(os.path.join(out, "base", f))) for f in sorted(os.listdir(os.path.join(out, "base")))] \
        if os.path.isdir(os.path.join(out, "base")) else []
    if Bs:
        D = pd.DataFrame([r for b in Bs for r in b["rows"]])
        Bt = D.groupby(["config", "ref", "features", "model"]).agg(
            folds=("eer", "size"), EER=("eer", lambda v: ms(v)), Top1=("top1", lambda v: ms(v)),
            AUC=("auc", lambda v: ms(v, 1)), FRR_at_tau_tgt=("tgt_eer_frr", lambda v: ms(v)),
            FAR_at_tau_tgt=("tgt_eer_far", lambda v: ms(v))).reset_index()
        Bt.to_csv(os.path.join(out, "R7_baselines.csv"), index=False)
        md += ["## R7. Spectral baselines on the same partitions (trial-level features)\n", Bt.to_markdown(index=False), ""]
    cnt = os.path.join(out, "retained_counts_Enrollment.csv")
    if os.path.exists(cnt):
        rc = pd.concat([pd.read_csv(os.path.join(out, f"retained_counts_{s}.csv")) for s in ("Enrollment", "Calibration")
                        if os.path.exists(os.path.join(out, f"retained_counts_{s}.csv"))])
        agg = rc.groupby(["subset", "config", "stride"]).agg(trials=("epoch", "nunique"), windows=("windows", "sum"), kept=("kept", "sum"),
                                                             trials_with_kept=("kept", lambda v: int((v > 0).sum()))).reset_index()
        agg.to_csv(os.path.join(out, "R8_retained_counts_run3_configs.csv"), index=False)
        md += ["## R8. Windows and trials retained after artefact rejection, by montage and stride (run-3 configurations)\n",
               agg.to_markdown(index=False), ""]
    open(os.path.join(out, "stage3_report.md"), "w").write("\n".join(md))
    log(f"report written to {os.path.join(out, 'stage3_report.md')}")


# ----------------------------------------------------------------------------- main
def main():
    global fw
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--out", required=True); ap.add_argument("--cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--lite", nargs="+", default=["GA4:none:pad", "GA3:none", "64:none", "64:car"],
                    help="montage:reference[:pad]; montages 64, GA3, GA4 (nested), v3GA3, v3GA4; references none, car, ea")
    ap.add_argument("--ga-ks", type=int, nargs="+", default=[3, 4]); ap.add_argument("--ga-runs", type=int, default=3)
    ap.add_argument("--ga-pop", type=int, default=40); ap.add_argument("--ga-gens", type=int, default=30)
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--pad-variants", nargs="+", default=["emb+int_z", "emb", "emb+int_raw"])
    ap.add_argument("--base-configs", nargs="+", default=["GA4", "64"]); ap.add_argument("--base-refs", nargs="+", default=["none", "car", "ea"])
    ap.add_argument("--svm-grid", type=float, nargs="+", default=[1.0, 10.0, 100.0]); ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--max-hours", type=float, default=11.0); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    a.cache = a.cache or os.path.join(a.out, "cache")
    fw = load_framework()
    if a.smoke:
        a.seeds, a.folds, a.epochs, a.ga_runs, a.ga_pop, a.ga_gens, a.n_random, a.boot = [0], [0], 1, 2, 8, 2, 3, 20
        a.svm_grid = [10.0]
    os.makedirs(a.out, exist_ok=True)
    if a.report:
        report(a); return
    if not a.root:
        ap.error("--root is required unless --report")
    run(a); report(a)


if __name__ == "__main__":
    main()
