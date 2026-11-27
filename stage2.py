"""
Stage-2 experiments: close the gaps the first run left open.

E8  GA vs random control        -- does the genetic algorithm beat picking 4 channels at random?
E9  Matched-stride comparison   -- is "64 channels is no better than 3" an artefact of training-set size?
E10 EEGNet with a fair budget   -- 150 epochs instead of 40
E11 Reference-channel detection -- find TP9/TP10 empirically (data were re-referenced to their mean)
E12 Enrolment-replay attack     -- replay of the enrolment recording, the attack a real adversary would try

Writes results/stage2_*.csv. Expects the framework cell (eeg_auth_m3cv.py) to be loaded already.
"""
import json, os, time
import numpy as np
import pandas as pd
from scipy import signal as sg

GA = {1: [20], 2: [8, 55], 3: [1, 8, 55], 4: [30, 55, 59, 62]}


def stage2(ROOT, OUT, folds_to_run=2, epochs_lite=40, epochs_eegnet=150,
           n_random=50, max_epochs_per_subject=None):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)

    df_e, me, _ = load_info(ROOT, "Enrollment")
    df_c, mc, _ = load_info(ROOT, "Calibration")
    enroll_subj = sorted(set(df_e[me["subj"]]))
    eval_subj = sorted(set(enroll_subj) & set(df_c[mc["subj"]]))
    log(f"{len(enroll_subj)} enrolled, {len(eval_subj)} with labelled session 2, device={DEV}")

    # ---------------------------------------------------------------- E8 + E11
    log("E8/E11: building the 64-channel set once (stride 4)")
    trA = build(ROOT, "Enrollment", enroll_subj, list(range(64)), False, False,
                max_epochs_per_subject, stride=4)
    caA = build(ROOT, "Calibration", eval_subj, list(range(64)), False, False,
                max_epochs_per_subject, stride=4)
    log(f"  enrollment {trA['X'].shape}, calibration {caA['X'].shape}")

    # E11 -- the distributed data are re-referenced to the mean of TP9/TP10, so those two
    # channels should be near-perfectly anti-correlated. Find that pair.
    S = np.asarray(trA["X"][: min(2000, len(trA["X"]))], np.float32)
    C = np.corrcoef(S.transpose(1, 0, 2).reshape(64, -1))
    iu = np.triu_indices(64, 1)
    order = np.argsort(C[iu])
    rows = []
    for rank in range(10):
        a, b = iu[0][order[rank]], iu[1][order[rank]]
        rows.append({"rank": rank + 1, "channel_a": int(a), "channel_b": int(b),
                     "correlation": float(C[a, b])})
    var = S.var(axis=(0, 2))
    ref = pd.DataFrame(rows)
    ref["note"] = ["most anti-correlated pair = candidate TP9/TP10 reference" if r == 1 else ""
                   for r in ref["rank"]]
    ref.to_csv(os.path.join(OUT, "stage2_reference_pair.csv"), index=False)
    pd.DataFrame({"channel": range(64), "variance": var}).to_csv(
        os.path.join(OUT, "stage2_channel_variance.csv"), index=False)
    log(f"  most anti-correlated pair: {rows[0]['channel_a']} / {rows[0]['channel_b']} "
        f"(r = {rows[0]['correlation']:.3f});  min variance {var.min():.4g} at channel {int(var.argmin())}")

    # E8 -- GA against random subsets, same surrogate classifier for all
    def surrogate_eer(sub):
        return classical("lda", trA["X"][:, sub], trA["y"],
                         caA["X"][:, sub], caA["y"], caA["ep"], None)["eer"]

    log(f"E8: GA vs {n_random} random 4-channel subsets (LDA surrogate)")
    rng = np.random.default_rng(7)
    ga_eer = surrogate_eer(GA[4])
    rnd = []
    for i in range(n_random):
        sub = sorted(rng.choice(64, 4, replace=False).tolist())
        rnd.append({"subset": json.dumps(sub), "eer": surrogate_eer(sub)})
        if (i + 1) % 10 == 0:
            log(f"  {i+1}/{n_random} random subsets done")
    R = pd.DataFrame(rnd)
    pct = float((R.eer < ga_eer).mean() * 100)
    best3 = surrogate_eer(GA[3])
    summary = pd.DataFrame([
        {"strategy": "GA k=4", "subset": json.dumps(GA[4]), "EER (%)": 100 * ga_eer,
         "note": f"better than {100-pct:.0f}% of random subsets"},
        {"strategy": "GA k=3", "subset": json.dumps(GA[3]), "EER (%)": 100 * best3, "note": ""},
        {"strategy": f"Random k=4 (n={n_random})", "subset": "-",
         "EER (%)": 100 * R.eer.mean(),
         "note": f"SD {100*R.eer.std():.2f}, best {100*R.eer.min():.2f}, worst {100*R.eer.max():.2f}"},
    ])
    summary.to_csv(os.path.join(OUT, "stage2_ga_vs_random.csv"), index=False)
    R.to_csv(os.path.join(OUT, "stage2_random_subsets.csv"), index=False)
    log(f"  GA EER {100*ga_eer:.2f}% vs random mean {100*R.eer.mean():.2f}% "
        f"-- GA beats {100-pct:.0f}% of random subsets")
    del trA, caA

    # ---------------------------------------------------------- E9, E10, E12
    folds = np.array_split(np.random.default_rng(0).permutation(eval_subj), 5)
    out9, out10, out12 = [], [], []
    for fi in range(folds_to_run):
        held = set(folds[fi])
        train_s = [s for s in enroll_subj if s not in held]
        lab = {s: i for i, s in enumerate(train_s)}
        log(f"=== fold {fi}: train {len(train_s)}, held-out {len(held)} ===")

        for k in (4, 3):
            chans = GA[k]
            tr = build(ROOT, "Enrollment", train_s, chans, False, False,
                       max_epochs_per_subject, stride=4)      # matched to the 64-channel row
            ca = build(ROOT, "Calibration", eval_subj, chans, False, False,
                       max_epochs_per_subject, stride=4)
            ytr = np.array([lab[s] for s in tr["y"]])

            net = train_net(LiteEEGID(k), tr["X"], ytr, len(train_s), epochs_lite)
            Ztr, ytr_t, _ = trial_level(embed(net, tr["X"]), tr["y"], tr["ep"])
            cls, T = templates(Ztr, ytr_t)
            m = full_metrics(*trial_level(embed(net, ca["X"]), ca["y"], ca["ep"])[:2], cls, T)
            out9.append({"fold": fi, "config": f"{k} (GA)", "stride": 4,
                         "Top-1 (%)": 100 * m["top1"], "EER (%)": 100 * m["eer"], "AUC": m["auc"]})
            log(f"  k={k} stride 4: EER {100*m['eer']:.2f}%, Top-1 {100*m['top1']:.2f}%")

            if k == 4:
                # E12 -- replay of the enrolment recording against the enrolled template
                kt = np.isin(ca["y"], cls)
                genuine = ca["X"][kt]; yg = ca["y"][kt]
                Zg = embed(net, genuine)
                sg_ = (Zg * T[np.searchsorted(cls, yg)]).sum(1)
                tau = np.percentile(sg_, 50)          # operating point: EER-like midpoint
                rep_idx = np.isin(tr["y"], cls)
                Xr, yr = tr["X"][rep_idx], tr["y"][rep_idx]
                Zr = embed(net, Xr)
                sr = (Zr * T[np.searchsorted(cls, yr)]).sum(1)
                pad = PAD("maha").fit(embed(net, tr["X"]), integrity_features(tr["X"]), tr["y"])
                thr = np.percentile(pad.score(Zg, integrity_features(genuine), yg), 95)
                pa = pad.score(Zr, integrity_features(Xr), yr)
                out12.append({"fold": fi, "attack": "A5 Enrolment replay",
                              "accepted by verifier (%)": 100 * float((sr >= tau).mean()),
                              "accepted after PAD gate (%)": 100 * float(((sr >= tau) & (pa <= thr)).mean())})
                log(f"  A5 enrolment replay accepted: {out12[-1]['accepted after PAD gate (%)']:.1f}%")

                # E10 -- EEGNet with a fair training budget
                netE = train_net(EEGNet(k), tr["X"], ytr, len(train_s), epochs_eegnet)
                ZtrE, ytrE, _ = trial_level(embed(netE, tr["X"]), tr["y"], tr["ep"])
                clsE, TE = templates(ZtrE, ytrE)
                mE = full_metrics(*trial_level(embed(netE, ca["X"]), ca["y"], ca["ep"])[:2], clsE, TE)
                out10.append({"fold": fi, "model": f"EEGNet-8,2 ({epochs_eegnet} epochs)",
                              "Top-1 (%)": 100 * mE["top1"], "EER (%)": 100 * mE["eer"]})
                log(f"  EEGNet {epochs_eegnet} epochs: EER {100*mE['eer']:.2f}%, "
                    f"Top-1 {100*mE['top1']:.2f}%")

        for name, data in (("stage2_matched_stride.csv", out9),
                           ("stage2_eegnet_fair.csv", out10),
                           ("stage2_replay_attack.csv", out12)):
            if data:
                pd.DataFrame(data).to_csv(os.path.join(OUT, name), index=False)
        log(f"--- stage-2 tables written after fold {fi} ---")

    log("stage 2 complete")
    for f in sorted(os.listdir(OUT)):
        if f.startswith("stage2_"):
            print(f"\n### {f}")
            print(pd.read_csv(os.path.join(OUT, f)).to_markdown(index=False))
