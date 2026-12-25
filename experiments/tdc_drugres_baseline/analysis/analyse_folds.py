#!/usr/bin/env python3
"""
analyse_folds.py — ανάλυση των προβλέψεων ενός run του 3d_kfold_v2.py,
χωρίς νέο inference. Χρειάζεται test_idx.npy σε κάθε φάκελο fold.

Το ερώτημα: γιατί PCC 0.47 αλλά R² 0.08;

Σε blind-drug, ο κύριος άξονας διακύμανσης του ln(IC50) είναι η ταυτότητα του
φαρμάκου. Για ένα άγνωστο φάρμακο το μοντέλο δεν ξέρει τη συνολική δραστικότητά
του, οπότε κάθε φάρμακο παίρνει μια συστηματική μετατόπιση. Το MSE τιμωρεί αυτή
τη μετατόπιση, το PCC εντός φαρμάκου τη συγχωρεί. Το script μετρά πόσο από το
σφάλμα είναι μετατόπιση ανά φάρμακο και πόσο πραγματικό σφάλμα κατάταξης.

    cd scripts
    python analyse_folds.py ../results/kfold_v2/<run_dir>
    python analyse_folds.py --selftest
"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd


# ────────────────────────────────────────────────────────────────────
# Καθαρές συναρτήσεις — ελέγξιμες
# ────────────────────────────────────────────────────────────────────
def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def decompose_mse(pred: np.ndarray, true: np.ndarray,
                  drug: np.ndarray) -> Dict[str, float]:
    """
    MSE = (μετατόπιση ανά φάρμακο)² + (σφάλμα εντός φαρμάκου)²

    Για κάθε φάρμακο d: b_d = mean(pred_d) - mean(true_d) είναι η μετατόπιση.
    Το υπόλοιπο σφάλμα, αφού αφαιρεθεί η μετατόπιση, είναι ό,τι το μοντέλο
    χάνει στην κατάταξη μέσα στο φάρμακο.

    Η ταυτότητα είναι ακριβής: mean((p-t)²) = mean(b_d²·w_d) + mean(resid²)
    όπου το άθροισμα γίνεται σταθμισμένα με το πλήθος γραμμών ανά φάρμακο.
    """
    df = pd.DataFrame({"p": pred, "t": true, "d": drug})
    g = df.groupby("d", sort=False)
    bias = (g["p"].transform("mean") - g["t"].transform("mean")).to_numpy()
    resid = (df["p"] - df["t"]).to_numpy() - bias

    mse = float(np.mean((df["p"] - df["t"]) ** 2))
    mse_bias = float(np.mean(bias ** 2))
    mse_resid = float(np.mean(resid ** 2))
    return {
        "mse": mse,
        "mse_from_drug_offset": mse_bias,
        "mse_within_drug": mse_resid,
        "frac_from_drug_offset": mse_bias / mse if mse > 0 else float("nan"),
        "identity_error": abs(mse - (mse_bias + mse_resid)),
    }


def correlation_split(pred: np.ndarray, true: np.ndarray, drug: np.ndarray,
                      min_n: int = 20) -> Dict[str, float]:
    """
    PCC εντός φαρμάκου (μέσος όρος ανά φάρμακο, μόνο φάρμακα με >= min_n
    κύτταρα) και PCC μεταξύ φαρμάκων (στους μέσους όρους ανά φάρμακο).
    """
    df = pd.DataFrame({"p": pred, "t": true, "d": drug})

    within: List[float] = []
    for _, sub in df.groupby("d", sort=False):
        if len(sub) >= min_n:
            r = _pcc(sub["p"].to_numpy(), sub["t"].to_numpy())
            if not np.isnan(r):
                within.append(r)

    m = df.groupby("d", sort=False)[["p", "t"]].mean()
    across = _pcc(m["p"].to_numpy(), m["t"].to_numpy())

    return {
        "pcc_overall": _pcc(pred, true),
        "pcc_within_drug_mean": float(np.mean(within)) if within else float("nan"),
        "pcc_within_drug_median": float(np.median(within)) if within else float("nan"),
        "n_drugs_within": len(within),
        "pcc_across_drugs": across,
        "n_drugs_total": int(df["d"].nunique()),
    }


def spread_stats(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """Συρρίκνωση: αν sd(pred) << sd(true), το μοντέλο παλινδρομεί στον μέσο."""
    sp, st = float(pred.std(ddof=1)), float(true.std(ddof=1))
    return {
        "sd_pred": sp, "sd_true": st,
        "sd_ratio": sp / st if st > 0 else float("nan"),
        "mean_pred": float(pred.mean()), "mean_true": float(true.mean()),
        "offset": float(pred.mean() - true.mean()),
    }


# ────────────────────────────────────────────────────────────────────
def _selftest() -> None:
    rng = np.random.default_rng(0)

    # ── 1. Η ταυτότητα της διάσπασης MSE ισχύει ακριβώς
    n_d, n_c = 40, 100
    drug = np.repeat(np.arange(n_d), n_c)
    true = rng.normal(0, 1, n_d * n_c) + np.repeat(rng.normal(0, 3, n_d), n_c)
    pred = true + rng.normal(0, 0.5, n_d * n_c)
    r = decompose_mse(pred, true, drug)
    assert r["identity_error"] < 1e-9, r
    print(f"   ταυτότητα MSE: σφάλμα {r['identity_error']:.2e}  OK")

    # ── 2. Καθαρή μετατόπιση ανά φάρμακο -> όλο το MSE από offset
    off = np.repeat(rng.normal(0, 2, n_d), n_c)
    r = decompose_mse(true + off, true, drug)
    assert r["frac_from_drug_offset"] > 0.999, r
    print(f"   μόνο offset: frac {r['frac_from_drug_offset']:.4f}  OK")

    # ── 3. Καθαρός θόρυβος εντός φαρμάκου, μηδενική μετατόπιση
    noise = rng.normal(0, 1, n_d * n_c)
    noise -= np.repeat(pd.Series(noise).groupby(drug).mean().to_numpy(), n_c)
    r = decompose_mse(true + noise, true, drug)
    assert r["frac_from_drug_offset"] < 1e-6, r
    print(f"   μόνο εντός : frac {r['frac_from_drug_offset']:.2e}  OK")

    # ── 4. Το σενάριο που υποψιαζόμαστε: τέλεια κατάταξη εντός φαρμάκου,
    #       μηδενική γνώση της δραστικότητας του φαρμάκου.
    drug_mean = np.repeat(rng.normal(0, 3, n_d), n_c)
    within_true = rng.normal(0, 1, n_d * n_c)
    t = drug_mean + within_true
    p = within_true + t.mean()          # ξέρει το εντός, αγνοεί το μεταξύ
    cs = correlation_split(p, t, drug)
    assert cs["pcc_within_drug_mean"] > 0.99, cs
    assert abs(cs["pcc_across_drugs"]) < 0.3, cs
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    assert r2 < 0.2, r2
    print(f"   σενάριο blind-drug: εντός {cs['pcc_within_drug_mean']:.3f} | "
          f"μεταξύ {cs['pcc_across_drugs']:+.3f} | "
          f"συνολικό {cs['pcc_overall']:.3f} | R² {r2:+.3f}  OK")

    # ── 5. Συρρίκνωση
    s = spread_stats(t * 0.4, t)
    assert abs(s["sd_ratio"] - 0.4) < 1e-6, s
    print(f"   συρρίκνωση : λόγος {s['sd_ratio']:.3f}  OK")

    print("\nselftest: ΟΛΑ ΠΕΡΑΣΑΝ")


# ────────────────────────────────────────────────────────────────────
def main() -> None:
    if "--selftest" in sys.argv:
        _selftest()
        return

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        print(__doc__)
        raise SystemExit(1)
    run_dir = os.path.abspath(args[0])

    cfg_path = os.path.join(run_dir, "cfg.json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"δεν βρέθηκε cfg.json στο {run_dir}")
    cfg = json.load(open(cfg_path))

    data_dir = cfg.get("data_dir", "../dataset")
    pq = os.path.join(data_dir, "pairs.parquet")
    pairs = (pd.read_parquet(pq) if os.path.exists(pq)
             else pd.read_pickle(os.path.join(data_dir, "pairs.pkl")))
    print(f"pairs: {len(pairs):,} γραμμές από {data_dir}")

    fold_dirs = sorted(d for d in glob.glob(os.path.join(run_dir, "s*_f*"))
                       if os.path.isdir(d))
    if not fold_dirs:
        raise SystemExit(f"δεν βρέθηκαν φάκελοι fold στο {run_dir}")

    rows, skipped = [], []
    for fd in fold_dirs:
        name = os.path.basename(fd)
        f_idx = os.path.join(fd, "test_idx.npy")
        if not os.path.exists(f_idx):
            skipped.append(name)
            continue
        idx = np.load(f_idx)
        pred = np.load(os.path.join(fd, "test_pred.npy")).ravel()
        true = np.load(os.path.join(fd, "test_true.npy")).ravel()
        if not (len(idx) == len(pred) == len(true)):
            raise SystemExit(f"{name}: ασυμφωνία μηκών "
                             f"idx {len(idx)} pred {len(pred)} true {len(true)}")

        sub = pairs.iloc[idx]
        drug = sub["smiles"].to_numpy()       # ομαδοποίηση ανά δομή
        cell = sub["cosmic_id"].to_numpy()

        # ΕΠΑΛΗΘΕΥΣΗ: το true από τον δίσκο πρέπει να ταιριάζει με το pairs
        y_ref = sub["ln_ic50"].to_numpy(dtype=np.float64)
        dev = float(np.max(np.abs(y_ref - true)))
        if dev > 1e-3:
            raise SystemExit(
                f"{name}: το test_true.npy δεν ταιριάζει με το pairs "
                f"(max απόκλιση {dev:.4f}) — λάθος σειρά ή λάθος dataset")

        rec = {"fold_dir": name}
        rec.update(correlation_split(pred, true, drug))
        rec.update(decompose_mse(pred, true, drug))
        rec.update(spread_stats(pred, true))
        rec["pcc_within_cell_mean"] = float(np.nanmean([
            _pcc(s["p"].to_numpy(), s["t"].to_numpy())
            for _, s in pd.DataFrame({"p": pred, "t": true, "c": cell})
            .groupby("c", sort=False) if len(s) >= 20] or [np.nan]))
        rows.append(rec)

    if skipped:
        print(f"\nΠΑΡΑΛΕΙΦΘΗΚΑΝ (χωρίς test_idx.npy): {', '.join(skipped)}")
        print("Αυτά είναι runs από έκδοση πριν την προσθήκη του test_idx.\n")
    if not rows:
        raise SystemExit("κανένα fold με test_idx.npy")

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(run_dir, "fold_analysis.csv"), index=False)

    print("\n" + "=" * 78)
    print("ΑΝΑΛΥΣΗ ΑΝΑ ΦΑΡΜΑΚΟ")
    print("=" * 78)
    print(f"{'fold':<10} {'PCC ολ.':>8} {'εντός':>8} {'μεταξύ':>8} "
          f"{'MSE':>7} {'απο offset':>11} {'sd λόγος':>9}")
    for _, r in d.iterrows():
        print(f"{r.fold_dir:<10} {r.pcc_overall:>8.3f} "
              f"{r.pcc_within_drug_mean:>8.3f} {r.pcc_across_drugs:>+8.3f} "
              f"{r.mse:>7.3f} {100*r.frac_from_drug_offset:>10.1f}% "
              f"{r.sd_ratio:>9.3f}")
    print("-" * 78)
    print(f"{'ΜΕΣΟΣ':<10} {d.pcc_overall.mean():>8.3f} "
          f"{d.pcc_within_drug_mean.mean():>8.3f} "
          f"{d.pcc_across_drugs.mean():>+8.3f} "
          f"{d.mse.mean():>7.3f} "
          f"{100*d.frac_from_drug_offset.mean():>10.1f}% "
          f"{d.sd_ratio.mean():>9.3f}")

    print(f"\n  PCC εντός φαρμάκου   : {d.pcc_within_drug_mean.mean():.3f} "
          f"± {d.pcc_within_drug_mean.std(ddof=1):.3f}")
    print(f"  PCC μεταξύ φαρμάκων  : {d.pcc_across_drugs.mean():+.3f} "
          f"± {d.pcc_across_drugs.std(ddof=1):.3f}")
    print(f"  PCC εντός κυττάρου   : {d.pcc_within_cell_mean.mean():.3f}")
    print(f"\n  ποσοστό MSE από μετατόπιση ανά φάρμακο: "
          f"{100*d.frac_from_drug_offset.mean():.1f}%")
    print(f"  λόγος sd(pred)/sd(true): {d.sd_ratio.mean():.3f}  "
          f"(1.0 = σωστό εύρος, <1 = συρρίκνωση προς τον μέσο)")
    print(f"  μέγιστο σφάλμα ταυτότητας MSE: {d.identity_error.max():.2e}")

    print("\n  ΕΡΜΗΝΕΙΑ:")
    f_off = d.frac_from_drug_offset.mean()
    if f_off > 0.6:
        print(f"    Το {100*f_off:.0f}% του σφάλματος είναι ΜΕΤΑΤΟΠΙΣΗ ΑΝΑ ΦΑΡΜΑΚΟ:")
        print("    το μοντέλο δεν ξέρει τη συνολική δραστικότητα ενός άγνωστου")
        print("    φαρμάκου. Αυτό είναι το εγγενές όριο του blind-drug και")
        print("    εξηγεί το χαμηλό R² με αξιοπρεπές PCC. Η πληροφορία στόχων")
        print("    (drug-target) επιτίθεται ακριβώς σε αυτό το κενό.")
    else:
        print(f"    Μόνο το {100*f_off:.0f}% του σφάλματος είναι μετατόπιση ανά")
        print("    φαρμάκου· το υπόλοιπο είναι σφάλμα κατάταξης εντός φαρμάκου,")
        print("    που σημαίνει ότι η αδυναμία ΔΕΝ εξηγείται από την άγνοια")
        print("    δραστικότητας και το περιθώριο είναι στο μοντέλο κυττάρου.")
    if d.sd_ratio.mean() < 0.7:
        print(f"    Επιπλέον, sd(pred)/sd(true) = {d.sd_ratio.mean():.2f}: οι")
        print("    προβλέψεις είναι συρρικνωμένες προς τον μέσο όρο, τυπικό")
        print("    αποτέλεσμα εκπαίδευσης με MSE υπό αβεβαιότητα.")
    print("=" * 78)
    print(f"Αποθηκεύτηκε: {os.path.join(run_dir, 'fold_analysis.csv')}")


if __name__ == "__main__":
    main()
