#!/usr/bin/env python3
"""
ceiling_vs_model.py — Το μοντέλο παρακολουθεί την οροφή κάθε φαρμάκου;

Το `target_quality.py` έδειξε ότι η οροφή του `pcc_within_drug` ΔΕΝ είναι ένας
αριθμός: κυμαίνεται 0,22–0,93 ανά φάρμακο και προβλέπεται από το πόση
κατατάξιμη διακύμανση έχει το ίδιο το φάρμακο στα κύτταρα
(Spearman(r_within, var_signal) = +0,82), όχι από τον θόρυβο μέτρησης ούτε από
το censoring. Άρα η σύγκριση «μοντέλο 0,574 έναντι οροφής 0,754» είναι μέσος
όρος πάνω σε ανομοιογενές μείγμα και κρύβει το ερώτημα που μετράει:

    Όπου ΥΠΑΡΧΕΙ κατατάξιμο σήμα κυττάρων, το βρίσκει το μοντέλο;

Δύο δυνατές απαντήσεις, με εντελώς διαφορετικές συνέπειες:

  * Το per-drug PCC του μοντέλου ΣΥΣΧΕΤΙΖΕΤΑΙ με την οροφή -> το μοντέλο
    εξάγει ό,τι υπάρχει, και ο χαμηλός μέσος όρος οφείλεται στα φάρμακα που
    δεν έχουν τίποτα να κατατάξουν. Η αρχιτεκτονική δεν φταίει.
  * Το per-drug PCC είναι ΕΠΙΠΕΔΟ ανεξάρτητα από την οροφή -> το μοντέλο δεν
    χρησιμοποιεί πληροφορία κυττάρου καθόλου· αναπαράγει τον μέσο ανά κύτταρο
    και τίποτα παραπάνω. Αυτό συμφωνεί με το §7 και είναι το σοβαρό σενάριο.

    python ceiling_vs_model.py --run ../results/kfold_v2/<run_dir> --data ../dataset
    python ceiling_vs_model.py --selftest
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MIN_CELLS = 20


def log(m: str) -> None:
    print(m, flush=True)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std(ddof=1) < 1e-12 or b.std(ddof=1) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def per_drug_pcc(pred: np.ndarray, true: np.ndarray, drug: np.ndarray,
                 min_cells: int = MIN_CELLS) -> pd.DataFrame:
    """PCC μοντέλου μέσα σε κάθε φάρμακο — ίδιος ορισμός με το analyse_folds."""
    df = pd.DataFrame({"p": pred, "t": true, "d": drug})
    rows = []
    for name, sub in df.groupby("d", sort=False):
        if len(sub) < min_cells:
            continue
        r = _pcc(sub["p"].to_numpy(), sub["t"].to_numpy())
        if np.isfinite(r):
            rows.append({"drug_name": name, "n_cells_test": int(len(sub)),
                         "pcc_model": r})
    return pd.DataFrame(rows)


def load_run(run_dir: str) -> Dict[str, np.ndarray]:
    """
    Συνενώνει τα test των folds. Κάθε group εμφανίζεται ακριβώς μία φορά στο
    test (εγγύηση του make_folds), άρα η συνένωση είναι out-of-fold πρόβλεψη
    για όλο το dataset, χωρίς επικάλυψη.
    """
    folds = sorted(glob.glob(os.path.join(run_dir, "s*_f*")))
    if not folds:
        raise FileNotFoundError(
            f"δεν βρέθηκαν φάκελοι fold (s*_f*) στο {run_dir}")
    P, T, I, used = [], [], [], []
    for f in folds:
        need = [os.path.join(f, n) for n in
                ("test_pred.npy", "test_true.npy", "test_idx.npy")]
        if not all(os.path.exists(x) for x in need):
            log(f"  παραλείπεται {os.path.basename(f)} (λείπουν .npy)")
            continue
        p, t, i = (np.load(x) for x in need)
        if not (len(p) == len(t) == len(i)):
            raise ValueError(f"{f}: ασύμβατα μήκη "
                             f"pred={len(p)} true={len(t)} idx={len(i)}")
        P.append(p.ravel()); T.append(t.ravel()); I.append(i.ravel())
        used.append(os.path.basename(f))
    if not P:
        raise FileNotFoundError(f"κανένα fold με .npy στο {run_dir}")
    idx = np.concatenate(I)
    if len(np.unique(idx)) != len(idx):
        log(f"  ΠΡΟΣΟΧΗ: {len(idx) - len(np.unique(idx))} επαναλαμβανόμενοι "
            f"δείκτες — πιθανόν πολλαπλοί seeds στον ίδιο φάκελο")
    return {"pred": np.concatenate(P), "true": np.concatenate(T),
            "idx": idx, "folds": used}


def efficiency(tab: pd.DataFrame) -> Dict[str, float]:
    """
    Πόσο από το διαθέσιμο περιθώριο πιάνει το μοντέλο, ανά φάρμακο.

    Η οροφή είναι sqrt(r_within) ανά φάρμακο. Η «απόδοση» είναι ο λόγος
    pcc_model / οροφή. Ο λόγος είναι ασταθής όταν η οροφή είναι μικρή, γι'
    αυτό αναφέρεται και η διάμεσος και ο Spearman, που δεν εξαρτάται από
    κλίμακα.
    """
    t = tab.dropna(subset=["pcc_model", "pcc_ceiling"])
    if len(t) < 5:
        return {"n_drugs": int(len(t))}
    rho = float(t["pcc_model"].corr(t["pcc_ceiling"], method="spearman"))
    eff = (t["pcc_model"] / t["pcc_ceiling"]).replace([np.inf, -np.inf], np.nan)
    out = {
        "n_drugs": int(len(t)),
        "pcc_model_mean": float(t["pcc_model"].mean()),
        "pcc_ceiling_mean": float(t["pcc_ceiling"].mean()),
        "spearman_model_vs_ceiling": rho,
        "efficiency_mean": float(eff.mean()),
        "efficiency_median": float(eff.median()),
    }
    if len(t) >= 6:
        from scipy.stats import spearmanr
        out["spearman_p"] = float(spearmanr(t["pcc_model"],
                                            t["pcc_ceiling"]).pvalue)
    return out


# ────────────────────────────────────────────────────────────────────
def _selftest() -> None:
    rng = np.random.default_rng(0)

    # per_drug_pcc: γνωστές συσχετίσεις ανά φάρμακο
    rows = []
    for name, r_target in (("A", 0.9), ("B", 0.3)):
        t = rng.normal(0, 1, 500)
        p = r_target * t + np.sqrt(1 - r_target ** 2) * rng.normal(0, 1, 500)
        rows += [{"d": name, "t": t[i], "p": p[i]} for i in range(500)]
    df = pd.DataFrame(rows)
    got = per_drug_pcc(df["p"].to_numpy(), df["t"].to_numpy(),
                       df["d"].to_numpy()).set_index("drug_name")
    assert abs(got.loc["A", "pcc_model"] - 0.9) < 0.05, got
    assert abs(got.loc["B", "pcc_model"] - 0.3) < 0.08, got
    log(f"  per_drug_pcc: A={got.loc['A','pcc_model']:.3f} (στόχος 0,90), "
        f"B={got.loc['B','pcc_model']:.3f} (στόχος 0,30) — OK")

    small = pd.DataFrame({"d": ["X"] * 5, "p": rng.normal(0, 1, 5),
                          "t": rng.normal(0, 1, 5)})
    assert len(per_drug_pcc(small["p"].to_numpy(), small["t"].to_numpy(),
                            small["d"].to_numpy())) == 0
    log("  φάρμακα κάτω από το κατώφλι: αγνοούνται — OK")

    # efficiency: δύο σενάρια με γνωστή απάντηση
    ceil = np.linspace(0.4, 0.95, 30)
    tracking = pd.DataFrame({"pcc_ceiling": ceil,
                             "pcc_model": 0.7 * ceil + rng.normal(0, 0.02, 30)})
    e1 = efficiency(tracking)
    assert e1["spearman_model_vs_ceiling"] > 0.8, e1
    assert abs(e1["efficiency_median"] - 0.7) < 0.08, e1
    log(f"  σενάριο «παρακολουθεί»: Spearman "
        f"{e1['spearman_model_vs_ceiling']:+.3f}, απόδοση "
        f"{e1['efficiency_median']:.2f} — OK")

    flat = pd.DataFrame({"pcc_ceiling": ceil,
                         "pcc_model": 0.5 + rng.normal(0, 0.02, 30)})
    e2 = efficiency(flat)
    assert abs(e2["spearman_model_vs_ceiling"]) < 0.4, e2
    log(f"  σενάριο «επίπεδο»: Spearman "
        f"{e2['spearman_model_vs_ceiling']:+.3f} — OK")

    log("\nΟΛΑ ΤΑ SELFTEST ΠΕΡΑΣΑΝ")


# ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="φάκελος run με υποφακέλους s*_f*")
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--ceilings", default=None,
                    help="default: <data>/within_drug_reliability.csv")
    ap.add_argument("--min-cells", type=int, default=MIN_CELLS)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return
    if not a.run:
        ap.error("χρειάζεται --run (ή --selftest)")

    ceil_p = a.ceilings or os.path.join(a.data,
                                        "within_drug_reliability.csv")
    if not os.path.exists(ceil_p):
        raise FileNotFoundError(
            f"δεν βρέθηκε {ceil_p} — τρέξε πρώτα target_quality.py")
    ceil = pd.read_csv(ceil_p)
    ceil["pcc_ceiling"] = np.sqrt(ceil["r_within"].clip(lower=0))

    pairs = pd.read_parquet(os.path.join(a.data, "pairs.parquet"))
    run = load_run(a.run)
    log(f"folds: {len(run['folds'])} | προβλέψεις: {len(run['pred']):,}")

    if run["idx"].max() >= len(pairs):
        raise ValueError(
            f"δείκτης {run['idx'].max()} εκτός ορίων για pairs με "
            f"{len(pairs):,} γραμμές — το run έγινε σε ΑΛΛΗ έκδοση του "
            f"dataset. Ξανάτρεξε το μοντέλο στο τρέχον pairs.parquet.")

    drug = pairs["drug_name"].to_numpy()[run["idx"]]
    model = per_drug_pcc(run["pred"], run["true"], drug, a.min_cells)
    log(f"φάρμακα με >= {a.min_cells} κύτταρα στο test: {len(model)}")

    tab = model.merge(ceil[["drug_name", "pcc_ceiling", "r_within",
                            "var_signal", "frac_cens"]],
                      on="drug_name", how="inner")
    if tab.empty:
        raise SystemExit("κανένα κοινό φάρμακο μεταξύ run και οροφών")

    log("\n" + "=" * 74)
    log("ΜΟΝΤΕΛΟ ΕΝΑΝΤΙ ΟΡΟΦΗΣ, ΑΝΑ ΦΑΡΜΑΚΟ")
    log("=" * 74)
    log(f"{'φάρμακο':>22} {'κύτταρα':>8} {'μοντέλο':>9} {'οροφή':>8} "
        f"{'απόδοση':>9} {'cens':>6}")
    for _, r in tab.sort_values("pcc_ceiling").iterrows():
        e = r["pcc_model"] / r["pcc_ceiling"] if r["pcc_ceiling"] > 0 else np.nan
        log(f"{str(r['drug_name'])[:22]:>22} {r['n_cells_test']:>8} "
            f"{r['pcc_model']:>9.3f} {r['pcc_ceiling']:>8.3f} "
            f"{e:>9.2f} {r['frac_cens']:>6.0%}")

    eff = efficiency(tab)
    log("-" * 74)
    log(f"  φάρμακα συγκρίσιμα        {eff['n_drugs']}")
    log(f"  μέσο PCC μοντέλου         {eff['pcc_model_mean']:.3f}")
    log(f"  μέση οροφή                {eff['pcc_ceiling_mean']:.3f}")
    log(f"  απόδοση (διάμεσος λόγος)  {eff['efficiency_median']:.2f}")
    log(f"  Spearman μοντέλο~οροφή    {eff['spearman_model_vs_ceiling']:+.3f}"
        + (f"  (p = {eff['spearman_p']:.4f})" if "spearman_p" in eff else ""))

    log("\n  ΑΝΑΓΝΩΣΗ:")
    rho = eff["spearman_model_vs_ceiling"]
    if rho > 0.5:
        log("  Το μοντέλο ΠΑΡΑΚΟΛΟΥΘΕΙ την οροφή: τα πηγαίνει καλύτερα εκεί")
        log("  όπου υπάρχει περισσότερο κατατάξιμο σήμα. Ο χαμηλός μέσος όρος")
        log("  οφείλεται στα φάρμακα χωρίς κατατάξιμη βιολογία, όχι στην")
        log("  αρχιτεκτονική. Τα cell-side ablations πρέπει να κριθούν στα")
        log("  φάρμακα με υψηλή οροφή, όπου υπάρχει τι να κερδηθεί.")
    elif rho < 0.2:
        log("  Το μοντέλο είναι ΕΠΙΠΕΔΟ ως προς την οροφή: δεν τα πάει")
        log("  καλύτερα εκεί όπου υπάρχει περισσότερο σήμα. Ισχυρή ένδειξη")
        log("  ότι δεν χρησιμοποιεί πληροφορία κυττάρου πέρα από τον μέσο")
        log("  ανά κύτταρο — συμφωνεί με το §7 του DRP_status.")
    else:
        log("  Ενδιάμεσο. Με αυτό το πλήθος φαρμάκων δεν διακρίνεται.")

    hi = tab[tab["var_signal"] >= 1.5]
    lo = tab[tab["var_signal"] < 1.5]
    if len(hi) >= 3 and len(lo) >= 3:
        log(f"\n  φάρμακα με πραγματικό εύρος (var_signal >= 1,5), "
            f"{len(hi)}: μοντέλο {hi['pcc_model'].mean():.3f} / "
            f"οροφή {hi['pcc_ceiling'].mean():.3f}")
        log(f"  φάρμακα με επίπεδη απόκριση, {len(lo)}: "
            f"μοντέλο {lo['pcc_model'].mean():.3f} / "
            f"οροφή {lo['pcc_ceiling'].mean():.3f}")

    out = os.path.join(a.run, "ceiling_vs_model.csv")
    tab.to_csv(out, index=False)
    json.dump(eff, open(os.path.join(a.run, "ceiling_vs_model.json"), "w"),
              indent=2, default=float)
    log(f"\nΓράφτηκε: {out}")


if __name__ == "__main__":
    main()
