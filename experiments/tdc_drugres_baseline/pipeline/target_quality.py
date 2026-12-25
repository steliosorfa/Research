#!/usr/bin/env python3
"""
target_quality.py — Πόσο από τον στόχο είναι μετρήσιμο σήμα;

Τρέχει ΜΟΝΟ πάνω στο dataset, χωρίς εκπαίδευση, σε δευτερόλεπτα. Απαντά σε
τρία ερωτήματα που καθορίζουν πώς ερμηνεύεται κάθε μετρική του πρωτοκόλλου:

1. Η αξιοπιστία του ln(IC50) διαφέρει μεταξύ censored και uncensored τιμών;
   Αν τα censored είναι πολύ λιγότερο αξιόπιστα, τότε η οροφή PCC δεν είναι
   μία: είναι υψηλή για το 35% uncensored και χαμηλή για το 65% censored.

2. Ποια είναι η οροφή του **pcc_within_drug** συγκεκριμένα;
   Αυτή είναι πλέον η κεντρική μετρική για τα cell-side ablations (§6.3 του
   DRP_status.md), και η συνολική αξιοπιστία δεν την δίνει: το within-drug
   PCC κατατάσσει ΚΥΤΤΑΡΑ μέσα σε ένα φάρμακο, άρα η σωστή οροφή είναι η
   συσχέτιση των επαναλήψεων ΜΕΣΑ στο ίδιο φάρμακο.

3. Τα φάρμακα που είναι σχεδόν εξ ολοκλήρου censored έχουν διακύμανση
   μέσα τους; Αν ναι, είναι διακύμανση προεκβολής, όχι δραστικότητας —
   δηλαδή «κατατάξιμο» σήμα που δεν αντιστοιχεί σε τίποτα μετρημένο.

    python target_quality.py --data ../dataset
    python target_quality.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

MIN_PAIRS = 50          # ελάχιστα ζεύγη επαναλήψεων για εκτίμηση αξιοπιστίας
MIN_CELLS_PER_DRUG = 20  # ίδιο κατώφλι με το correlation_split του analyse_folds


def log(m: str) -> None:
    print(m, flush=True)


# ────────────────────────────────────────────────────────────────────
# Καθαρές συναρτήσεις
# ────────────────────────────────────────────────────────────────────
def replicate_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """
    Αξιοπιστία από ζεύγη επαναλήψεων.

        var(a - b) = 2σ²   ->  σ = σφάλμα ανά μέτρηση
        r(a, b)            ->  αξιοπιστία, οροφή PCC = sqrt(r)

    Η σ υπολογίζεται γύρω από τον ΜΕΣΟ της διαφοράς, άρα τυχόν συστηματική
    μετατόπιση μεταξύ των δύο επαναλήψεων ΔΕΝ προσμετράται στο σ· δίνεται
    χωριστά ως mean_signed_diff.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    var_noise = float(np.var(diff, ddof=1) / 2.0) if len(a) > 1 else float("nan")
    rel = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else float("nan")
    return {
        "n_pairs": int(len(a)),
        "replicate_pearson": rel,
        "mean_signed_diff": float(diff.mean()),
        "sigma_per_measurement": float(np.sqrt(var_noise)),
        "var_observed": float(np.var(np.concatenate([a, b]), ddof=1)),
        "pcc_ceiling": float(np.sqrt(rel)) if rel > 0 else float("nan"),
        "r2_ceiling": float(rel) if rel > 0 else float("nan"),
        "rmse_floor": float(np.sqrt(var_noise)),
    }


def within_drug_reliability(dup: pd.DataFrame,
                            min_cells: int = MIN_CELLS_PER_DRUG) -> Dict[str, float]:
    """
    Οροφή του pcc_within_drug.

    Για κάθε φάρμακο με >= min_cells ζεύγη επαναλήψεων, η συσχέτιση των δύο
    επαναλήψεων ΜΕΣΑ στο φάρμακο είναι η αξιοπιστία της κατάταξης κυττάρων
    για εκείνο το φάρμακο. Ο μέσος όρος αυτών είναι η οροφή που πρέπει να
    συγκριθεί με το `pcc_within_drug_mean` του μοντέλου — με τον ίδιο τρόπο
    μέσου όρου που χρησιμοποιεί το analyse_folds.py.

    ΠΡΟΣΟΧΗ στην ερμηνεία: η οροφή για την κατάταξη είναι sqrt(r_within),
    όπως και στη συνολική περίπτωση.
    """
    recs = []
    for name, sub in dup.groupby("drug_name", sort=False):
        if len(sub) < min_cells:
            continue
        a = sub["ln_ic50_rep1"].to_numpy(dtype=float)
        b = sub["ln_ic50_rep2"].to_numpy(dtype=float)
        if a.std(ddof=1) < 1e-12 or b.std(ddof=1) < 1e-12:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(r):
            continue
        # διάσπαση διακύμανσης ΜΕΣΑ στο φάρμακο:
        #   var(παρατηρούμενο) = var(σήμα) + σ²
        # Αν var(σήμα) <= 0, η φαινομενική διακύμανση κυττάρων είναι ΟΛΗ
        # θόρυβος μέτρησης: δεν υπάρχει κατάταξη να προβλεφθεί.
        var_noise = float(np.var(a - b, ddof=1) / 2.0)
        var_obs = float(np.var(np.concatenate([a, b]), ddof=1))
        recs.append({
            "drug_name": name, "n_cells": int(len(sub)), "r_within": r,
            "sigma": float(np.sqrt(var_noise)), "var_obs": var_obs,
            "var_signal": var_obs - var_noise,
        })
    if not recs:
        return {"n_drugs": 0}

    tab = pd.DataFrame(recs)
    rs = tab["r_within"].to_numpy()
    pos = np.clip(rs, 0.0, None)
    return {
        "n_drugs": int(len(rs)),
        "r_within_mean": float(rs.mean()),
        "r_within_median": float(np.median(rs)),
        "r_within_sd": float(rs.std(ddof=1)) if len(rs) > 1 else 0.0,
        "r_within_se": (float(rs.std(ddof=1) / np.sqrt(len(rs)))
                        if len(rs) > 1 else 0.0),
        "pcc_within_ceiling_mean": float(np.sqrt(pos).mean()),
        "pcc_within_ceiling_median": float(np.sqrt(np.median(pos))),
        "n_negative": int((rs < 0).sum()),
        "n_noise_exceeds_signal": int((tab["var_signal"] <= 0).sum()),
        "_per_drug": tab,
    }


def across_drug_reliability(dup: pd.DataFrame,
                            min_cells: int = MIN_CELLS_PER_DRUG) -> Dict[str, float]:
    """
    Οροφή του `pcc_across_drugs` — ΞΕΧΩΡΙΣΤΗ από την οροφή του within.

    Η συνολική αξιοπιστία (r σε όλα τα ζεύγη μαζί) ΔΕΝ είναι η οροφή καμίας
    από τις δύο μετρικές: κυριαρχείται από τη διακύμανση ΜΕΤΑΞΥ φαρμάκων, η
    οποία είναι τεράστια και τέλεια «αξιόπιστη» (και οι δύο επαναλήψεις
    ξέρουν ποιο φάρμακο είναι). Ακριβώς όπως το §5γ έσπασε το PCC, πρέπει να
    σπάσει και η αξιοπιστία:

        οροφή pcc_within_drug   -> r επαναλήψεων ΜΕΣΑ σε κάθε φάρμακο
        οροφή pcc_across_drugs  -> r επαναλήψεων στους ΜΕΣΟΥΣ ανά φάρμακο
    """
    g = dup.groupby("drug_name", sort=False)
    m = pd.DataFrame({
        "n": g.size(),
        "a": g["ln_ic50_rep1"].mean(),
        "b": g["ln_ic50_rep2"].mean(),
    })
    m = m[m["n"] >= min_cells]
    if len(m) < 5:
        return {"n_drugs": int(len(m))}
    rs = replicate_stats(m["a"].to_numpy(), m["b"].to_numpy())
    rs["n_drugs"] = int(len(m))
    return rs


def censoring_structure(pairs: pd.DataFrame) -> Dict[str, object]:
    """
    Πού κάθεται το censoring: ανά φάρμακο, και πόση διακύμανση μένει.

    Το κρίσιμο: ένα φάρμακο 100% censored έχει ΜΗΔΕΝ μετρημένη κατάταξη
    κυττάρων — ό,τι διακύμανση δείχνει είναι διαφορές στην προεκβολή της
    καμπύλης. Αν τέτοια φάρμακα είναι πολλά και έχουν μεγάλη φαινομενική
    διακύμανση, το pcc_within_drug μετράει εν μέρει κατάταξη προεκβολών.
    """
    g = pairs.groupby("drug_name", sort=False)
    per_drug = pd.DataFrame({
        "n_cells": g["ln_ic50"].size(),
        "frac_cens": g["censored"].mean(),
        "sd_all": g["ln_ic50"].std(ddof=1),
    })
    unc = pairs[~pairs["censored"]].groupby("drug_name", sort=False)["ln_ic50"]
    per_drug["n_uncens"] = unc.size().reindex(per_drug.index).fillna(0).astype(int)
    per_drug["sd_uncens"] = unc.std(ddof=1).reindex(per_drug.index)

    buckets = [(0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.999), (0.999, 1.001)]
    rows = []
    for lo, hi in buckets:
        m = (per_drug["frac_cens"] >= lo) & (per_drug["frac_cens"] < hi)
        if not m.any():
            continue
        rows.append({
            "bucket": f"[{lo:.0%}, {hi:.0%})" if hi <= 1.0 else "100%",
            "n_drugs": int(m.sum()),
            "n_pairs": int(per_drug.loc[m, "n_cells"].sum()),
            "mean_sd_all": float(per_drug.loc[m, "sd_all"].mean()),
            "mean_sd_uncensored": float(per_drug.loc[m, "sd_uncens"].mean()),
        })

    fully = per_drug[per_drug["frac_cens"] > 0.999]
    return {
        "n_drugs": int(len(per_drug)),
        "frac_censored_overall": float(pairs["censored"].mean()),
        "drugs_fully_censored": int(len(fully)),
        "pairs_in_fully_censored_drugs": int(fully["n_cells"].sum()),
        "mean_sd_in_fully_censored_drugs": (float(fully["sd_all"].mean())
                                            if len(fully) else float("nan")),
        "by_bucket": rows,
        "_per_drug": per_drug,
    }


def raw_censoring(cache_dir: str) -> Dict[str, Dict[str, float]]:
    """
    Censoring στα ΑΚΑΤΕΡΓΑΣΤΑ αρχεία του Sanger, πριν από οποιαδήποτε δική μας
    επεξεργασία.

    Απαντά το μόνο ερώτημα που μετράει για την υπεράσπιση της εργασίας: το
    64,7% είναι δικό μας κατασκεύασμα ή ιδιότητα του GDSC; Αν τα ακατέργαστα
    αρχεία δείχνουν το ίδιο, ο αγωγός μας το κληρονόμησε και δεν το δημιούργησε.
    """
    out: Dict[str, Dict[str, float]] = {}
    for tag in ("GDSC1", "GDSC2"):
        f = os.path.join(cache_dir, f"{tag}_fitted_dose_response_24Jul22.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, usecols=lambda c: c.upper() in
                         {"DRUG_NAME", "LN_IC50", "MAX_CONC", "MIN_CONC"})
        df.columns = [c.upper() for c in df.columns]
        cen = df.LN_IC50 > np.log(df.MAX_CONC)
        low = df.LN_IC50 < np.log(df.MIN_CONC)
        per_drug = df.groupby("DRUG_NAME", sort=False).apply(
            lambda g: float((g.LN_IC50 > np.log(g.MAX_CONC)).mean()),
            include_groups=False)
        out[tag] = {
            "n_rows": int(len(df)),
            "n_drugs": int(df.DRUG_NAME.nunique()),
            "frac_censored_above_max": float(cen.mean()),
            "frac_below_min": float(low.mean()),
            "frac_in_range": float((~cen & ~low).mean()),
            "var_all": float(df.LN_IC50.var(ddof=1)),
            "var_uncensored": float(df.loc[~cen, "LN_IC50"].var(ddof=1)),
            "drugs_over_80pct": int((per_drug > 0.8).sum()),
            "drugs_fully": int((per_drug > 0.999).sum()),
            "max_conc_median_uM": float(df.MAX_CONC.median()),
        }
    return out


def attach_censoring(dup: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Κάθε ζεύγος επαναλήψεων παίρνει το max_conc του φαρμάκου του και τη
    θέση κάθε επανάληψης σε σχέση με αυτό.

    Το max_conc δεν υπάρχει στο dup_pairs.csv, και η γραμμή που επιβίωσε
    στο pairs.parquet μπορεί να είναι από άλλο dataset απ' ό,τι το ζεύγος.
    Γι' αυτό: πρώτα (drug_name, dataset), μετά fallback σε (drug_name).
    """
    by_dd = (pairs.groupby(["drug_name", "dataset"], sort=False)["max_conc"]
             .median().rename("mc_dd").reset_index())
    by_d = (pairs.groupby("drug_name", sort=False)["max_conc"]
            .median().rename("mc_d").reset_index())

    out = dup.merge(by_dd, on=["drug_name", "dataset"], how="left") \
             .merge(by_d, on="drug_name", how="left")
    out["max_conc"] = out["mc_dd"].fillna(out["mc_d"])
    out = out.drop(columns=["mc_dd", "mc_d"])

    mc = out["max_conc"].to_numpy(dtype=float)
    ok = np.isfinite(mc) & (mc > 0)
    thr = np.full(len(out), np.inf)
    thr[ok] = np.log(mc[ok])
    out["cens1"] = out["ln_ic50_rep1"].to_numpy(dtype=float) > thr
    out["cens2"] = out["ln_ic50_rep2"].to_numpy(dtype=float) > thr
    out["n_cens"] = out["cens1"].astype(int) + out["cens2"].astype(int)
    return out


# ────────────────────────────────────────────────────────────────────
def _selftest() -> None:
    """Συνθετικά δεδομένα γνωστής απάντησης."""
    rng = np.random.default_rng(0)

    # 1. replicate_stats ανακτά γνωστό σ και γνωστή αξιοπιστία
    n, sd_sig, sd_noise = 40000, 2.5, 1.15
    sig = rng.normal(0, sd_sig, n)
    a = sig + rng.normal(0, sd_noise, n)
    b = sig + rng.normal(0, sd_noise, n)
    r = replicate_stats(a, b)
    rel_true = sd_sig ** 2 / (sd_sig ** 2 + sd_noise ** 2)
    assert abs(r["replicate_pearson"] - rel_true) < 0.01, r
    assert abs(r["sigma_per_measurement"] - sd_noise) < 0.02, r
    assert abs(r["pcc_ceiling"] - np.sqrt(rel_true)) < 0.01, r
    log(f"  replicate_stats: r={r['replicate_pearson']:.4f} "
        f"(θεωρητικό {rel_true:.4f}), σ={r['sigma_per_measurement']:.4f} "
        f"(αληθινό {sd_noise}) — OK")

    # η συστηματική μετατόπιση δεν μολύνει το σ
    r2 = replicate_stats(a + 0.5, b)
    assert abs(r2["mean_signed_diff"] - 0.5) < 0.02
    assert abs(r2["sigma_per_measurement"] - sd_noise) < 0.02
    log(f"  μετατόπιση +0,5 -> mean_signed_diff "
        f"{r2['mean_signed_diff']:+.3f}, σ αμετάβλητο — OK")

    # 2. within_drug_reliability: δύο φάρμακα με ΔΙΑΦΟΡΕΤΙΚΟ θόρυβο
    rows = []
    for drug, s in (("CLEAN", 0.3), ("NOISY", 3.0)):
        base = rng.normal(0, 2.0, 400)
        rows += [{"drug_name": drug,
                  "ln_ic50_rep1": base[i] + rng.normal(0, s),
                  "ln_ic50_rep2": base[i] + rng.normal(0, s)}
                 for i in range(400)]
    w = within_drug_reliability(pd.DataFrame(rows))
    assert w["n_drugs"] == 2, w
    assert w["r_within_mean"] > 0.4, w
    tab = w["_per_drug"]
    clean = tab.set_index("drug_name").loc["CLEAN", "r_within"]
    noisy = tab.set_index("drug_name").loc["NOISY", "r_within"]
    assert clean > noisy + 0.3, (clean, noisy)
    log(f"  CLEAN r={clean:.3f} > NOISY r={noisy:.3f} — OK")

    # across_drug_reliability: ξεχωριστή οροφή στους μέσους ανά φάρμακο
    rng3 = np.random.default_rng(7)
    rows2 = []
    for d in range(40):
        lvl = rng3.normal(0, 3.0)
        for c in range(50):
            base = lvl + rng3.normal(0, 1.0)
            rows2.append({"drug_name": f"D{d}",
                          "ln_ic50_rep1": base + rng3.normal(0, 1.2),
                          "ln_ic50_rep2": base + rng3.normal(0, 1.2)})
    dd = pd.DataFrame(rows2)
    ac = across_drug_reliability(dd)
    wi = within_drug_reliability(dd)
    assert ac["n_drugs"] == 40
    assert ac["replicate_pearson"] > wi["r_within_mean"] + 0.2, (ac, wi)
    log(f"  across r={ac['replicate_pearson']:.3f} >> within r="
        f"{wi['r_within_mean']:.3f} (όπως πρέπει: η μεταξύ-φαρμάκων "
        f"διακύμανση είναι αξιόπιστη) — OK")
    log(f"  within_drug_reliability: {w['n_drugs']} φάρμακα, "
        f"r μέσο {w['r_within_mean']:.3f}, οροφή PCC "
        f"{w['pcc_within_ceiling_mean']:.3f} — OK")

    # φάρμακα με λίγα κύτταρα αγνοούνται
    few = pd.DataFrame({"drug_name": ["X"] * 5,
                        "ln_ic50_rep1": rng.normal(0, 1, 5),
                        "ln_ic50_rep2": rng.normal(0, 1, 5)})
    assert within_drug_reliability(few)["n_drugs"] == 0
    log("  φάρμακα κάτω από το κατώφλι κυττάρων: αγνοούνται — OK")

    # 3. attach_censoring
    pairs = pd.DataFrame({
        "drug_name": ["A", "A", "B", "B"],
        "cosmic_id": [1, 2, 1, 2],
        "dataset": ["GDSC2"] * 4,
        "max_conc": [10.0, 10.0, 1.0, 1.0],
        "ln_ic50": [0.0, 3.0, 0.0, 3.0],
        "censored": [False, True, False, True],
    })
    dup = pd.DataFrame({
        "drug_name": ["A", "B"], "cosmic_id": [1, 1],
        "dataset": ["GDSC2", "GDSC2"],
        "ln_ic50_rep1": [1.0, 1.0],      # A: ln(10)=2.30 -> όχι· B: ln(1)=0 -> ναι
        "ln_ic50_rep2": [3.0, -1.0],     # A: ναι· B: όχι
    })
    att = attach_censoring(dup, pairs)
    assert list(att["cens1"]) == [False, True], att[["cens1", "cens2"]]
    assert list(att["cens2"]) == [True, False], att[["cens1", "cens2"]]
    assert list(att["n_cens"]) == [1, 1]
    log("  attach_censoring: κατώφλι ln(max_conc) ανά φάρμακο — OK")

    # fallback όταν λείπει το dataset του ζεύγους
    dup2 = dup.assign(dataset="GDSC1")
    att2 = attach_censoring(dup2, pairs)
    assert att2["max_conc"].notna().all(), "το fallback σε drug_name απέτυχε"
    log("  attach_censoring: fallback σε drug_name — OK")

    # 4. censoring_structure
    cs = censoring_structure(pairs)
    assert cs["n_drugs"] == 2 and abs(cs["frac_censored_overall"] - 0.5) < 1e-9
    assert cs["drugs_fully_censored"] == 0
    log(f"  censoring_structure: {cs['n_drugs']} φάρμακα, "
        f"{cs['frac_censored_overall']:.0%} censored — OK")

    log("\nΟΛΑ ΤΑ SELFTEST ΠΕΡΑΣΑΝ")


# ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--out", default=None,
                    help="πού να γραφτεί το json (default: <data>/target_quality.json)")
    ap.add_argument("--min-cells", type=int, default=MIN_CELLS_PER_DRUG,
                    help="ελάχιστα ζεύγη επαναλήψεων ανά φάρμακο για να μπει "
                         "στην εκτίμηση οροφής (default 20, ίδιο με το "
                         "analyse_folds.py). Χαμηλότερο = περισσότερα φάρμακα, "
                         "θορυβωδέστερο r ανά φάρμακο αλλά μεγαλύτερη ισχύς "
                         "στη σύγκριση με το censoring")
    ap.add_argument("--raw-cache", default=None,
                    help="φάκελος cache_raw — αναφέρει το censoring στα "
                         "ΑΚΑΤΕΡΓΑΣΤΑ αρχεία του Sanger, ώστε να φαίνεται ότι "
                         "το πρόβλημα είναι του GDSC και όχι δικό μας")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return

    p_pairs = os.path.join(a.data, "pairs.parquet")
    p_dup = os.path.join(a.data, "dup_pairs.csv")
    if not os.path.exists(p_pairs):
        raise FileNotFoundError(f"δεν βρέθηκε {p_pairs}")
    pairs = pd.read_parquet(p_pairs)

    for c in ("censored", "max_conc"):
        if c not in pairs.columns:
            raise KeyError(
                f"το pairs.parquet δεν έχει στήλη '{c}' — ξανατρέξε το "
                f"build_dataset.py με την έκδοση της 22/12")

    report: Dict[str, object] = {"n_pairs": int(len(pairs)),
                                 "min_cells_per_drug": int(a.min_cells)}

    # ── 0. censoring στα ακατέργαστα αρχεία ──────────────────────────
    if a.raw_cache:
        raw = raw_censoring(a.raw_cache)
        if raw:
            report["raw_censoring"] = raw
            log("=" * 70)
            log("0. CENSORING ΣΤΑ ΑΚΑΤΕΡΓΑΣΤΑ ΑΡΧΕΙΑ ΤΟΥ SANGER")
            log("   (πριν από κάθε δική μας επεξεργασία)")
            log("=" * 70)
            log(f"  {'':8} {'γραμμές':>10} {'φάρμακα':>8} {'censored':>9} "
                f"{'εντός εύρους':>13} {'var όλα':>9} {'var unc.':>9}")
            for tag, r in raw.items():
                log(f"  {tag:8} {r['n_rows']:>10,} {r['n_drugs']:>8} "
                    f"{r['frac_censored_above_max']:>9.1%} "
                    f"{r['frac_in_range']:>13.1%} "
                    f"{r['var_all']:>9.3f} {r['var_uncensored']:>9.3f}")
            log("")

    # ── 1. δομή του censoring ─────────────────────────────────────────
    cs = censoring_structure(pairs)
    per_drug = cs.pop("_per_drug")
    report["censoring_structure"] = cs

    log("=" * 70)
    log("1. ΠΟΥ ΚΑΘΕΤΑΙ ΤΟ CENSORING")
    log("=" * 70)
    log(f"  συνολικά {cs['frac_censored_overall']:.1%} των "
        f"{len(pairs):,} ζευγών, σε {cs['n_drugs']} φάρμακα")
    log(f"  φάρμακα 100% censored: {cs['drugs_fully_censored']} "
        f"({cs['pairs_in_fully_censored_drugs']:,} ζεύγη)"
        + (f" | μέση sd μέσα τους "
           f"{cs['mean_sd_in_fully_censored_drugs']:.3f} "
           f"<- ΟΛΗ προεκβολή, καμία μετρημένη κατάταξη"
           if cs["drugs_fully_censored"] else ""))
    log(f"\n  {'censoring φαρμάκου':>20} {'φάρμακα':>8} {'ζεύγη':>10} "
        f"{'sd όλα':>9} {'sd uncens':>10}")
    for r in cs["by_bucket"]:
        log(f"  {r['bucket']:>20} {r['n_drugs']:>8} {r['n_pairs']:>10,} "
            f"{r['mean_sd_all']:>9.3f} {r['mean_sd_uncensored']:>10.3f}")

    # ── 2. αξιοπιστία ανά στρώμα censoring ────────────────────────────
    if os.path.exists(p_dup):
        dup = pd.read_csv(p_dup)
        final = set(zip(pairs["drug_name"], pairs["cosmic_id"].astype(np.int64)))
        keep = np.fromiter(
            ((d, int(c)) in final
             for d, c in zip(dup["drug_name"], dup["cosmic_id"])),
            dtype=bool, count=len(dup))
        dup = dup[keep].reset_index(drop=True)
        dup = attach_censoring(dup, pairs)

        log("\n" + "=" * 70)
        log("2. ΑΞΙΟΠΙΣΤΙΑ ΑΝΑ ΣΤΡΩΜΑ — censored έναντι uncensored")
        log("=" * 70)
        strata = {"και οι δύο uncensored": dup[dup.n_cens == 0],
                  "μία censored":          dup[dup.n_cens == 1],
                  "και οι δύο censored":   dup[dup.n_cens == 2]}
        rel_by: Dict[str, Dict[str, float]] = {}
        log(f"  {'στρώμα':>24} {'ζεύγη':>8} {'r':>7} {'σ':>7} "
            f"{'οροφή PCC':>10} {'μετατόπιση':>11}")
        for name, sub in strata.items():
            if len(sub) < MIN_PAIRS:
                log(f"  {name:>24} {len(sub):>8}   (λίγα για εκτίμηση)")
                continue
            rs = replicate_stats(sub["ln_ic50_rep1"].to_numpy(),
                                 sub["ln_ic50_rep2"].to_numpy())
            rel_by[name] = rs
            log(f"  {name:>24} {rs['n_pairs']:>8,} "
                f"{rs['replicate_pearson']:>7.3f} "
                f"{rs['sigma_per_measurement']:>7.3f} "
                f"{rs['pcc_ceiling']:>10.3f} "
                f"{rs['mean_signed_diff']:>+11.3f}")
        report["reliability_by_censoring"] = rel_by
        report["reliability_overall"] = replicate_stats(
            dup["ln_ic50_rep1"].to_numpy(), dup["ln_ic50_rep2"].to_numpy())

        # ── 3. οροφή του within-drug PCC ─────────────────────────────
        w = within_drug_reliability(dup, min_cells=a.min_cells)
        w_tab = w.pop("_per_drug", None)
        report["within_drug_reliability"] = w
        log("\n" + "=" * 70)
        log("3. ΟΡΟΦΗ ΤΟΥ pcc_within_drug — η μετρική των cell-side ablations")
        log("=" * 70)
        if w["n_drugs"]:
            log(f"  {w['n_drugs']} φάρμακα με >= {a.min_cells} ζεύγη "
                f"επαναλήψεων")
            log(f"  αξιοπιστία εντός φαρμάκου r: μέση {w['r_within_mean']:.3f} "
                f"| διάμεση {w['r_within_median']:.3f} "
                f"| sd {w['r_within_sd']:.3f} | αρνητικά {w['n_negative']}")
            log(f"  -> ΟΡΟΦΗ pcc_within_drug ≈ "
                f"{w['pcc_within_ceiling_mean']:.3f} "
                f"(διάμεσο {w['pcc_within_ceiling_median']:.3f})")
            log(f"  φάρμακα όπου ο θόρυβος ξεπερνά το σήμα "
                f"(var_signal <= 0): {w['n_noise_exceeds_signal']}")
            log(f"\n  Σημεία αναφοράς ΠΡΟ του rebuild (DRP_status §5γ, §7): "
                f"μοντέλο 0,574 · δάπεδο κύτταρο×dataset 0,587.")
            log(f"  Οροφή τώρα: {w['pcc_within_ceiling_mean']:.3f} "
                f"(SE {w['r_within_se']:.3f} στο r). ΠΡΟΣΟΧΗ: μετριέται σε "
                f"άλλο σύνολο φαρμάκων — δες §5.")
        else:
            log(f"  κανένα φάρμακο με >= {a.min_cells} ζεύγη — "
                f"η οροφή δεν εκτιμάται")

        # ── 4. οροφή του across-drug PCC ─────────────────────────────
        ac = across_drug_reliability(dup, min_cells=a.min_cells)
        report["across_drug_reliability"] = ac
        log("\n" + "=" * 70)
        log("4. ΟΡΟΦΗ ΤΟΥ pcc_across_drugs — η μετρική των drug-side ablations")
        log("=" * 70)
        if ac.get("n_pairs"):
            log(f"  στους μέσους ανά φάρμακο, {ac['n_drugs']} φάρμακα: "
                f"r = {ac['replicate_pearson']:.3f}")
            log(f"  -> ΟΡΟΦΗ pcc_across_drugs ≈ {ac['pcc_ceiling']:.3f}")
            log(f"\n  Η ΣΥΝΟΛΙΚΗ αξιοπιστία δεν είναι η οροφή καμίας μετρικής: "
                f"κυριαρχείται")
            log(f"  από τη διακύμανση ΜΕΤΑΞΥ φαρμάκων. Όπως το §5γ έσπασε το "
                f"PCC, έτσι")
            log(f"  σπάει και η αξιοπιστία — within και across χωριστά.")
        else:
            log(f"  πολύ λίγα φάρμακα ({ac.get('n_drugs', 0)}) για εκτίμηση")

        # ── 5. αξιοπιστία έναντι censoring, ΑΝΑ ΦΑΡΜΑΚΟ ──────────────
        # Το κρίσιμο ερώτημα: ισχύει η οροφή 0,75 για ΟΛΑ τα φάρμακα, ή
        # μόνο για τα λίγο censored; Αν η αξιοπιστία καταρρέει με το
        # censoring, τότε το pcc_within_drug μετράει, για ένα μεγάλο μέρος
        # των φαρμάκων, κατάταξη θορύβου.
        if w_tab is not None and len(w_tab):
            w_tab = w_tab.merge(
                per_drug[["frac_cens", "n_cells"]].rename(
                    columns={"n_cells": "n_cells_dataset"}),
                left_on="drug_name", right_index=True, how="left")
            report["within_vs_censoring"] = {
                "drug_names": list(w_tab["drug_name"]),
                "r_within": [float(x) for x in w_tab["r_within"]],
                "frac_censored": [float(x) for x in w_tab["frac_cens"]],
            }
            log("\n" + "=" * 70)
            log("5. ΙΣΧΥΕΙ Η ΟΡΟΦΗ ΠΑΝΤΟΥ; — αξιοπιστία έναντι censoring")
            log("=" * 70)
            ok = w_tab["frac_cens"].notna()
            if ok.sum() >= 5:
                rho = float(w_tab.loc[ok, "r_within"].corr(
                    w_tab.loc[ok, "frac_cens"], method="spearman"))
                report["within_vs_censoring"]["spearman"] = rho
                log(f"  Spearman(r_within, frac_censored) = {rho:+.3f} "
                    f"σε {int(ok.sum())} φάρμακα")
            log(f"\n  {'censoring φαρμάκου':>20} {'φάρμακα':>8} "
                f"{'r_within':>9} {'οροφή PCC':>10}")
            for lo, hi in [(0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.001)]:
                m = ok & (w_tab["frac_cens"] >= lo) & (w_tab["frac_cens"] < hi)
                if not m.any():
                    continue
                rr = w_tab.loc[m, "r_within"].to_numpy()
                log(f"  {f'[{lo:.0%}, {hi:.0%})':>20} {int(m.sum()):>8} "
                    f"{rr.mean():>9.3f} "
                    f"{np.sqrt(np.clip(rr, 0, None)).mean():>10.3f}")
            cov = w_tab.loc[ok, "frac_cens"]
            log(f"\n  censoring ΤΩΝ ΦΑΡΜΑΚΩΝ ΤΗΣ ΜΕΤΡΗΣΗΣ: διάμεσο "
                f"{cov.median():.1%} | του dataset: "
                f"{cs['frac_censored_overall']:.1%}")
            log(f"  Αν το πρώτο είναι σαφώς χαμηλότερο, η οροφή "
                f"{w.get('pcc_within_ceiling_mean', float('nan')):.3f} ισχύει "
                f"για το ΚΑΛΟ κομμάτι")
            log(f"  των δεδομένων και υπερεκτιμά τον μέσο όρο όλων των "
                f"φαρμάκων.")
            w_tab.to_csv(os.path.join(a.data, "within_drug_reliability.csv"),
                         index=False)
    else:
        log(f"\nΔΕΝ βρέθηκε {p_dup} — τα στρώματα 2 και 3 παραλείπονται.")

    out_p = a.out or os.path.join(a.data, "target_quality.json")
    json.dump(report, open(out_p, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False, default=float)
    log(f"\nΓράφτηκε: {os.path.abspath(out_p)}")


if __name__ == "__main__":
    main()
