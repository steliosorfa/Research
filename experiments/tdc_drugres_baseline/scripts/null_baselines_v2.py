#!/usr/bin/env python3
"""
null_baselines_v2.py — Null baselines για το ΝΕΟ dataset (GDSC1 ∪ GDSC2 + CCLE),
στα ΙΔΙΑ grouped k-folds με το 3d_kfold_v2.py, με τη διάσπαση εντός/μεταξύ
φαρμάκων του analyse_folds.py.

Απαντά: πόσο από την απόδοση του 3D GeoGNN οφείλεται στη γεωμετρία/δομή του
φαρμάκου και πόσο σε μέσους όρους ανά κυτταρική σειρά; Σε blind_drug τα φάρμακα
του test είναι άγνωστα, άρα ένα μοντέλο χωρίς καμία πληροφορία φαρμάκου είναι το
σωστό κάτω όριο για το PCC ΕΝΤΟΣ φαρμάκου.

Δάπεδα (όλα υπολογίζονται ΜΟΝΟ από το train· το val χρησιμοποιείται μόνο για
την επιλογή του alpha των ridge):

  χωρίς πληροφορία φαρμάκου
    global       — ο μέσος του train
    cell         — μέσος ανά κυτταρική σειρά (fallback: global)
    celldset     — μέσος ανά (κυτταρική σειρά, GDSC1/GDSC2)· ο δίκαιος null,
                   γιατί και το μοντέλο παίρνει τον δείκτη dataset
    ridge_genes  — ridge στα top-k γονίδια (ίδια επιλογή/z-scoring με το
                   standardise_cells του 3d_kfold_v2.py) + δείκτης dataset
  με φθηνή πληροφορία φαρμάκου
    celldset_ecfp— celldset + ridge σε ECFP4 (2048 bit) για τη μετατόπιση ανά
                   φάρμακο: προσθετικό μοντέλο κύτταρο + φάρμακο, χωρίς
                   αλληλεπίδραση. Δάπεδο drug-side για το pcc_across_drugs.

Σημείωση: ο μέσος ανά ΦΑΡΜΑΚΟ δεν υπολογίζεται σε blind_drug — αυτή ακριβώς η
αδυναμία είναι το όριο του προβλήματος.

Τα folds ΔΕΝ ξαναϋπολογίζονται αν υπάρχουν τα test_idx.npy του run: διαβάζονται
αυτούσια. Αλλιώς ανακτώνται από τα test_true.npy, ή αναπαράγεται το make_folds,
και σε κάθε περίπτωση επαληθεύεται το n_test έναντι του per_run.csv.

Έξοδος στο <run>/null_v2/:
  null_per_run.csv   — μία γραμμή ανά (seed, fold, baseline)· στήλες test_* ίδιες
                       με το per_run.csv και στήλες διάσπασης ίδιες με το
                       fold_analysis.csv. Περιέχει και το μοντέλο (baseline=model)
                       για paired σύγκριση.
  null_summary.json  — μέσοι όροι και paired Wilcoxon μοντέλο − δάπεδο
  preds/sS_fII.npz   — test_idx και προβλέψεις κάθε δαπέδου

    cd scripts
    python null_baselines_v2.py --data ../dataset \\
        --run ../results/kfold_v2/geognn_v2_blind_drug_g1000_k10_nostop_20261213_134659
    python null_baselines_v2.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_folds import (_pcc, correlation_split, decompose_mse,  # noqa: E402
                           spread_stats)

NULLS_NO_DRUG = ("global", "cell", "celldset", "ridge_genes")
LAMBDAS = np.logspace(-5, 2, 15)   # alpha = λ · mean(s²) — κλίμακα-ανεξάρτητο


# ── μετρικές ───────────────────────────────────────────────────────────────
def all_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """Ίδιες ακριβώς με το all_metrics του 3d_kfold_v2.py."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(true, dtype=np.float64).ravel()
    out = {"rmse": float(np.sqrt(np.mean((p - t) ** 2))),
           "mae": float(np.mean(np.abs(p - t)))}
    ok = p.std() > 1e-12 and t.std() > 1e-12
    out["pcc"] = float(np.corrcoef(p, t)[0, 1]) if ok else float("nan")
    out["spm"] = float(spearmanr(p, t).statistic) if ok else float("nan")
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    out["r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return out


def full_metrics(pred: np.ndarray, true: np.ndarray, drug: np.ndarray,
                 cell: np.ndarray) -> Dict[str, float]:
    """test_* (όπως per_run.csv) + διάσπαση (όπως fold_analysis.csv)."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    r: Dict[str, float] = {f"test_{k}": v for k, v in all_metrics(pred, true).items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r.update(correlation_split(pred, true, drug))
        r.update(decompose_mse(pred, true, drug))
        r.update(spread_stats(pred, true))
        df = pd.DataFrame({"p": pred, "t": true, "c": cell})
        wc = [_pcc(s["p"].to_numpy(), s["t"].to_numpy())
              for _, s in df.groupby("c", sort=False) if len(s) >= 20]
        r["pcc_within_cell_mean"] = float(np.nanmean(wc)) if wc else float("nan")
    return r


# ── weighted ridge με κοινό SVD για όλα τα alpha ────────────────────────────
class WRidge:
    """min Σ w_i (t_i − b − f_i·β)² + α‖β‖², με αφαίρεση σταθμισμένων μέσων
    (το intercept δεν τιμωρείται). Ένα SVD, όλα τα α φθηνά."""

    def __init__(self, F: np.ndarray, t: np.ndarray, w: np.ndarray):
        w = np.asarray(w, dtype=np.float64)
        self.fm = (w[:, None] * F).sum(0) / w.sum()
        self.tm = float((w * t).sum() / w.sum())
        sw = np.sqrt(w)
        A = sw[:, None] * (F - self.fm)
        self.U, self.S, self.Vt = np.linalg.svd(A, full_matrices=False)
        self.Uty = self.U.T @ (sw * (t - self.tm))
        self.scale = float(np.mean(self.S ** 2)) if len(self.S) else 1.0

    def beta(self, alpha: float) -> np.ndarray:
        return self.Vt.T @ (self.S / (self.S ** 2 + alpha) * self.Uty)

    def predict(self, F: np.ndarray, alpha: float) -> np.ndarray:
        return self.tm + (F - self.fm) @ self.beta(alpha)


def select_alpha(model: WRidge, F_val: np.ndarray, y_val: np.ndarray,
                 base_val: np.ndarray) -> Tuple[float, float]:
    """α με το μικρότερο RMSE στο val (base_val: ό,τι προστίθεται στην πρόβλεψη)."""
    best = (np.inf, np.nan)
    for lam in LAMBDAS:
        a = lam * model.scale
        rmse = float(np.sqrt(np.mean((base_val + model.predict(F_val, a) - y_val) ** 2)))
        if rmse < best[0]:
            best = (rmse, a)
    return best[1], best[0]


# ── τα δάπεδα: καθαρές συναρτήσεις, ελέγξιμες στο selftest ──────────────────
def standardise_cells(X: np.ndarray, cell: np.ndarray, tr: np.ndarray,
                      top_k: int) -> np.ndarray:
    """Αντίγραφο του standardise_cells του 3d_kfold_v2.py: top-k γονίδια κατά
    διακύμανση και z-scoring με στατιστικά ανά ΓΡΑΜΜΗ του train."""
    w = np.bincount(cell[tr], minlength=X.shape[0]).astype(np.float64)
    tot = w.sum()
    mean = (w[:, None] * X).sum(0) / tot
    var = (w[:, None] * (X - mean) ** 2).sum(0) / tot
    top = np.sort(np.argsort(var)[-top_k:])
    s = np.sqrt(np.maximum(var[top], 1e-12))
    s[s < 1e-8] = 1.0
    return ((X[:, top] - mean[top]) / s).astype(np.float64)


def predict_nulls(y: np.ndarray, cell: np.ndarray, dset: np.ndarray,
                  tr: np.ndarray, va: np.ndarray, te: np.ndarray,
                  Xc: Optional[np.ndarray] = None,
                  drug_key: Optional[np.ndarray] = None,
                  fp: Optional[np.ndarray] = None,
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    y, cell (int, γραμμή του Xc), dset (0/1 = GDSC2), drug_key (int, γραμμή του
    fp) ανά ζεύγος· tr/va/te boolean μάσκες. Xc: (n_cells, k) ήδη
    τυποποιημένο. Επιστρέφει προβλέψεις στο te και τα επιλεγμένα alpha.
    """
    n_cell = int(cell.max()) + 1
    cd = cell * 2 + dset
    gm = float(y[tr].mean())

    def means(key: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        s = np.bincount(key[tr], weights=y[tr], minlength=n)
        c = np.bincount(key[tr], minlength=n).astype(np.float64)
        return np.divide(s, c, out=np.full(n, np.nan), where=c > 0), c

    m_cell, _ = means(cell, n_cell)
    m_cell = np.where(np.isnan(m_cell), gm, m_cell)
    m_cd, c_cd = means(cd, 2 * n_cell)
    fallback = np.repeat(m_cell, 2)
    m_cd = np.where(np.isnan(m_cd), fallback, m_cd)

    preds = {"global": np.full(int(te.sum()), gm),
             "cell": m_cell[cell[te]],
             "celldset": m_cd[cd[te]]}
    info: Dict[str, float] = {}

    # ridge στα γονίδια: τα features είναι σταθερά ανά (κύτταρο, dataset), άρα
    # το ridge ανά γραμμή ισοδυναμεί ακριβώς με σταθμισμένο ridge στους μέσους
    # ανά ομάδα με βάρος το πλήθος γραμμών.
    if Xc is not None:
        g = np.flatnonzero(c_cd > 0)
        F_g = np.hstack([Xc[g // 2], (g % 2)[:, None].astype(np.float64)])
        model = WRidge(F_g, m_cd[g], c_cd[g])

        def feats(mask: np.ndarray) -> np.ndarray:
            return np.hstack([Xc[cell[mask]], dset[mask][:, None].astype(np.float64)])

        a, _ = select_alpha(model, feats(va), y[va], np.zeros(int(va.sum())))
        preds["ridge_genes"] = model.predict(feats(te), a)
        info["alpha_ridge_genes"] = a

    # celldset + ridge(ECFP) για τη μετατόπιση ανά φάρμακο
    if fp is not None and drug_key is not None:
        resid = y[tr] - m_cd[cd[tr]]
        n_d = fp.shape[0]
        s = np.bincount(drug_key[tr], weights=resid, minlength=n_d)
        c = np.bincount(drug_key[tr], minlength=n_d).astype(np.float64)
        d = np.flatnonzero(c > 0)
        model = WRidge(fp[d], s[d] / c[d], c[d])
        a, _ = select_alpha(model, fp[drug_key[va]], y[va], m_cd[cd[va]])
        preds["celldset_ecfp"] = m_cd[cd[te]] + model.predict(fp[drug_key[te]], a)
        info["alpha_celldset_ecfp"] = a

    return preds, info


# ── δεδομένα ───────────────────────────────────────────────────────────────
def load_pairs(data_dir: str) -> pd.DataFrame:
    """Ίδιο φιλτράρισμα με το load_dataset του 3d_kfold_v2.py."""
    pairs = pd.read_parquet(os.path.join(data_dir, "pairs.parquet"))
    cells = pd.read_csv(os.path.join(data_dir, "cells.csv"))
    pos = {c: i for i, c in enumerate(cells["cosmic_id"].astype(np.int64))}
    pairs = pairs[pairs["cosmic_id"].astype(np.int64).isin(pos)].copy()
    pairs["cell_row"] = pairs["cosmic_id"].astype(np.int64).map(pos).astype(np.int64)
    return pairs.reset_index(drop=True)


def add_canon(pairs: pd.DataFrame) -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def canonical(smi: str) -> str:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else smi

    uniq = {s: canonical(s) for s in pairs["smiles"].unique()}
    pairs["canon"] = pairs["smiles"].map(uniq)
    return pairs


def ecfp_matrix(canons: List[str], n_bits: int = 2048) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(canons), n_bits), dtype=np.float64)
    for i, s in enumerate(canons):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = gen.GetFingerprintAsNumPy(m)
    return out


# ── folds ──────────────────────────────────────────────────────────────────
def folds_from_run(run_dir: str, seed: int, k: int, n_rows: int) -> Optional[np.ndarray]:
    """fold_of_row από τα αποθηκευμένα test_idx.npy. None αν λείπει έστω ένα."""
    fold_of_row = np.full(n_rows, -1, dtype=np.int64)
    for i in range(k):
        p = os.path.join(run_dir, f"s{seed}_f{i:02d}", "test_idx.npy")
        if not os.path.exists(p):
            return None
        te = np.load(p)
        if (fold_of_row[te] != -1).any():
            raise ValueError(f"s{seed}_f{i:02d}: δείκτες test σε δύο folds")
        fold_of_row[te] = i
    if (fold_of_row < 0).any():
        raise ValueError(f"seed {seed}: {(fold_of_row < 0).sum()} γραμμές σε κανένα fold")
    return fold_of_row


def folds_from_test_true(run_dir: str, seed: int, k: int,
                         pairs: pd.DataFrame) -> Optional[np.ndarray]:
    """fold_of_row από τα test_true.npy, για runs πριν σωθούν τα test_idx.

    Κάθε fold είναι ένωση ΟΛΟΚΛΗΡΩΝ ομάδων φαρμάκου, και το drug_name είναι
    εκλέπτυνση του canon. Ψηφίζουν οι τιμές ln_ic50 κάθε drug_name (float32,
    όπως σώθηκαν) έναντι των συνόλων τιμών κάθε fold. Επαληθεύεται μετά με το
    n_test του per_run.csv.
    """
    sets = []
    for i in range(k):
        p = os.path.join(run_dir, f"s{seed}_f{i:02d}", "test_true.npy")
        if not os.path.exists(p):
            return None
        sets.append(set(np.load(p).astype(np.float32).tolist()))

    y32 = pairs["ln_ic50"].to_numpy(dtype=np.float32)
    fold_of_row = np.full(len(pairs), -1, dtype=np.int64)
    for name, rows in pairs.groupby("drug_name").indices.items():
        vals = y32[rows]
        votes = [sum(float(v) in s for v in vals) for s in sets]
        best = int(np.argmax(votes))
        second = sorted(votes)[-2]
        if votes[best] < 0.95 * len(vals) or votes[best] < 2 * second:
            raise ValueError(f"seed {seed}: ασαφής ανάθεση για «{name}» "
                             f"(ψήφοι {votes} από {len(vals)} τιμές)")
        fold_of_row[rows] = best
    if (fold_of_row < 0).any():
        raise ValueError(f"seed {seed}: έμειναν γραμμές χωρίς fold")
    return fold_of_row


def folds_from_file(path: str, groups: np.ndarray, seed: int,
                    k: int) -> np.ndarray:
    """
    fold_of_row από το παγωμένο `dataset/folds_<split>_s<seed>_k<k>.json`.

    Προτιμάται έναντι κάθε άλλης πηγής, και επιτρέπει να μετρηθούν τα δάπεδα
    **χωρίς να έχει τρέξει κανένα μοντέλο** — που είναι και η σωστή σειρά:
    τα δάπεδα λένε αν αξίζει καν να τρέξει το μοντέλο.

    Σκάει αν λείπει group, όπως και το make_folds: αλλιώς η σύγκριση με το
    μοντέλο δεν θα ήταν paired.
    """
    saved = json.load(open(path, encoding="utf-8"))
    if int(saved.get("n_folds", -1)) != k:
        raise SystemExit(f"{path}: n_folds={saved.get('n_folds')} αλλά "
                         f"ζητήθηκαν {k}")
    if int(saved.get("seed", -1)) != int(seed):
        raise SystemExit(f"{path}: seed={saved.get('seed')} αλλά ζητήθηκε "
                         f"{seed}")
    assign = saved["assign"]
    missing = sorted({str(g) for g in np.unique(groups)} - set(assign))
    if missing:
        raise SystemExit(
            f"{len(missing)} groups λείπουν από το {os.path.basename(path)} "
            f"(π.χ. {missing[:3]}) — τα δάπεδα δεν θα ήταν paired με το "
            f"μοντέλο. Αν το dataset άλλαξε, ξαναγράψε τα folds με "
            f"`3d_kfold_v2.py --write-folds-only` και ξανάτρεξε ΟΛΑ τα μοντέλα.")
    return np.array([int(assign[str(g)]) for g in groups], dtype=np.int64)


def folds_recomputed(groups: np.ndarray, seed: int, k: int) -> np.ndarray:
    """Αναπαραγωγή του make_folds (3d_kfold_v2.py): permutation με τον seed,
    μετά greedy ανάθεση κάθε group στο fold με το μικρότερο φορτίο."""
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    uniq, counts = uniq[order], counts[order]
    load = np.zeros(k, dtype=np.int64)
    assign: Dict[Any, int] = {}
    for g, c in zip(uniq, counts):
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += c
    return np.array([assign[g] for g in groups], dtype=np.int64)


def split_masks(fold_of_row: np.ndarray, i: int, k: int, v: int):
    is_test = fold_of_row == i
    is_val = np.isin(fold_of_row, [(i + j) % k for j in range(1, v + 1)])
    return ~is_test & ~is_val, is_val, is_test


# ── μοντέλο: από per_run.csv + fold_analysis.csv ───────────────────────────
def model_rows(run_dir: str) -> pd.DataFrame:
    pr = pd.read_csv(os.path.join(run_dir, "per_run.csv"))
    keep = [c for c in ("seed", "fold", "n_test", "test_rmse", "test_pcc",
                        "test_spm", "test_r2", "test_mae") if c in pr]
    m = pr[keep].copy()
    fa_path = os.path.join(run_dir, "fold_analysis.csv")
    if os.path.exists(fa_path):
        fa = pd.read_csv(fa_path)
        sf = fa["fold_dir"].str.extract(r"s(\d+)_f(\d+)").astype(int)
        fa["seed"], fa["fold"] = sf[0], sf[1]
        fa = fa.drop(columns=["fold_dir"])
        m = m.merge(fa, on=["seed", "fold"], how="left")
    m["baseline"] = "model"
    return m


# ── σύνοψη ─────────────────────────────────────────────────────────────────
KEY_METRICS = ("test_rmse", "test_r2", "test_pcc", "pcc_within_drug_mean",
               "pcc_across_drugs", "pcc_within_cell_mean",
               "frac_from_drug_offset", "sd_ratio")


def paired(df: pd.DataFrame, a: str, b: str, metric: str,
           higher_better: bool = True) -> Optional[Dict[str, float]]:
    """a − b ανά (seed, fold), θετικό = καλύτερο το a."""
    A = df[df.baseline == a].set_index(["seed", "fold"])[metric]
    B = df[df.baseline == b].set_index(["seed", "fold"])[metric]
    d = (A - B).dropna()
    if not higher_better:
        d = -d
    if len(d) < 2:
        return None
    try:
        p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except ValueError:
        p = float("nan")
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "wins": int((d > 0).sum()), "n": int(len(d)), "p": p}


def summarise(df: pd.DataFrame, meta: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = dict(meta)
    order = [b for b in (*NULLS_NO_DRUG, "celldset_ecfp", "model")
             if b in set(df.baseline)]
    summary["baselines"] = {}
    for b in order:
        sub = df[df.baseline == b]
        summary["baselines"][b] = {
            m: {"mean": float(sub[m].mean()), "sd": float(sub[m].std(ddof=1))}
            for m in KEY_METRICS if m in sub and sub[m].notna().any()}

    labels = {"global": "μέσος train", "cell": "μέσος ανά κύτταρο",
              "celldset": "μέσος ανά κύτταρο×dataset",
              "ridge_genes": "ridge γονιδίων", "celldset_ecfp": "κύτταρο×dset + ECFP",
              "model": "3D GeoGNN"}
    print("\n" + "=" * 100)
    print(f"NULL BASELINES — {meta['run']}  ({meta['n_folds']} folds × "
          f"{len(meta['seeds'])} seeds, blind_drug)")
    print("=" * 100)
    hdr = ["RMSE", "R²", "PCC ολ.", "εντός φ.", "μεταξύ φ.", "εντός κυτ.",
           "% offset", "sd λόγος"]
    print(f"{'':<27}" + "".join(f"{h:>9}" for h in hdr))
    for b in order:
        sub = df[df.baseline == b]
        vals = []
        for m in KEY_METRICS:
            if m in sub and sub[m].notna().any():
                x = sub[m].mean()
                vals.append(f"{100 * x:>8.1f}%" if m == "frac_from_drug_offset"
                            else f"{x:>9.3f}")
            else:
                vals.append(f"{'—':>9}")
        print(f"{labels.get(b, b):<27}" + "".join(vals))
    print("=" * 100)

    if "model" in set(df.baseline):
        summary["model_vs"] = {}
        tests = (("test_rmse", False, "RMSE"), ("test_pcc", True, "PCC ολ."),
                 ("pcc_within_drug_mean", True, "PCC εντός"),
                 ("pcc_across_drugs", True, "PCC μεταξύ"))
        for b in order:
            if b == "model":
                continue
            res = {}
            for m, hb, lab in tests:
                r = paired(df, "model", b, m, hb)
                if r is not None:
                    res[m] = r
            if not res:
                continue
            summary["model_vs"][b] = res
            print(f"\nΜοντέλο − {labels.get(b, b)} (paired ανά fold, >0 υπέρ μοντέλου):")
            for m, hb, lab in tests:
                if m in res:
                    r = res[m]
                    print(f"  {lab:<11} {r['mean']:+.4f} ± {r['sd']:.4f} | "
                          f"νίκες {r['wins']}/{r['n']} | Wilcoxon p = {r['p']:.4f}")

    # το ζητούμενο νούμερο του DRP_status §7
    if {"cell", "celldset"} <= set(df.baseline):
        print("\n  ΖΗΤΟΥΜΕΝΟ — PCC ΕΝΤΟΣ φαρμάκου των δαπέδων χωρίς πληροφορία φαρμάκου:")
        for b in ("cell", "celldset", "ridge_genes"):
            if b in set(df.baseline):
                s = df[df.baseline == b]["pcc_within_drug_mean"]
                print(f"    {labels[b]:<27} {s.mean():.3f} ± {s.std(ddof=1):.3f}")
        if "model" in set(df.baseline) and df[df.baseline == "model"][
                "pcc_within_drug_mean"].notna().any():
            s = df[df.baseline == "model"]["pcc_within_drug_mean"]
            print(f"    {'3D GeoGNN':<27} {s.mean():.3f} ± {s.std(ddof=1):.3f}")
    return summary


# ── selftest ───────────────────────────────────────────────────────────────
def _synthetic(rng, n_d=60, n_c=120, g=200, shift=0.9, sd_drug=2.5,
               sd_cell=1.0, sd_noise=1.0, linear_cells=True):
    """y = φάρμακο + κύτταρο + μετατόπιση GDSC2 + θόρυβος· το φάρμακο είναι
    γραμμικό σε ψηφία fp, το κύτταρο γραμμικό σε γονίδια."""
    # λιγότερα bit από φάρμακα train, ώστε το ridge να μπορεί να το μάθει
    fp = (rng.random((n_d, 24)) < 0.3).astype(np.float64)
    drug_eff = fp @ rng.normal(0, 1, 24)
    drug_eff = sd_drug * (drug_eff - drug_eff.mean()) / drug_eff.std()
    X = rng.normal(0, 1, (n_c, g))
    cell_eff = X[:, :10] @ rng.normal(0, 1, 10) if linear_cells else rng.normal(0, 1, n_c)
    cell_eff = sd_cell * (cell_eff - cell_eff.mean()) / cell_eff.std()
    drug = np.repeat(np.arange(n_d), n_c)
    cell = np.tile(np.arange(n_c), n_d)
    dset = (rng.random(n_d * n_c) < 0.5).astype(np.int64)
    y = (drug_eff[drug] + cell_eff[cell] + shift * dset
         + rng.normal(0, sd_noise, n_d * n_c))
    return dict(y=y, drug=drug, cell=cell, dset=dset, X=X, fp=fp,
                cell_eff=cell_eff, sd_cell=sd_cell, sd_noise=sd_noise)


def _selftest() -> None:
    rng = np.random.default_rng(0)
    k, v = 10, 1

    # ── 1. folds: ξένα groups, ισορροπία, ντετερμινισμός
    s = _synthetic(rng)
    f1 = folds_recomputed(s["drug"], 44, k)
    f2 = folds_recomputed(s["drug"], 44, k)
    assert (f1 == f2).all()
    for d in np.unique(s["drug"]):
        assert len(np.unique(f1[s["drug"] == d])) == 1
    sizes = np.bincount(f1, minlength=k)
    assert sizes.min() > 0 and sizes.max() / sizes.min() < 1.5, sizes
    print(f"   folds: ντετερμινιστικά, ένα fold ανά φάρμακο, μεγέθη {sizes.min()}–{sizes.max()}  OK")

    # ── 2. WRidge: σταθμισμένο ridge ≡ ridge ανά γραμμή (ομάδες με ίδια features)
    F = rng.normal(0, 1, (30, 5))
    reps = rng.integers(1, 8, 30)
    t_rows = np.repeat(F @ rng.normal(0, 1, 5), reps) + rng.normal(0, 1, reps.sum())
    F_rows = np.repeat(F, reps, axis=0)
    grp = np.repeat(np.arange(30), reps)
    t_mean = np.bincount(grp, weights=t_rows) / reps
    a = 3.0
    b_rows = WRidge(F_rows, t_rows, np.ones(len(t_rows))).beta(a)
    b_grp = WRidge(F, t_mean, reps.astype(float)).beta(a)
    assert np.allclose(b_rows, b_grp, atol=1e-10), (b_rows, b_grp)
    print("   ridge: ομάδες με βάρη ≡ ridge ανά γραμμή (σφάλμα < 1e-10)  OK")

    # ── 3. per-cell null: PCC εντός φαρμάκου = θεωρητική τιμή
    #       corr(κύτταρο, κύτταρο+θόρυβος) = sd_c / sqrt(sd_c² + sd_n²)
    theory = s["sd_cell"] / np.hypot(s["sd_cell"], s["sd_noise"])
    within = {b: [] for b in ("global", "cell", "celldset", "ridge_genes", "celldset_ecfp")}
    across, rmse = {b: [] for b in within}, {b: [] for b in within}
    # όλα τα γονίδια: στα συνθετικά η διακύμανση δεν ξεχωρίζει τα ενεργά
    Xc = standardise_cells(s["X"], s["cell"], np.ones(len(s["y"]), bool), s["X"].shape[1])
    for i in range(k):
        tr, va, te = split_masks(f1, i, k, v)
        p, info = predict_nulls(s["y"], s["cell"], s["dset"], tr, va, te,
                                Xc=Xc, drug_key=s["drug"], fp=s["fp"])
        for b, pr in p.items():
            m = full_metrics(pr, s["y"][te], s["drug"][te], s["cell"][te])
            within[b].append(m["pcc_within_drug_mean"])
            across[b].append(m["pcc_across_drugs"])
            rmse[b].append(m["test_rmse"])
            assert m["identity_error"] < 1e-8
    w_cell = np.mean(within["cell"])
    # θεωρητική τιμή όταν ο μέσος ανά κύτταρο είναι ακριβής· ο μέσος από ~54
    # φάρμακα train (και η ανάμειξη GDSC1/GDSC2) τον κάνει λίγο θορυβώδη, άρα
    # η εμπειρική τιμή είναι λίγο ΚΑΤΩ από τη θεωρία, ποτέ πάνω
    assert theory - 0.07 < w_cell < theory + 0.01, (w_cell, theory)
    print(f"   per-cell null: εντός {w_cell:.3f} vs θεωρία ≈ {theory:.3f}  OK")

    # ── 4. global null: σταθερή πρόβλεψη, άρα PCC εντός φαρμάκου ακαθόριστο
    assert all(np.isnan(within["global"]))
    print("   global null: PCC εντός = NaN (σταθερή πρόβλεψη)  OK")

    # ── 5. ο δείκτης dataset βοηθά όταν υπάρχει μετατόπιση assay
    assert np.mean(rmse["celldset"]) < np.mean(rmse["cell"]), rmse
    assert np.mean(within["celldset"]) > w_cell
    print(f"   κύτταρο×dataset: RMSE {np.mean(rmse['celldset']):.3f} < "
          f"{np.mean(rmse['cell']):.3f} (κύτταρο)  OK")

    # ── 6. ridge γονιδίων ≈ per-cell×dataset όταν το κύτταρο είναι γραμμικό
    assert np.mean(within["ridge_genes"]) > 0.9 * np.mean(within["celldset"]), within
    print(f"   ridge γονιδίων: εντός {np.mean(within['ridge_genes']):.3f} vs "
          f"κύτταρο×dset {np.mean(within['celldset']):.3f}  OK")

    # ── 7. ECFP: μαθαίνει τη μετατόπιση φαρμάκου όταν είναι γραμμική στο fp
    a_ecfp = np.nanmean(across["celldset_ecfp"])
    assert a_ecfp > 0.5, a_ecfp
    assert np.mean(rmse["celldset_ecfp"]) < np.mean(rmse["celldset"])
    print(f"   ECFP: PCC μεταξύ {a_ecfp:.3f}, RMSE {np.mean(rmse['celldset_ecfp']):.3f} < "
          f"{np.mean(rmse['celldset']):.3f}  OK")

    # ── 8. χωρίς σήμα κυττάρου, ο per-cell null δεν βρίσκει τίποτα
    s0 = _synthetic(rng, sd_cell=1e-9, shift=0.0)
    w0 = []
    for i in range(k):
        tr, va, te = split_masks(folds_recomputed(s0["drug"], 1, k), i, k, v)
        p, _ = predict_nulls(s0["y"], s0["cell"], s0["dset"], tr, va, te)
        w0.append(full_metrics(p["cell"], s0["y"][te], s0["drug"][te],
                               s0["cell"][te])["pcc_within_drug_mean"])
    assert abs(np.mean(w0)) < 0.05, w0
    print(f"   χωρίς σήμα κυττάρου: εντός {np.mean(w0):+.3f} ≈ 0  OK")

    print("\nselftest: ΟΛΑ ΠΕΡΑΣΑΝ")


# ── κύριο ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--run", help="φάκελος run του 3d_kfold_v2 (folds + σύγκριση)")
    ap.add_argument("--folds-file",
                    help="dataset/folds_<split>_s<seed>_k<k>.json — τρέχει τα "
                         "δάπεδα ΧΩΡΙΣ να χρειάζεται run μοντέλου. Αν δοθεί "
                         "μαζί με --run, προτιμάται αυτό ως πηγή folds")
    ap.add_argument("--val-folds", type=int, default=1,
                    help="μόνο χωρίς --run (αλλιώς από το cfg.json του run)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="default: οι seeds του cfg.json του run")
    ap.add_argument("--genes", type=int, default=None,
                    help="top-k γονίδια για το ridge (default: του run)")
    ap.add_argument("--no-ridge", action="store_true", help="χωρίς ridge γονιδίων")
    ap.add_argument("--no-ecfp", action="store_true", help="χωρίς ECFP (δεν θέλει rdkit)")
    ap.add_argument("--out", default=None, help="default: <run>/null_v2")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return
    if not a.run and not a.folds_file:
        ap.error("χρειάζεται --run ή --folds-file (ή --selftest)")

    # ── ΧΩΡΙΣ RUN: τα δάπεδα από το παγωμένο αρχείο folds ──────────────
    # Τα δάπεδα δεν χρειάζονται μοντέλο, μόνο την ανάθεση folds. Έτσι
    # μετριούνται ΠΡΙΝ ξοδευτούν ώρες εκπαίδευσης.
    if not a.run:
        run_dir = None
        saved = json.load(open(a.folds_file, encoding="utf-8"))
        k = int(saved["n_folds"])
        v = int(a.val_folds)
        seeds = a.seeds if a.seeds else [int(saved["seed"])]
        top_k = a.genes or 1000
        out_dir = a.out or os.path.join(a.data, "null_v2_nofolds")
        os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
        print(f"ΧΩΡΙΣ run μοντέλου — folds από "
              f"{os.path.basename(a.folds_file)} | k={k} v={v} "
              f"seeds={seeds} genes=top-{top_k}")
        if saved.get("group_col") != "canon":
            print(f"ΠΡΟΣΟΧΗ: group_col={saved.get('group_col')} — "
                  f"το per-cell null είναι ουσιαστικό μόνο στο blind_drug")
    else:
        run_dir = os.path.abspath(a.run)
        cfg = json.load(open(os.path.join(run_dir, "cfg.json")))
        k = int(cfg["n_folds"])
        v = int(cfg.get("val_folds", 1))
        seeds = a.seeds if a.seeds else list(cfg["seeds"])
        top_k = a.genes or int(cfg.get("top_k_genes", 1000))
        out_dir = a.out or os.path.join(run_dir, "null_v2")
        os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)

        if cfg.get("split_type") != "blind_drug":
            print(f"ΠΡΟΣΟΧΗ: split_type={cfg.get('split_type')} — "
                  f"το per-cell null είναι ουσιαστικό μόνο στο blind_drug")

    pairs = load_pairs(a.data)
    y = pairs["ln_ic50"].to_numpy(dtype=np.float64)
    cell = pairs["cell_row"].to_numpy()
    dset = pairs["dataset"].astype(str).eq("GDSC2").to_numpy().astype(np.int64)
    drug_metric = pairs["smiles"].to_numpy()        # όπως το analyse_folds.py
    print(f"ζεύγη: {len(pairs):,} | σειρές: {pairs.cell_row.nunique()} | "
          f"φάρμακα (όνομα): {pairs.drug_name.nunique()} | GDSC2: {dset.sum():,}")

    X = None
    if not a.no_ridge:
        X = np.load(os.path.join(a.data, "expression.npy")).astype(np.float64)
        print(f"έκφραση: {X.shape[0]} × {X.shape[1]:,} → top-{top_k} ανά fold")

    need_canon = not a.no_ecfp
    fp = drug_key = None
    if need_canon:
        print("canonical SMILES + ECFP4 (rdkit)...")
        add_canon(pairs)
        canons = sorted(pairs["canon"].unique())
        drug_key = pairs["canon"].map({c: i for i, c in enumerate(canons)}).to_numpy()
        fp = ecfp_matrix(canons)
        print(f"   {len(canons)} δομές, μέση πυκνότητα bit {fp.mean():.3f}")

    model = (model_rows(run_dir) if run_dir and os.path.exists(
        os.path.join(run_dir, "per_run.csv")) else None)

    rows: List[dict] = []
    for seed in seeds:
        fold_of_row = source = None
        if a.folds_file:
            if "canon" not in pairs:
                add_canon(pairs)
            fold_of_row = folds_from_file(a.folds_file,
                                          pairs["canon"].to_numpy(), seed, k)
            source = os.path.basename(a.folds_file)
        if fold_of_row is None:
            fold_of_row = folds_from_run(run_dir, seed, k, len(pairs))
            source = "test_idx.npy"
        if fold_of_row is None:
            fold_of_row = folds_from_test_true(run_dir, seed, k, pairs)
            source = "test_true.npy (ανά drug_name)"
        if fold_of_row is None:
            if "canon" not in pairs:
                add_canon(pairs)
            fold_of_row = folds_recomputed(pairs["canon"].to_numpy(), seed, k)
            source = "αναπαραγωγή make_folds"
        print(f"[seed {seed}] folds από {source}")

        for i in range(k):
            tr, va, te = split_masks(fold_of_row, i, k, v)
            if model is not None:
                m = model[(model.seed == seed) & (model.fold == i)]
                if len(m) == 1 and "n_test" in m and int(m.n_test.iloc[0]) != int(te.sum()):
                    raise SystemExit(
                        f"ΑΣΥΜΦΩΝΙΑ seed {seed} fold {i}: n_test {int(te.sum()):,} "
                        f"εδώ vs {int(m.n_test.iloc[0]):,} στο per_run.csv — "
                        f"τα folds δεν ταυτίζονται, σταματώ.")

            Xc = standardise_cells(X, cell, tr, top_k) if X is not None else None
            preds, info = predict_nulls(y, cell, dset, tr, va, te, Xc=Xc,
                                        drug_key=drug_key, fp=fp)
            np.savez_compressed(os.path.join(out_dir, "preds", f"s{seed}_f{i:02d}.npz"),
                                test_idx=np.flatnonzero(te), **preds)

            base = {"seed": seed, "fold": i, "n_train": int(tr.sum()),
                    "n_val": int(va.sum()), "n_test": int(te.sum()),
                    "fold_source": source}
            line = [f"  fold {i}: n_test {int(te.sum()):,}"]
            for b, pr in preds.items():
                r = dict(base, baseline=b,
                         alpha=info.get(f"alpha_{b}", np.nan))
                r.update(full_metrics(pr, y[te], drug_metric[te], cell[te]))
                rows.append(r)
                if b != "global":
                    line.append(f"{b} {r['pcc_within_drug_mean']:.3f}/"
                                f"{r['pcc_across_drugs']:+.3f}")
            print(" | ".join(line) + "   (PCC εντός/μεταξύ)")

    df = pd.DataFrame(rows)
    if model is not None:
        mm = model[model.seed.isin(seeds)]
        df = pd.concat([df, mm], ignore_index=True, sort=False)
    lead = ["seed", "fold", "baseline", "n_train", "n_val", "n_test",
            "fold_source", "alpha"]
    df = df[[c for c in lead if c in df] + [c for c in df if c not in lead]]
    df.to_csv(os.path.join(out_dir, "null_per_run.csv"), index=False)

    meta = {"run": (os.path.basename(run_dir) if run_dir else "ΧΩΡΙΣ_RUN"),
            "folds_file": (os.path.basename(a.folds_file) if a.folds_file
                           else None),
            "n_folds": k, "val_folds": v,
            "seeds": seeds, "n_pairs": int(len(pairs)), "top_k_genes": top_k,
            "drug_group_for_metrics": "smiles"}
    summary = summarise(df, meta)
    json.dump(summary, open(os.path.join(out_dir, "null_summary.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"\nΓράφτηκαν: {out_dir}/null_per_run.csv, null_summary.json, preds/")


if __name__ == "__main__":
    main()
