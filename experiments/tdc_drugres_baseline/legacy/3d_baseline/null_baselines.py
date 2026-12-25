"""
Null baselines για blind_drug — ΚΑΜΙΑ πληροφορία φαρμάκου.

Απαντά: πόσο από την απόδοση οφείλεται στην αναπαράσταση του φαρμάκου
και πόσο σε μέσους όρους ανά κυτταρική σειρά;

v2: φιλτράρει ΑΚΡΙΒΩΣ τα ίδια φάρμακα με το 3d_baseline_v4, διαβάζοντας
    το cache του. (Η v1 πετούσε το φάρμακο με βάση το πλήθος ζευγών —
    λάθος, γιατί πολλά φάρμακα έχουν 930 ζεύγη, οπότε τα splits
    έπεφταν σε διαφορετικά δείγματα.)

    for s in 0 1 2 3 4; do python null_baselines.py --split blind_drug --split-seed $s; done
"""
from __future__ import annotations
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import torch
from tdc.multi_pred import DrugRes
from sklearn.model_selection import train_test_split, GroupShuffleSplit


def rmse(p, t):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(t)) ** 2)))


def pcc(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    if p.std() < 1e-12 or t.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(p, t)[0, 1])


def valid_smiles_from_3d_cache(cache_dir: str, dataset: str):
    """Τα SMILES που το 3d_baseline_v4 κράτησε. Εγγυάται ίδια splits."""
    pattern = os.path.join(cache_dir, f"{dataset.lower()}_geognn_v4_tor*_cseed*.pt")
    hits = sorted(glob.glob(pattern))
    if not hits:
        return None
    try:
        d = torch.load(hits[0], map_location="cpu", weights_only=False)
        g = d["graphs"]
        valid = {s for s, (da, db, _) in g.items() if da is not None and db is not None}
        print(f"3D cache: {os.path.basename(hits[0])} -> {len(valid)}/{len(g)} έγκυρα φάρμακα")
        return valid
    except Exception as e:
        print(f"ΠΡΟΣΟΧΗ: αποτυχία ανάγνωσης 3D cache ({e})")
        return None


def make_splits(df, split_type, s, test_size=0.10, val_size=0.111):
    idx = np.arange(len(df))
    if split_type == "random":
        dev, test = train_test_split(idx, test_size=test_size, random_state=s, shuffle=True)
        train, val = train_test_split(dev, test_size=val_size, random_state=s, shuffle=True)
        return train, val, test

    col = ("Drug_ID" if split_type == "blind_drug" and "Drug_ID" in df.columns
           else "Drug" if split_type == "blind_drug"
           else "Cell Line_ID" if "Cell Line_ID" in df.columns else "Cell Line")
    groups = df[col].astype(str).to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=s)
    dev_pos, test_pos = next(gss.split(idx, groups=groups))
    dev, test = idx[dev_pos], idx[test_pos]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=s)
    tr_pos, va_pos = next(gss2.split(dev, groups=groups[dev]))
    return dev[tr_pos], dev[va_pos], test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="GDSC1")
    ap.add_argument("--split", default="blind_drug")
    ap.add_argument("--split-seed", type=int, default=44)
    ap.add_argument("--test-size", type=float, default=0.10)
    ap.add_argument("--val-size", type=float, default=0.111)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None,
                    help="προσάρτησε μια γραμμή JSON με τα αποτελέσματα σε αυτό το αρχείο")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    cache_dir = a.cache_dir or os.path.join(root, "cache")

    df = DrugRes(name=a.dataset).get_data()

    valid = valid_smiles_from_3d_cache(cache_dir, a.dataset)
    if valid is None:
        print("!" * 60)
        print("ΔΕΝ ΒΡΕΘΗΚΕ 3D cache — τα splits ΔΕΝ θα ταιριάζουν με των μοντέλων.")
        print("!" * 60)
    else:
        before = len(df)
        df = df[df["Drug"].astype(str).isin(valid)].copy()
        df.reset_index(drop=True, inplace=True)
        print(f"Ευθυγράμμιση με 3D: αφαιρέθηκαν {before-len(df)} ζεύγη -> {len(df):,}")

    tr, va, te = make_splits(df, a.split, a.split_seed, a.test_size, a.val_size)
    print(f"[{a.split} seed={a.split_seed}] train={len(tr):,} val={len(va):,} test={len(te):,}")

    y = df["Y"].astype(float).to_numpy()
    cell_col = "Cell Line_ID" if "Cell Line_ID" in df.columns else "Cell Line"
    cells = df[cell_col].astype(str).to_numpy()
    y_te = y[te]

    gm = y[tr].mean()
    r1 = rmse(np.full_like(y_te, gm), y_te)

    tr_means = pd.Series(y[tr]).groupby(pd.Series(cells[tr])).mean()
    p2 = np.array([tr_means.get(c, gm) for c in cells[te]])
    r2, c2 = rmse(p2, y_te), pcc(p2, y_te)

    print("\n" + "=" * 58)
    print(f"NULL BASELINES — {a.split}, split_seed={a.split_seed}, n_test={len(te):,}")
    print("=" * 58)
    print(f"  1. Global mean ({gm:.4f})      RMSE = {r1:.4f}   PCC = n/a")
    print(f"  2. Per-cell-line mean          RMSE = {r2:.4f}   PCC = {c2:.4f}")
    print("=" * 58)

    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({
                "split_type": a.split, "split_seed": a.split_seed,
                "n_test": int(len(te)),
                "global_mean_rmse": round(r1, 4),
                "cellmean_rmse": round(r2, 4), "cellmean_pcc": round(c2, 4),
            }) + "\n")
        print(f"Προστέθηκε στο {a.out}")


if __name__ == "__main__":
    main()
