"""
Μαζεύει όλα τα metrics.json από το results/ και βγάζει πίνακα
mean ± std ανά (model, dataset, split, torsion/D_bond).

    python collect_results.py
    python collect_results.py --filter blind_drug
    python collect_results.py --paired          # 2D vs 3D ανά split_seed
    python collect_results.py --csv summary.csv

[v4.1] Σαρώνει ΟΛΟΥΣ τους υποφακέλους του results/ (3d_baseline, baseline_2, ...)
       και ομαδοποιεί και κατά `model`, ώστε 2D και 3D να μην ανακατεύονται.
"""

from __future__ import annotations

import os
import json
import glob
import argparse
from collections import defaultdict

import numpy as np


def find_results_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    # <root>/src/<something>/collect_results.py -> <root>/results
    return os.path.join(os.path.dirname(os.path.dirname(here)), "results")


def model_of(m: dict) -> str:
    """Όνομα μοντέλου: ρητό πεδίο, αλλιώς συμπέρασμα από το D_bond."""
    if m.get("model"):
        return m["model"]
    db = m.get("bond_feat_dim")
    if db == 2:
        return "gine_2d"
    if db == 6:
        return "geo_3d"
    if db == 8:
        return "geo_3d+tors"
    return "?"


def load_rows(root: str, filt: str | None) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(root, "*", "*", "metrics.json")))
    paths += sorted(glob.glob(os.path.join(root, "*", "metrics.json")))
    rows = []
    for p in sorted(set(paths)):
        try:
            with open(p) as f:
                m = json.load(f)
        except Exception as e:
            print(f"  (παράλειψη {p}: {e})")
            continue
        if filt and filt not in m.get("run_id", ""):
            continue
        if "test_rmse" not in m:
            continue
        rows.append(m)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="results root (default: auto)")
    ap.add_argument("--filter", default=None,
                    help="κράτα μόνο runs που περιέχουν αυτό στο run_id")
    ap.add_argument("--paired", action="store_true",
                    help="ζευγαρωμένη σύγκριση μοντέλων ανά split_seed")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    root = args.dir or find_results_root()
    rows = load_rows(root, args.filter)
    if not rows:
        print(f"Κανένα metrics.json στο {root}"
              + (f" με φίλτρο '{args.filter}'" if args.filter else ""))
        return

    groups = defaultdict(list)
    for m in rows:
        groups[(model_of(m), m.get("dataset", "?"), m.get("split_type", "?"))].append(m)

    hdr = (f"{'model':13s} {'dataset':8s} {'split':11s} {'n':>3s}  "
           f"{'RMSE (mean±std)':>20s}  {'PCC (mean±std)':>20s}  {'seeds':>12s}")
    print("\n" + hdr)
    print("-" * len(hdr))

    table = []
    for key in sorted(groups.keys(), key=lambda k: (str(k[2]), str(k[0]))):
        model, ds, split = key
        ms = groups[key]
        r = np.array([m["test_rmse"]    for m in ms], dtype=float)
        c = np.array([m["test_pearson"] for m in ms], dtype=float)
        seeds = sorted({str(m.get("split_seed", "?")) for m in ms})
        seed_s = ",".join(seeds)
        if len(seed_s) > 12:
            seed_s = seed_s[:9] + "..."
        rs = float(r.std(ddof=1)) if len(r) > 1 else float("nan")
        cs = float(c.std(ddof=1)) if len(c) > 1 else float("nan")

        print(f"{model:13s} {str(ds):8s} {str(split):11s} {len(ms):3d}  "
              f"{r.mean():9.4f} ± {rs:7.4f}  {c.mean():9.4f} ± {cs:7.4f}  {seed_s:>12s}")

        table.append({"model": model, "dataset": ds, "split": split, "n_runs": len(ms),
                      "rmse_mean": round(float(r.mean()), 4), "rmse_std": round(rs, 4),
                      "rmse_min": round(float(r.min()), 4), "rmse_max": round(float(r.max()), 4),
                      "pcc_mean": round(float(c.mean()), 4), "pcc_std": round(cs, 4),
                      "split_seeds": seed_s})

    print()
    for key, ms in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(ms) < 2:
            continue
        r = np.array([m["test_rmse"] for m in ms], dtype=float)
        print(f"  {key[0]} / {key[2]}: RMSE εύρος {r.min():.4f} – {r.max():.4f} "
              f"(span {r.max()-r.min():.4f} σε {len(ms)} splits)")

    # ── Ζευγαρωμένη σύγκριση μοντέλων στο ίδιο split_seed ──
    if args.paired:
        print("\n" + "=" * 68)
        print("ΖΕΥΓΑΡΩΜΕΝΗ ΣΥΓΚΡΙΣΗ (ίδιο split_seed)")
        print("=" * 68)
        by_split = defaultdict(dict)   # (dataset, split) -> {model: {seed: (rmse,pcc)}}
        for m in rows:
            k = (m.get("dataset", "?"), m.get("split_type", "?"))
            by_split[k].setdefault(model_of(m), {})[m.get("split_seed")] = \
                (m["test_rmse"], m["test_pearson"])

        from itertools import combinations, product as iproduct
        for k, per_model in sorted(by_split.items(), key=str):
            names = sorted(per_model)
            for a, b in combinations(names, 2):
                common = sorted(set(per_model[a]) & set(per_model[b]),
                                key=lambda x: (x is None, x))
                if len(common) < 2:
                    continue
                ra = np.array([per_model[a][s][0] for s in common])
                rb = np.array([per_model[b][s][0] for s in common])
                ca = np.array([per_model[a][s][1] for s in common])
                cb = np.array([per_model[b][s][1] for s in common])
                n = len(common)

                def report(x, y, label, lower_better):
                    d = y - x
                    sd = d.std(ddof=1)
                    se = sd / np.sqrt(n) if sd > 0 else 0.0
                    t = d.mean() / se if se > 0 else float("nan")
                    cnt = sum(1 for g in iproduct([1, -1], repeat=n)
                              if abs((d * np.array(g)).mean()) >= abs(d.mean()) - 1e-12)
                    wins = int(sum(d < 0)) if lower_better else int(sum(d > 0))
                    print(f"    {label}: {x.mean():.4f} -> {y.mean():.4f}  "
                          f"διαφ {d.mean():+.4f}  t={t:.2f}  p={cnt/2**n:.3f}  "
                          f"({b} καλύτερο σε {wins}/{n})")

                print(f"\n  {k[0]} / {k[1]} | {a}  vs  {b}  "
                      f"| κοινά split_seeds: {common}")
                report(ra, rb, "RMSE", True)
                report(ca, cb, "PCC ", False)

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader(); w.writerows(table)
        print(f"\nΓράφτηκε: {args.csv}")

    print("\nΑναλυτικά:")
    for m in sorted(rows, key=lambda m: (model_of(m), str(m.get("split_seed")))):
        print(f"  {model_of(m):13s} ss={str(m.get('split_seed','?')):>3s} "
              f"{m.get('dataset','?'):6s} {m.get('split_type','?'):11s} "
              f"RMSE={m['test_rmse']:.4f} PCC={m['test_pearson']:.4f} "
              f"ep={m.get('best_epoch','?')} n_test={m.get('n_test','?')}")


if __name__ == "__main__":
    main()
