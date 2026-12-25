#!/usr/bin/env python
"""
summarize_higeo.py -- ενοποιεί τα *_metrics.json του dump_higeo_preds.py σε
έναν πίνακα, με τα σημεία αναφοράς της διατριβής δίπλα.

    python summarize_higeo.py --dir preds/
    python summarize_higeo.py --selftest
"""
import argparse
import glob
import json
import os

# Σημεία αναφοράς. ΠΡΟΣΟΧΗ: δεν είναι απευθείας συγκρίσιμα -- άλλο dataset
# (177 vs 416 φάρμακα), άλλα omics, άλλο split. Μπαίνουν για προσανατολισμό.
REF = [
    ("paper Hi-GeoMVP db",   dict(pcc_overall=0.596, rmse=2.165)),
    ("paper Hi-GeoMVP cb",   dict(pcc_overall=0.879, rmse=1.342,
                                  pcc_within_drug_mean=0.358)),
    ("δικό μας GeoGNN db",   dict(pcc_overall=0.468, rmse=2.574, r2=0.083,
                                  pcc_within_drug_mean=0.574,
                                  pcc_across_drugs=0.398,
                                  frac_from_drug_offset=0.768, sd_ratio=0.539)),
    ("δάπεδο κύτταρο×dataset", dict(pcc_overall=0.320, rmse=2.600, r2=0.081,
                                  pcc_within_drug_mean=0.587,
                                  pcc_across_drugs=0.115)),
    ("δάπεδο ECFP4+ridge add", dict(pcc_overall=0.462, rmse=2.441, r2=0.185,
                                  pcc_within_drug_mean=0.587,
                                  pcc_across_drugs=0.401)),
]

COLS = [("pcc_overall", "PCC ολ."), ("pcc_within_drug_mean", "εντός φ."),
        ("pcc_across_drugs", "μεταξύ φ."), ("rmse", "RMSE"), ("r2", "R²"),
        ("frac_from_drug_offset", "frac off"), ("sd_ratio", "sd ratio")]


def fmt(v, w=9):
    if v is None:
        return " " * (w - 1) + "·"
    if isinstance(v, float):
        return f"{v:>{w}.4f}" if v == v else " " * (w - 3) + "nan"
    return f"{v:>{w}}"


def row(label, m, width=30):
    return label.ljust(width) + "".join(fmt(m.get(k)) for k, _ in COLS)


def table(runs):
    width = 30
    head = "run".ljust(width) + "".join(f"{h:>9}" for _, h in COLS)
    out = [head, "-" * len(head)]
    for name, m in runs:
        out.append(row(name, m, width))
    if runs:
        out.append("-" * len(head))
    for name, m in REF:
        out.append(row("[αναφ] " + name, m, width))
    return "\n".join(out)


def spread(runs, key="pcc_overall"):
    vals = [(n, m[key]) for n, m in runs if isinstance(m.get(key), float) and m[key] == m[key]]
    db = [(n, v) for n, v in vals if "_db_" in n]
    if len(db) < 2:
        return None
    lo, hi = min(db, key=lambda t: t[1]), max(db, key=lambda t: t[1])
    mean = sum(v for _, v in db) / len(db)
    var = sum((v - mean) ** 2 for _, v in db) / (len(db) - 1)
    return (len(db), mean, var ** 0.5, lo, hi)


def load(d):
    runs = []
    for p in sorted(glob.glob(os.path.join(d, "*_metrics.json"))):
        with open(p) as f:
            m = json.load(f)
        runs.append((os.path.basename(p).replace("_metrics.json", ""), m))
    return runs


def write_csv(runs, path):
    import csv
    keys = ["n_pairs", "n_drugs", "n_cells"] + [k for k, _ in COLS] + \
           ["pcc_within_drug_sd", "pcc_within_drug_fisher", "closure_err",
            "var_true", "ckpt_epoch"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run"] + keys)
        for name, m in runs:
            w.writerow([name] + [m.get(k) for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="preds")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        fake = [("higeo_db_part0", dict(pcc_overall=0.531, pcc_within_drug_mean=0.505,
                                        pcc_across_drugs=0.553, rmse=2.275, r2=0.155,
                                        frac_from_drug_offset=0.669, sd_ratio=0.531)),
                ("higeo_db_part1", dict(pcc_overall=0.572, pcc_within_drug_mean=0.512,
                                        pcc_across_drugs=0.601, rmse=2.21, r2=0.17,
                                        frac_from_drug_offset=0.65, sd_ratio=0.55))]
        print(table(fake))
        s = spread(fake)
        print(f"\nspread -> n={s[0]} mean={s[1]:.4f} sd={s[2]:.4f} "
              f"min={s[3][0]}:{s[3][1]:.4f} max={s[4][0]}:{s[4][1]:.4f}")
        print("\nSELFTEST: OK")
        return 0

    runs = load(a.dir)
    if not runs:
        print(f"Κανένα *_metrics.json στο {a.dir}/")
        return 1
    print(table(runs))

    s = spread(runs)
    if s:
        n, mean, sd, lo, hi = s
        print(f"\nDRUG-BLIND, {n} parts στο ΙΔΙΟ σταθερό test set των 17 φαρμάκων:")
        print(f"  PCC ολικό: μέσος {mean:.4f}, sd {sd:.4f}, "
              f"εύρος {lo[1]:.4f} ({lo[0]}) – {hi[1]:.4f} ({hi[0]})")
        print(f"  Το paper αναφέρει 0,5960 χωρίς καμία τυπική απόκλιση.")
        if hi[1] >= 0.59:
            print("  -> το δημοσιευμένο πέφτει ΜΕΣΑ στο εύρος των parts: συμβατό με"
                  "\n     αναφορά του καλύτερου part, δηλαδή επιλογή πάνω στο test set.")
        else:
            print("  -> το δημοσιευμένο είναι ΠΑΝΩ από όλα τα parts: το κενό δεν"
                  "\n     εξηγείται από την επιλογή part· ψάξε υπερπαραμέτρους.")

    out = os.path.join(a.dir, "summary.csv")
    write_csv(runs, out)
    print(f"\nΓράφτηκε: {out}")

    bad = [n for n, m in runs
           if isinstance(m.get("closure_err"), float) and m["closure_err"] > 1e-9]
    if bad:
        print(f"ΠΡΟΣΟΧΗ: closure_err > 1e-9 στα: {', '.join(bad)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
