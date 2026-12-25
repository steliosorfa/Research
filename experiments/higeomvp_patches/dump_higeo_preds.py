#!/usr/bin/env python
"""
dump_higeo_preds.py  --  εξαγωγή προβλέψεων Hi-GeoMVP με ταυτότητες (cell, drug)
και διάσπαση εντός/μεταξύ φαρμάκων, συμβατή με analyse_folds.py.

ΤΟΠΟΘΕΤΗΣΗ: στη ρίζα του repo Hi-GeoMVP (δίπλα στο train_GeoMVP_5fold.py).
Όλα τα paths στον κώδικά τους είναι σχετικά με το os.getcwd(), άρα ΠΡΕΠΕΙ
να τρέχει από εκεί.

ΧΡΗΣΗ
  # 1) εκπαίδευση, όπως στο README (μία φορά ανά part)
  python train_GeoMVP_5fold.py --train_type db --part 0 --device 0
  # 2) εξαγωγή από το αποθηκευμένο checkpoint του ίδιου part
  python dump_higeo_preds.py --train_type db --part 0 --device 0 --out preds/

  python dump_higeo_preds.py --selftest      # έλεγχος μόνο των μετρικών, χωρίς torch

ΕΞΟΔΟΣ
  <out>/higeo_<train_type>_part<k>_pred.csv   στήλες: cell_id,drug_id,y_true,y_pred
  <out>/higeo_<train_type>_part<k>_metrics.json

ΠΡΟΣΟΧΗ: τα flags του μοντέλου (--use_raw_gene, --use_regulizer, --dropout_rate,
--embed_dim, --hidden_dim, --layer_num, --view_dim, --readout, --use_cnn,
--use_predined_gene_cluster, --scheduler_type) ΠΡΕΠΕΙ να είναι ίδια με της
εκπαίδευσης: και το όνομα του checkpoint και το model_config χτίζονται από αυτά.
"""
import argparse
import json
import os
import sys

import numpy as np


# ----------------------------------------------------------------------------
# Μετρικές -- ίδιοι ορισμοί με το analyse_folds.py της διατριβής
# ----------------------------------------------------------------------------
def _pcc(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size < 3:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:      # σταθερή πρόβλεψη -> ΑΠΡΟΣΔΙΟΡΙΣΤΟ, όχι 0
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def decompose(y_true, y_pred, drug_id, min_cells=3):
    """Επιστρέφει το ίδιο λεξικό μετρικών με το analyse_folds.py.

    MSE = (μετατόπιση ανά φάρμακο)^2 + (σφάλμα εντός φαρμάκου)^2
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    drug_id = np.asarray(drug_id).ravel()

    err = y_pred - y_true
    mse = float(np.mean(err ** 2))

    drugs = np.unique(drug_id)
    offs, within_sq, n_per = [], [], []
    per_drug_pcc, true_means, pred_means, used = [], [], [], []
    for d in drugs:
        m = drug_id == d
        n = int(m.sum())
        o = float(err[m].mean())                   # μετατόπιση αυτού του φαρμάκου
        offs.append(o)
        within_sq.append(float(np.mean((err[m] - o) ** 2)))
        n_per.append(n)
        true_means.append(float(y_true[m].mean()))
        pred_means.append(float(y_pred[m].mean()))
        if n >= min_cells:
            r = _pcc(y_true[m], y_pred[m])
            if not np.isnan(r):
                per_drug_pcc.append(r)
                used.append(d)

    offs = np.asarray(offs)
    within_sq = np.asarray(within_sq)
    n_per = np.asarray(n_per, dtype=float)
    w = n_per / n_per.sum()

    mse_offset = float(np.sum(w * offs ** 2))      # σταθμισμένο κατά ζεύγη
    mse_within = float(np.sum(w * within_sq))

    per_drug_pcc = np.asarray(per_drug_pcc, dtype=float)
    # Fisher-z μέσος, ως έλεγχος ευρωστίας του απλού μέσου
    z = np.arctanh(np.clip(per_drug_pcc, -0.999999, 0.999999))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))

    return {
        "n_pairs": int(y_true.size),
        "n_drugs": int(drugs.size),
        "n_drugs_scored": int(per_drug_pcc.size),
        "n_cells": None,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - np.sum((y_true - y_pred) ** 2) / sst) if sst > 0 else np.nan,
        "pcc_overall": _pcc(y_true, y_pred),
        "pcc_within_drug_mean": float(per_drug_pcc.mean()) if per_drug_pcc.size else np.nan,
        "pcc_within_drug_sd": float(per_drug_pcc.std(ddof=1)) if per_drug_pcc.size > 1 else np.nan,
        "pcc_within_drug_fisher": float(np.tanh(z.mean())) if per_drug_pcc.size else np.nan,
        "pcc_across_drugs": _pcc(true_means, pred_means),
        "frac_from_drug_offset": mse_offset / mse if mse > 0 else np.nan,
        "frac_from_within_drug": mse_within / mse if mse > 0 else np.nan,
        "closure_err": abs(mse_offset + mse_within - mse) / mse if mse > 0 else np.nan,
        "sd_ratio": float(y_pred.std() / y_true.std()) if y_true.std() > 0 else np.nan,
        "var_true": float(y_true.var()),
    }


def selftest():
    """Συνθετικά δεδομένα γνωστής απάντησης: ο πίνακας του Μέρους Α."""
    rng = np.random.default_rng(0)
    n_d, n_c = 40, 300
    drug_eff = rng.normal(0, 2.5, n_d)        # άξονας φαρμάκου (μεγάλος)
    cell_eff = rng.normal(0, 0.8, n_c)        # άξονας κυττάρου (μικρός)
    did = np.repeat(np.arange(n_d), n_c)
    cid = np.tile(np.arange(n_c), n_d)
    y = drug_eff[did] + cell_eff[cid] + rng.normal(0, 0.5, n_d * n_c)

    ok = True

    # 1) M0 ανά κύτταρο: τέλειο within, μηδέν across
    p = cell_eff[cid]
    m = decompose(y, p, did)
    exp = np.sqrt(cell_eff.var() / y.var())
    # across: σε ΠΛΗΡΗ πίνακα κάθε φάρμακο έχει τα ίδια κύτταρα, άρα οι μέσοι
    # όροι ανά φάρμακο είναι ΤΑΥΤΟΣΗΜΟΙ -> nan (απροσδιόριστο). Σε πραγματικά,
    # αραιά δεδομένα βγαίνει μικρό αλλά μη μηδενικό (~0,03), από την άνιση
    # κάλυψη κυττάρων ανά φάρμακο. Και τα δύο είναι «καμία πληροφορία φαρμάκου».
    acr = m["pcc_across_drugs"]
    print(f"[M0 κύτταρο]  within={m['pcc_within_drug_mean']:.3f} (περ. ~0.85)  "
          f"across={acr} (περ. nan σε πλήρη πίνακα)  "
          f"overall={m['pcc_overall']:.3f} (τύπος sd_mu/sd_y={exp:.3f})")
    ok &= m["pcc_within_drug_mean"] > 0.80
    ok &= (np.isnan(acr) or abs(acr) < 0.35)
    ok &= abs(m["pcc_overall"] - exp) < 0.05

    # 2) M0 ανά φάρμακο: within απροσδιόριστο, across τέλειο
    p = drug_eff[did]
    m = decompose(y, p, did)
    print(f"[M0 φάρμακο]  within={m['pcc_within_drug_mean']} (περ. nan)  "
          f"across={m['pcc_across_drugs']:.3f} (περ. ~1)  "
          f"overall={m['pcc_overall']:.3f}")
    ok &= np.isnan(m["pcc_within_drug_mean"])
    ok &= m["pcc_across_drugs"] > 0.99

    # 3) ταυτότητα διάσπασης MSE
    p = y + rng.normal(0, 1, y.size) + np.repeat(rng.normal(0, 1, n_d), n_c)
    m = decompose(y, p, did)
    print(f"[ταυτότητα]   closure_err={m['closure_err']:.2e} (περ. <1e-9)  "
          f"frac_offset={m['frac_from_drug_offset']:.3f}")
    ok &= m["closure_err"] < 1e-9

    # 4) αναλλοιωτότητα PCC σε αφινικό, ευαισθησία R2
    m1 = decompose(y, y * 0.5 - 7.0, did)
    print(f"[αφινικό]     pcc={m1['pcc_overall']:.4f} (περ. 1.0)  "
          f"r2={m1['r2']:.3f} (περ. πολύ αρνητικό)  sd_ratio={m1['sd_ratio']:.2f}")
    ok &= m1["pcc_overall"] > 0.9999
    ok &= m1["r2"] < 0

    print("\nSELFTEST:", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# Εξαγωγή προβλέψεων
# ----------------------------------------------------------------------------
def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--out', type=str, default='preds')
    p.add_argument('--ckpt', type=str, default=None,
                   help='διαδρομή .pth· αν λείπει, χτίζεται από τα flags')
    p.add_argument('--cluster_pth', type=str, default=None,
                   help='το <run_id>_cluster.pth που έσωσε η εκπαίδευση. ΣΥΝΙΣΤΑΤΑΙ: '
                        'εγγυάται ότι τα graclus clusters είναι ΤΑ ΙΔΙΑ με της '
                        'εκπαίδευσης, αλλιώς το state_dict δεν ταιριάζει. '
                        'Αν λείπει, χτίζεται από τα flags· βάλε "recompute" για '
                        'να ξαναϋπολογιστούν με graclus.')
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--num_workers', type=int, default=0)
    # --- πρέπει να ταιριάζουν με την εκπαίδευση ---
    p.add_argument('--train_type', type=str, default='db')
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--test_portion', type=float, default=0.2)
    p.add_argument('--embed_dim', type=int, default=256)
    p.add_argument('--dropout_rate', type=float, default=0.4)
    p.add_argument('--layer_num', type=int, default=2)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--view_dim', type=int, default=256)
    p.add_argument('--readout', type=str, default='mean')
    p.add_argument('--use_norm_ic50', type=str, default='False')
    p.add_argument('--use_regulizer', type=str, default='True')
    p.add_argument('--use_regulizer_drug', type=str, default='True')
    p.add_argument('--use_drug_path_way', type=str, default='True')
    p.add_argument('--use_cnn', type=str, default='False')
    p.add_argument('--use_raw_gene', type=str, default='True')
    p.add_argument('--use_predined_gene_cluster', type=str, default='False')
    p.add_argument('--scheduler_type', type=str, default='OP')
    p.add_argument('--drug_ablation', type=str, default='False')
    p.add_argument('--min_cells', type=int, default=3)
    return p.parse_args()


def main():
    args = arg_parse()
    if args.selftest:
        return selftest()

    import torch
    sys.path.insert(0, os.getcwd())
    from prepare_data.DRP_loader import multi_DRP_dataset, multi_drp_loader
    from prepare_data.create_drp_dict import read_dr_dict, n_fold_split
    from train_model.train_test_GeoMVP_5_fold import (
        DRP_multi_view, DRP_multi_view_ablation, DRP_multi_view_ablation_drug)

    device = torch.device("cuda:" + str(args.device) if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    drug_response_dict, drug_name, cell_name = read_dr_dict()

    # ΙΔΙΟ split με την εκπαίδευση: ίδιο seed, ίδιο train_type.
    # Σημείωση: στο n_fold_split το test_portion ΑΓΝΟΕΙΤΑΙ (hardcoded 0.1) και
    # το test set είναι ΣΤΑΘΕΡΟ για όλα τα parts.
    train_dict, val_dict, test_idx = n_fold_split(
        type=args.train_type, drug_name=drug_name, cell_name=cell_name,
        drug_response_dict=drug_response_dict, seed=args.seed,
        test_portion=args.test_portion)
    print(f"test pairs: {len(test_idx)}")

    test_set = multi_DRP_dataset(drp_idx=test_idx,
                                 use_norm_ic50=args.use_norm_ic50,
                                 use_raw_gene=args.use_raw_gene)

    # ΤΟ ΚΡΙΣΙΜΟ: shuffle=False, ώστε η σειρά του loader == σειρά του test_set.DR
    test_loader = multi_drp_loader(test_set, batch_size=args.batch_size,
                                   shuffle=False, num_workers=args.num_workers,
                                   use_raw_gene=args.use_raw_gene)

    model_config = {
        'embed_dim': args.embed_dim, 'dropout_rate': args.dropout_rate,
        'hidden_dim': args.hidden_dim, 'layer_num': args.layer_num,
        'readout': args.readout, 'use_regulizer': args.use_regulizer,
        'use_drug_path_way': args.use_drug_path_way,
        'use_regulizer_drug': args.use_regulizer_drug, 'use_smiles': False,
        'view_dim': args.view_dim, 'JK': 'True', 'use_cnn': args.use_cnn,
        'use_predined_gene_cluster': args.use_predined_gene_cluster}

    # --- clusters: ΠΡΕΠΕΙ να είναι ίδια με της εκπαίδευσης, αλλιώς αλλάζει ο
    # αριθμός κόμβων μετά το max_pool και το state_dict δεν ταιριάζει ---
    cl_path = args.cluster_pth or (
        f"./TB_5_fold/best_model_{args.train_type}_{args.part}_layernorm/"
        f"{args.use_predined_gene_cluster}_{args.scheduler_type}_{args.dropout_rate}_cluster.pth")
    if cl_path != 'recompute' and os.path.exists(cl_path):
        print(f"clusters από: {cl_path}")
        mut_c, cnv_c, ge_c = torch.load(cl_path, map_location=device, weights_only=False)
        to_dev = lambda c: ({i: j.to(device) for i, j in c.items()}
                            if isinstance(c, dict) else c.to(device))
        mut_c, cnv_c, ge_c = to_dev(mut_c), to_dev(cnv_c), to_dev(ge_c)
    else:
        print("clusters: επανυπολογισμός με graclus (πρέπει να είναι ντετερμινιστικός!)")
        import train_GeoMVP_5fold as T   # module-level: χτίζει τα clusters
        if args.use_predined_gene_cluster == 'True':
            ge_c, mut_c, cnv_c = (T.ge_pathway_cluster.to(device),
                                  T.mut_pathway_cluster.to(device),
                                  T.cnv_pathway_cluster.to(device))
        else:
            to_dev = lambda c: {i: j.to(device) for i, j in c.items()}
            ge_c, mut_c, cnv_c = to_dev(T.ge_cluster), to_dev(T.mut_cluster), to_dev(T.cnv_cluster)

    if args.use_raw_gene == 'True':
        model = DRP_multi_view(mut_c, cnv_c, ge_c, model_config).to(device)
    elif args.drug_ablation == 'False':
        model = DRP_multi_view_ablation(mut_c, cnv_c, ge_c, model_config).to(device)
    else:
        model = DRP_multi_view_ablation_drug(mut_c, cnv_c, ge_c, model_config).to(device)

    # ίδιο μοτίβο ονόματος με το train_multi_view_model
    ckpt_path = args.ckpt or (
        f"./TB_5_fold/best_model_{args.train_type}_{args.part}_layernorm/"
        f"{args.use_predined_gene_cluster}_{args.scheduler_type}_{args.dropout_rate}.pth")
    print(f"checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    print(f"  epoch στο checkpoint: {ck.get('epoch')}")
    model.eval()

    preds = []
    with torch.no_grad():
        for data in test_loader:
            if args.use_raw_gene == 'True':
                drug_atom, drug_bond, ge, cnv, mut, raw_gene, ic50 = data
                out = model(drug_atom.to(device), drug_bond.to(device), ge.to(device),
                            mut.to(device), cnv.to(device), raw_gene.to(device))
            else:
                drug_atom, drug_bond, ge, cnv, mut, ic50 = data
                out = model(drug_atom.to(device), drug_bond.to(device), ge.to(device),
                            mut.to(device), cnv.to(device))
            preds.append(out['pred'].float().cpu().numpy().ravel())
    y_pred = np.concatenate(preds)

    # test_set.DR: [cell, drug, ic50, norm_ic50] στη ΣΕΙΡΑ του test_idx
    DR = np.asarray(test_set.DR, dtype=object)
    cell_id = np.array([r[0] for r in DR])
    drug_id = np.array([r[1] for r in DR])
    col = 3 if args.use_norm_ic50 == 'True' else 2
    y_true = np.array([float(r[col]) for r in DR])

    assert len(y_pred) == len(y_true), (
        f"ΑΣΥΜΦΩΝΙΑ μήκους: {len(y_pred)} προβλέψεις vs {len(y_true)} ζεύγη. "
        "Ο loader πρέπει να τρέξει με shuffle=False και drop_last=False.")

    os.makedirs(args.out, exist_ok=True)
    tag = f"higeo_{args.train_type}_part{args.part}"
    import csv
    with open(os.path.join(args.out, tag + "_pred.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell_id", "drug_id", "y_true", "y_pred"])
        for c, d, t, p in zip(cell_id, drug_id, y_true, y_pred):
            w.writerow([c, d, f"{t:.6f}", f"{p:.6f}"])

    m = decompose(y_true, y_pred, drug_id, min_cells=args.min_cells)
    m["n_cells"] = int(np.unique(cell_id).size)
    m["train_type"] = args.train_type
    m["part"] = args.part
    m["ckpt_epoch"] = ck.get("epoch")
    with open(os.path.join(args.out, tag + "_metrics.json"), "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    print("\n--- " + tag + " ---")
    for k in ["n_pairs", "n_drugs", "n_drugs_scored", "n_cells", "rmse", "r2",
              "pcc_overall", "pcc_within_drug_mean", "pcc_within_drug_sd",
              "pcc_within_drug_fisher", "pcc_across_drugs",
              "frac_from_drug_offset", "closure_err", "sd_ratio", "var_true"]:
        v = m[k]
        print(f"{k:24s} {v:.4f}" if isinstance(v, float) else f"{k:24s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
