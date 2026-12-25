#!/usr/bin/env python3
"""
make_folds.py — Η ανάθεση group -> fold, μία φορά, για ΟΛΑ τα μοντέλα.

Η ανάθεση είναι αντικείμενο του DATASET, όχι κάποιου μοντέλου: κάθε μοντέλο
της σύγκρισης (ridge, LightGBM, ChemBERTa, GNN, 3D GeoGNN) πρέπει να δει
ακριβώς τα ίδια splits, αλλιώς οι paired συγκρίσεις δεν στέκουν. Γι' αυτό ζει
εδώ και όχι μέσα στο `3d_kfold_v2.py`.

ΓΙΑΤΙ ΔΕΝ ΑΡΚΕΙ ΝΑ ΤΟ ΞΑΝΑΫΠΟΛΟΓΙΖΕΙ ΚΑΘΕ ΜΟΝΤΕΛΟ
Η greedy ανάθεση τρέχει πάνω στα groups που επιβιώνουν. Το 3D μοντέλο πετάει
τις δομές χωρίς παραμέτρους MMFF (3 από 416), ένα 2D baseline τις κρατά όλες.
Μετρήθηκε σε synthetic test: 80 δομές, αφαίρεση ΜΙΑΣ, ίδιος seed -> το fold 0
κρατά 2/8 κοινά groups. Άρα η ανάθεση γράφεται ΜΙΑ φορά από όλες τις δομές,
και κάθε μοντέλο τη διαβάζει.

Το αρχείο ΜΠΑΙΝΕΙ ΣΤΟ GIT: είναι η ταυτότητα του πρωτοκόλλου.

    python pipeline/make_folds.py --data dataset --folds 10 --seeds 44
    python pipeline/make_folds.py --data dataset --folds 10 --seeds 44 --check
    python make_folds.py --selftest

Για χρήση από άλλα scripts:
    from drp.folds import load_assignment, fold_of_row, split_masks
"""
from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np
import pandas as pd

# Οι συναρτήσεις ζουν στο drp.folds — ΜΙΑ υλοποίηση, κοινή με κάθε μοντέλο.
# Αυτό το αρχείο είναι πλέον ΜΟΝΟ το CLI που γράφει/ελέγχει το αρχείο.
from drp.folds import (GROUP_COL, add_canon, assign_groups, file_path,
                       fold_of_row, load_assignment, load_pairs, log,
                       split_masks, write_assignment)


# ────────────────────────────────────────────────────────────────────
def _report(groups: np.ndarray, assign: Dict[str, int], k: int,
            v: int) -> None:
    fold = fold_of_row(assign, groups)
    gser = pd.Series(groups)
    log(f"  {'fold':>5} {'groups':>8} {'ζεύγη test':>12} "
        f"{'ζεύγη val':>11} {'ζεύγη train':>12}")
    for i in range(k):
        tr, va, te = split_masks(fold, i, k, v)
        ng = gser[te].nunique()
        log(f"  {i:>5} {ng:>8} {int(te.sum()):>12,} {int(va.sum()):>11,} "
            f"{int(tr.sum()):>12,}")
    sizes = [int((fold == i).sum()) for i in range(k)]
    log(f"  ισορροπία test: min {min(sizes):,} | max {max(sizes):,} | "
        f"λόγος {max(sizes) / max(min(sizes), 1):.2f}")
    # κάθε group ακριβώς μία φορά στο test
    seen = sum(gser[fold == i].nunique() for i in range(k))
    assert seen == gser.nunique(), "group σε πάνω από ένα test fold"
    log(f"  έλεγχος: {seen} groups, το καθένα σε ΑΚΡΙΒΩΣ ένα test fold ✓")


def _selftest() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat([f"G{i}" for i in range(80)],
                       rng.integers(20, 200, 80))

    a1 = assign_groups(groups, 44, 10)
    a2 = assign_groups(groups, 44, 10)
    assert a1 == a2, "μη ντετερμινιστικό"
    assert assign_groups(groups, 42, 10) != a1, "ο seed δεν αλλάζει τίποτα"
    log(f"  ντετερμινιστικό ανά seed, διαφορετικό μεταξύ seeds — OK")

    # ανακατεμένες γραμμές -> ίδια ανάθεση
    perm = rng.permutation(len(groups))
    assert assign_groups(groups[perm], 44, 10) == a1
    log("  ανεξάρτητο από τη σειρά των γραμμών — OK")

    # ισορροπία
    sa = {str(g): f for g, f in a1.items()}
    fold = fold_of_row(sa, groups)
    sizes = [int((fold == i).sum()) for i in range(10)]
    # 80 groups με μεγέθη 20-200 σε 10 folds: ~8 groups/fold, άρα η greedy
    # δεν μπορεί να κάνει θαύματα. Στο πραγματικό dataset (416 δομές, ~42 ανά
    # fold) η ισορροπία είναι πολύ καλύτερη.
    assert max(sizes) / min(sizes) < 1.35, sizes
    log(f"  ισορροπία μεγεθών {max(sizes)/min(sizes):.3f} < 1,35 — OK")

    # λείπει group -> σκάει
    try:
        fold_of_row(sa, np.append(groups, "ΝΕΟ"))
        raise AssertionError("δέχτηκε άγνωστο group")
    except ValueError as e:
        assert "ΝΕΟ" in str(e)
    log("  άγνωστο group -> ValueError — OK")

    # υποσύνολο -> τρέχει, ίδια folds
    sub = groups[groups != "G7"]
    f2 = fold_of_row(sa, sub)
    for i in range(10):
        assert set(sub[f2 == i]) == set(groups[fold == i]) - {"G7"}
    log("  υποσύνολο groups -> ΙΔΙΑ ανάθεση — OK")

    # split_masks: ξένα σύνολα, πλήρη κάλυψη
    for i in range(10):
        tr, va, te = split_masks(fold, i, 10, 1)
        assert not (tr & va).any() and not (tr & te).any() \
               and not (va & te).any()
        assert (tr | va | te).all()
        assert set(groups[tr]).isdisjoint(set(groups[te]))
    log("  split_masks: ξένα σύνολα + πλήρης κάλυψη — OK")
    try:
        split_masks(fold, 0, 3, 2)
        raise AssertionError("δέχτηκε folds < val+2")
    except ValueError:
        pass
    log("  φύλακας folds >= val_folds+2 — OK")

    # Ο παλιός έλεγχος ταυτότητας με το make_folds του 3d_kfold_v2.py
    # (μέσω ast) ΑΦΑΙΡΕΘΗΚΕ: από το refactor υπάρχει μία μόνο υλοποίηση,
    # στο drp.folds, που την εισάγουν και το CLI και το μοντέλο. Δεν
    # υπάρχουν πια δύο αντίγραφα για να αποκλίνουν.

    log("\nΟΛΑ ΤΑ SELFTEST ΠΕΡΑΣΑΝ")


# ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Γράφει την ανάθεση group -> fold για όλα τα μοντέλα.")
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--split", default="blind_drug",
                    choices=["blind_drug", "blind_cell"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--val-folds", type=int, default=1,
                    help="μόνο για την αναφορά μεγεθών· δεν γράφεται στο "
                         "αρχείο, γιατί το test fold δεν εξαρτάται από αυτό")
    ap.add_argument("--seeds", type=int, nargs="+", default=[44])
    ap.add_argument("--check", action="store_true",
                    help="μην γράψεις· έλεγξε ότι το υπάρχον αρχείο καλύπτει "
                         "το τρέχον dataset και τύπωσε τα μεγέθη")
    ap.add_argument("--force", action="store_true",
                    help="ξαναγράψε ακόμα κι αν υπάρχει. ΠΡΟΣΟΧΗ: ακυρώνει "
                         "κάθε προηγούμενο run")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return

    pairs = load_pairs(a.data)
    col = GROUP_COL[a.split]
    if col == "canon":
        add_canon(pairs)
    groups = pairs[col].to_numpy()
    log(f"dataset: {len(pairs):,} ζεύγη | {pd.Series(groups).nunique()} "
        f"{col} | split {a.split}")

    for seed in a.seeds:
        path = file_path(a.data, a.split, seed, a.folds)
        exists = os.path.exists(path)
        log(f"\n[seed {seed}] {os.path.basename(path)}")

        if a.check:
            if not exists:
                raise SystemExit(f"δεν υπάρχει: {path}")
            assign = load_assignment(path, a.folds, seed)
            extra = sorted(set(assign) - {str(g) for g in np.unique(groups)})
            if extra:
                log(f"  {len(extra)} groups του αρχείου ΛΕΙΠΟΥΝ από το "
                    f"dataset (π.χ. {extra[:3]}) — εντάξει αν αυτό το μοντέλο "
                    f"πετάει δομές")
            _report(groups, assign, a.folds, a.val_folds)
            continue

        if exists and not a.force:
            log("  υπάρχει ήδη — έλεγχος αντί για επανεγγραφή "
                "(--force για να ξαναγραφτεί)")
            assign = load_assignment(path, a.folds, seed)
            _report(groups, assign, a.folds, a.val_folds)
            continue

        assign = assign_groups(groups, seed, a.folds)
        write_assignment(path, assign, a.split, seed, a.folds)
        log(f"  γράφτηκε: {len(assign)} groups")
        _report(groups, {str(g): f for g, f in assign.items()},
                a.folds, a.val_folds)

    if not a.check:
        log("\nΒΑΛ' ΤΟ ΣΤΟ GIT — είναι η ταυτότητα του πρωτοκόλλου.")


if __name__ == "__main__":
    main()
