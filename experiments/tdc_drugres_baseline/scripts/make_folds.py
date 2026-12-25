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

    python make_folds.py --data ../dataset --folds 10 --seeds 44
    python make_folds.py --data ../dataset --folds 10 --seeds 44 --check
    python make_folds.py --selftest

Για χρήση από άλλα scripts:
    from make_folds import load_assignment, fold_of_row, split_masks
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

GROUP_COL = {"blind_drug": "canon", "blind_cell": "cell_row"}


def log(m: str) -> None:
    print(m, flush=True)


# ────────────────────────────────────────────────────────────────────
# Δεδομένα
# ────────────────────────────────────────────────────────────────────
def load_pairs(data_dir: str) -> pd.DataFrame:
    """Ίδιο φιλτράρισμα με το load_dataset του 3d_kfold_v2.py."""
    pairs = pd.read_parquet(os.path.join(data_dir, "pairs.parquet"))
    cells = pd.read_csv(os.path.join(data_dir, "cells.csv"))
    pos = {c: i for i, c in enumerate(cells["cosmic_id"].astype(np.int64))}
    pairs = pairs[pairs["cosmic_id"].astype(np.int64).isin(pos)].copy()
    pairs["cell_row"] = (pairs["cosmic_id"].astype(np.int64).map(pos)
                         .astype(np.int64))
    return pairs.reset_index(drop=True)


def add_canon(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Canonical SMILES ανά γραμμή — ΤΟ ΙΔΙΟ με το 3d_kfold_v2.canonical().

    Από τις 23/12 το build_dataset.py γράφει ήδη RDKit-canonical SMILES, οπότε
    αυτό είναι ταυτοτικό· μένει για να παραμένει σωστό και σε παλιότερα
    pairs.parquet.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    uniq = {}
    for s in pairs["smiles"].unique():
        m = Chem.MolFromSmiles(s)
        uniq[s] = Chem.MolToSmiles(m) if m is not None else s
    pairs["canon"] = pairs["smiles"].map(uniq)
    return pairs


# ────────────────────────────────────────────────────────────────────
# Η ανάθεση
# ────────────────────────────────────────────────────────────────────
def assign_groups(groups: np.ndarray, seed: int, k: int) -> Dict[Any, int]:
    """
    Greedy εξισορρόπηση μεγέθους, με σειρά επεξεργασίας που ορίζει ο seed.

    ΠΡΕΠΕΙ να παραμείνει bit-ταυτόσημο με το make_folds του 3d_kfold_v2.py —
    το `test_make_folds.py` το ελέγχει. Ανακάτεμα ΜΟΝΟ: ταξινόμηση κατά
    μέγεθος θα έκανε την ανάθεση σχεδόν ανεξάρτητη από τον seed.
    """
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < k:
        raise ValueError(f"{len(uniq)} groups < {k} folds")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    uniq, counts = uniq[order], counts[order]
    load = np.zeros(k, dtype=np.int64)
    assign: Dict[Any, int] = {}
    for g, c in zip(uniq, counts):
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += c
    return assign


def file_path(data_dir: str, split: str, seed: int, k: int) -> str:
    return os.path.join(data_dir, f"folds_{split}_s{seed}_k{k}.json")


def write_assignment(path: str, assign: Dict[Any, int], split: str,
                     seed: int, k: int) -> None:
    json.dump({"group_col": GROUP_COL[split], "split_type": split,
               "n_folds": k, "seed": int(seed), "n_groups": len(assign),
               "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "assign": {str(g): int(f) for g, f in assign.items()}},
              open(path, "w", encoding="utf-8"), indent=1)


def load_assignment(path: str, k: Optional[int] = None,
                    seed: Optional[int] = None) -> Dict[str, int]:
    """Διαβάζει το αρχείο και ελέγχει ότι ταιριάζει με ό,τι ζητήθηκε."""
    saved = json.load(open(path, encoding="utf-8"))
    if k is not None and int(saved.get("n_folds", -1)) != int(k):
        raise ValueError(f"{path}: n_folds={saved.get('n_folds')} αλλά "
                         f"ζητήθηκαν {k}")
    if seed is not None and int(saved.get("seed", -1)) != int(seed):
        raise ValueError(f"{path}: seed={saved.get('seed')} αλλά ζητήθηκε "
                         f"{seed}")
    return {str(g): int(f) for g, f in saved["assign"].items()}


def fold_of_row(assign: Dict[str, int], groups: np.ndarray) -> np.ndarray:
    """
    fold κάθε γραμμής. ΣΚΑΕΙ αν λείπει group — αυτό είναι το σημείο που
    προστατεύει τη σύγκριση: ένα μοντέλο που κρατά διαφορετικό σύνολο δομών
    πρέπει να σταματήσει, όχι να ξαναμοιράσει σιωπηλά.
    """
    missing = sorted({str(g) for g in np.unique(groups)} - set(assign))
    if missing:
        raise ValueError(
            f"{len(missing)} groups δεν υπάρχουν στην ανάθεση "
            f"(π.χ. {missing[:3]}). Το μοντέλο δεν τρέχει στο ίδιο σύνολο με "
            f"τη βάση αναφοράς, άρα η σύγκριση ΔΕΝ θα ήταν paired. Αν το "
            f"dataset άλλαξε, ξαναγράψε την ανάθεση και ξανάτρεξε ΟΛΑ τα "
            f"μοντέλα.")
    return np.array([assign[str(g)] for g in groups], dtype=np.int64)


def split_masks(fold: np.ndarray, i: int, k: int, v: int = 1):
    """test = fold i · val = τα επόμενα v folds · train = υπόλοιπα."""
    if k < v + 2:
        raise ValueError(f"folds={k} < val_folds+2={v + 2}")
    is_test = fold == i
    is_val = np.isin(fold, [(i + j) % k for j in range(1, v + 1)])
    return ~is_test & ~is_val, is_val, is_test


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

    # ταυτότητα με το 3d_kfold_v2.make_folds
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "3d_kfold_v2.py")
    if os.path.exists(src):
        import ast
        tree = ast.parse(open(src, encoding="utf-8").read())
        picked = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "make_folds"]
        if picked:
            ns: Dict[str, Any] = {"np": np, "pd": pd, "os": os, "json": json,
                                  "time": time, "Any": Any, "Dict": Dict,
                                  "Optional": Optional, "Config": object,
                                  "log": lambda m: None}
            mod = ast.fix_missing_locations(ast.Module(
                body=[ast.ImportFrom(module="__future__",
                                     names=[ast.alias(name="annotations",
                                                      asname=None)], level=0)]
                     + picked, type_ignores=[]))
            exec(compile(mod, "<x>", "exec"), ns)

            class _Cfg:
                split_type = "blind_drug"; n_folds = 10; val_folds = 1
                use_folds_file = False; data_dir = "."
            pairs = pd.DataFrame({"canon": groups,
                                  "cell_row": np.arange(len(groups))})
            theirs = ns["make_folds"](pairs, _Cfg(), 44, assign_path=None)
            for i in range(10):
                mine = set(groups[fold == i])
                th = set(pairs["canon"].to_numpy()[theirs[i][2]])
                assert mine == th, f"fold {i} διαφέρει από το 3d_kfold_v2"
            log("  ΤΑΥΤΟΣΗΜΟ με το make_folds του 3d_kfold_v2.py — OK")
        else:
            log("  (δεν βρέθηκε make_folds στο 3d_kfold_v2.py)")
    else:
        log("  (το 3d_kfold_v2.py δεν είναι δίπλα — ο έλεγχος ταυτότητας "
            "παραλείφθηκε)")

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
