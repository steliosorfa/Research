"""
drp.folds — η ανάθεση group -> fold, μία φορά, για ΟΛΑ τα μοντέλα.

Η ανάθεση είναι αντικείμενο του DATASET, όχι κάποιου μοντέλου: κάθε μοντέλο
της σύγκρισης (ridge, LightGBM, ChemBERTa, GNN, 3D GeoGNN) πρέπει να δει
ακριβώς τα ίδια splits, αλλιώς οι paired συγκρίσεις δεν στέκουν.

ΓΙΑΤΙ ΔΕΝ ΑΡΚΕΙ ΝΑ ΤΟ ΞΑΝΑΫΠΟΛΟΓΙΖΕΙ ΚΑΘΕ ΜΟΝΤΕΛΟ
Η greedy ανάθεση τρέχει πάνω στα groups που επιβιώνουν. Το 3D μοντέλο πετάει
τις δομές χωρίς παραμέτρους MMFF (3 από 416), ένα 2D baseline τις κρατά όλες.
Μετρήθηκε σε synthetic test: 80 δομές, αφαίρεση ΜΙΑΣ, ίδιος seed -> το fold 0
κρατά 2/8 κοινά groups. Άρα η ανάθεση γράφεται ΜΙΑ φορά από όλες τις δομές,
και κάθε μοντέλο τη διαβάζει.

Το αρχείο folds_<split>_s<seed>_k<k>.json ΜΠΑΙΝΕΙ ΣΤΟ GIT: είναι η ταυτότητα
του πρωτοκόλλου. Το CLI που το γράφει είναι το pipeline/make_folds.py.

Χρήση από μοντέλο:
    from drp.folds import load_assignment, fold_of_row, split_masks
    assign = load_assignment("../dataset/folds_blind_drug_s44_k10.json",
                             k=10, seed=44)
    fold   = fold_of_row(assign, pairs["canon"].to_numpy())
    tr, va, te = split_masks(fold, i, k=10, v=1)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

GROUP_COL = {"blind_drug": "canon", "blind_cell": "cell_row"}


def log(m: str) -> None:
    print(m, flush=True)


# ────────────────────────────────────────────────────────────────────
# Δεδομένα
# ────────────────────────────────────────────────────────────────────
def load_pairs(data_dir: str) -> pd.DataFrame:
    """Ίδιο φιλτράρισμα με το load_dataset του μοντέλου."""
    pairs = pd.read_parquet(os.path.join(data_dir, "pairs.parquet"))
    cells = pd.read_csv(os.path.join(data_dir, "cells.csv"))
    pos = {c: i for i, c in enumerate(cells["cosmic_id"].astype(np.int64))}
    pairs = pairs[pairs["cosmic_id"].astype(np.int64).isin(pos)].copy()
    pairs["cell_row"] = (pairs["cosmic_id"].astype(np.int64).map(pos)
                         .astype(np.int64))
    return pairs.reset_index(drop=True)


def add_canon(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Canonical SMILES ανά γραμμή — Η ΜΟΝΑΔΙΚΗ υλοποίηση.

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


def canonical(smi: str) -> str:
    """Μία δομή. Ίδιος κανόνας με το add_canon."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else smi


# ────────────────────────────────────────────────────────────────────
# Η ανάθεση
# ────────────────────────────────────────────────────────────────────
def assign_groups(groups: np.ndarray, seed: int, k: int) -> Dict[Any, int]:
    """
    Greedy εξισορρόπηση μεγέθους, με σειρά επεξεργασίας που ορίζει ο seed.

    Ανακάτεμα ΜΟΝΟ: ταξινόμηση κατά μέγεθος θα έκανε την ανάθεση σχεδόν
    ανεξάρτητη από τον seed.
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
                    seed: Optional[int] = None,
                    group_col: Optional[str] = None) -> Dict[str, int]:
    """Διαβάζει το αρχείο και ελέγχει ότι ταιριάζει με ό,τι ζητήθηκε."""
    saved = json.load(open(path, encoding="utf-8"))
    if k is not None and int(saved.get("n_folds", -1)) != int(k):
        raise ValueError(f"{path}: n_folds={saved.get('n_folds')} αλλά "
                         f"ζητήθηκαν {k}")
    if seed is not None and int(saved.get("seed", -1)) != int(seed):
        raise ValueError(f"{path}: seed={saved.get('seed')} αλλά ζητήθηκε "
                         f"{seed}")
    if group_col is not None and saved.get("group_col") != group_col:
        raise ValueError(f"{path}: group_col={saved.get('group_col')} αλλά "
                         f"το τρέχον split θέλει '{group_col}'")
    return {str(g): int(f) for g, f in saved["assign"].items()}


def extra_groups(assign: Dict[str, int], groups: np.ndarray) -> list:
    """
    Groups που υπάρχουν στο αρχείο αλλά ΟΧΙ σε αυτό το run.

    Δεν είναι σφάλμα — συμβαίνει όταν ένα μοντέλο πετάει δομές (π.χ. το 3D
    τις 3 χωρίς παραμέτρους MMFF). Το test fold τους όμως βγαίνει μικρότερο,
    άρα οι μετρικές δεν είναι αυστηρά συγκρίσιμες και ο καλών ΠΡΕΠΕΙ να το
    αναφέρει. Το αντίστροφο (group που λείπει από το αρχείο) σκάει στο
    fold_of_row.
    """
    return sorted(set(assign) - {str(g) for g in np.unique(groups)})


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
