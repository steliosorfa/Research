#!/usr/bin/env python3
"""
3d_kfold_v2.py — 3D GeoGNN σε GDSC1∪GDSC2 + CCLE, με grouped k-fold.

Αλλαγές έναντι της προηγούμενης έκδοσης:
  * νέα μορφή δεδομένων (pairs + expression χωριστά, από build_dataset.py)
  * ομαδοποίηση στο CANONICAL SMILES, όχι στο όνομα φαρμάκου
  * τέσσερις μετρικές: PCC, RMSE, R², Spearman
  * πολλαπλοί seeds με ΑΝΑΚΑΤΕΜΕΝΗ ανάθεση group -> fold
  * δείκτης dataset (GDSC1/GDSC2) ως feature, για τη μετατόπιση assay
  * η έκφραση κρατιέται ως (n_cells, top_k) και δεικτοδοτείται ανά δείγμα,
    αντί να υλοποιείται πίνακας (n_pairs, top_k)

    python 3d_kfold_v2.py --data ../dataset --folds 10 --seeds 44 42 7
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.stats import spearmanr, wilcoxon

from sklearn.model_selection import GroupKFold

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import BatchNorm, GINEConv, global_max_pool as gmp

try:
    import wandb
    _WANDB = True
except ImportError:
    _WANDB = False

# Η διάσπαση εντός/μεταξύ φαρμάκων ζει στο analyse_folds.py (καθαρές
# συναρτήσεις, μόνο numpy/pandas). Την ΕΙΣΑΓΟΥΜΕ αντί να τη γράψουμε ξανά,
# ώστε το val και το test να μετριούνται με τον ΙΔΙΟ ακριβώς κώδικα.
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from analyse_folds import correlation_split as _corr_split
    _HAVE_SPLIT = True
except Exception as _e:                              # pragma: no cover
    _HAVE_SPLIT = False
    _SPLIT_ERR = _e


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


@dataclass
class Config:
    run_tag: str = "geognn_v2"
    data_dir: str = "../dataset"

    split_type: str = "blind_drug"      # "blind_drug" | "blind_cell"
    n_folds: int = 10
    val_folds: int = 1                  # πόσα fold πάνε στο val (1 = ως τώρα)
    seeds: Tuple[int, ...] = (44, 42, 7)
    folds_to_run: Tuple[int, ...] = ()
    use_folds_file: bool = True         # πάγωσε την ανάθεση group->fold
    log_val_decomp: bool = True         # διάσπαση εντός/μεταξύ στο val, ανά epoch

    top_k_genes: int = 1000
    use_dataset_flag: bool = True

    z_dim: int = 128
    drug_hidden: int = 256
    cell_hidden: int = 512
    dropout: float = 0.2

    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 80
    patience: int = 20                  # <= 0 -> χωρίς early stopping
    min_delta: float = 1e-5
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    use_wandb: bool = True
    wandb_project: str = "drp-gdsc12"
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"

    cache_dir: str = "../cache"
    graph_cache_file: str = "geognn3d_by_smiles.pt"
    results_dir: str = "../results/kfold_v2"
    best_ckpt: str = "best_model.pt"
    best_within_ckpt: str = "best_within.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ════════════════════════════════════════════════════════════════
# Φόρτωση δεδομένων
# ════════════════════════════════════════════════════════════════
def canonical(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else smi


def load_dataset(data_dir: str):
    """pairs + expression -> (pairs_df, X_cells, genes, row2cell)."""
    p_parquet = os.path.join(data_dir, "pairs.parquet")
    p_pickle = os.path.join(data_dir, "pairs.pkl")
    if os.path.exists(p_parquet):
        pairs = pd.read_parquet(p_parquet)
    elif os.path.exists(p_pickle):
        pairs = pd.read_pickle(p_pickle)
    else:
        raise FileNotFoundError(f"Δεν βρέθηκε pairs.parquet/pkl στο {data_dir}")

    X = np.load(os.path.join(data_dir, "expression.npy")).astype(np.float32)
    cells = pd.read_csv(os.path.join(data_dir, "cells.csv"))
    genes = pd.read_csv(os.path.join(data_dir, "genes.csv"))["gene"].tolist()

    log(f"ζεύγη: {len(pairs):,} | έκφραση: {X.shape[0]:,} σειρές × "
        f"{X.shape[1]:,} γονίδια")

    # κράτα μόνο ζεύγη με διαθέσιμη έκφραση
    pos = {c: i for i, c in enumerate(cells["cosmic_id"].astype(np.int64))}
    pairs = pairs[pairs["cosmic_id"].astype(np.int64).isin(pos)].copy()
    pairs["cell_row"] = pairs["cosmic_id"].astype(np.int64).map(pos).astype(np.int64)

    # ΟΜΑΔΟΠΟΙΗΣΗ ΣΤΗ ΔΟΜΗ: δύο ονόματα με ίδιο SMILES είναι ένα φάρμακο
    log("κανονικοποίηση SMILES...")
    uniq = {s: canonical(s) for s in pairs["smiles"].unique()}
    pairs["canon"] = pairs["smiles"].map(uniq)

    n_name = pairs["drug_name"].nunique()
    n_struct = pairs["canon"].nunique()
    if n_struct < n_name:
        log(f"ΠΡΟΣΟΧΗ: {n_name} ονόματα -> {n_struct} μοναδικές δομές· "
            f"το split γίνεται στη δομή")

    pairs = pairs.reset_index(drop=True)
    log(f"τελικά: {len(pairs):,} ζεύγη | {n_struct} δομές | "
        f"{pairs.cell_row.nunique()} σειρές")
    return pairs, X, genes


def smiles_to_graph_3d(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        m = Chem.AddHs(mol)
        AllChem.EmbedMultipleConfs(m, numConfs=10)
        res = AllChem.MMFFOptimizeMoleculeConfs(m)
        best = int(np.argmin([x[1] for x in res]))
        m = Chem.RemoveHs(m)
        conf = m.GetConformer(id=best)
        pos = np.array([list(conf.GetAtomPosition(i))
                        for i in range(m.GetNumAtoms())], dtype=np.float32)
    except Exception:
        # ΠΡΙΝ: fallback σε Compute2DCoords, δηλαδή z = 0 για όλα τα άτομα —
        # ένα ΕΠΙΠΕΔΟ μόριο παραδιδόταν στο μοντέλο σαν κανονικό conformer,
        # σιωπηλά. Μετρήθηκε 22/12: 11 από τις 416 δομές (2,6%) έπεφταν εδώ —
        # 1 αποτυχία embedding (Bleomycin, 96 άτομα) και 10 χωρίς παραμέτρους
        # MMFF (Bortezomib λόγω βορίου, Cisplatin, Oxaliplatin και άλλα
        # σύμπλοκα/άλατα). Για εργασία με θέμα τη 3D γεωμετρία, επίπεδες
        # συντεταγμένες είναι χειρότερες από καθόλου: τώρα επιστρέφουμε None
        # και το μόριο πέφτει στο φίλτρο «bad» του main, καταγεγραμμένο.
        return None, None

    feats = [[float(a.GetAtomicNum()), float(a.GetDegree()),
              float(a.GetFormalCharge()), float(a.GetNumRadicalElectrons()),
              float(int(a.GetHybridization())), float(a.GetIsAromatic()),
              float(a.GetTotalNumHs()), float(a.IsInRing()), a.GetMass()]
             for a in m.GetAtoms()]
    x_atom = torch.tensor(feats, dtype=torch.float32)

    edges, eattr = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bl = float(np.linalg.norm(pos[i] - pos[j]))
        bt = str(b.GetBondType())
        f = [float(b.GetIsAromatic()), float(b.GetIsConjugated()),
             float(bt == "SINGLE"), float(bt == "DOUBLE"),
             float(bt == "AROMATIC"), bl]
        edges += [[i, j], [j, i]]
        eattr += [f, f]
    if not edges:
        return None, None

    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    ea = torch.tensor(eattr, dtype=torch.float32)

    def ang(v1, v2):
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.arccos(np.clip(np.dot(v1 / (n1 + 1e-5),
                                              v2 / (n2 + 1e-5)), -1.0, 1.0)))

    ep = ei.t().numpy()
    sup, angles = [], []
    for bi, (s, d) in enumerate(ep):
        for nb in np.where(ep[:, 1] == s)[0]:
            if nb == bi:
                continue
            ns, nd = ep[nb]
            sup.append([int(nb), int(bi)])
            angles.append(ang(pos[s] - pos[d], pos[ns] - pos[nd]))
    if not sup:
        return None, None

    return (Data(x=x_atom, edge_index=ei, edge_attr=ea),
            Data(x=ea,
                 edge_index=torch.tensor(sup, dtype=torch.long).t().contiguous(),
                 edge_attr=torch.tensor(angles, dtype=torch.float32).unsqueeze(1)))


def build_graph_cache(cfg: Config, smiles: List[str]) -> Dict[str, tuple]:
    """Ένα 3D γράφημα ανά ΜΟΝΑΔΙΚΟ canonical SMILES (όχι ανά γραμμή)."""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    path = os.path.join(cfg.cache_dir, cfg.graph_cache_file)
    cache: Dict[str, tuple] = {}
    if os.path.exists(path):
        cache = torch.load(path, map_location="cpu", weights_only=False)
        log(f"cache γράφων: {len(cache)} μόρια")

    todo = [s for s in smiles if s not in cache]
    if todo:
        log(f"παραγωγή conformers για {len(todo)} μόρια...")
        for i, s in enumerate(todo, 1):
            cache[s] = smiles_to_graph_3d(s)
            if i % 25 == 0 or i == len(todo):
                fail = sum(1 for v in cache.values() if v[0] is None)
                log(f"  {i}/{len(todo)} | αποτυχίες: {fail}")
                torch.save(cache, path)
        torch.save(cache, path)
    return cache

# ════════════════════════════════════════════════════════════════
# Μετρικές
# ════════════════════════════════════════════════════════════════
def all_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """PCC, SPM, RMSE, R² (residual) — ό,τι αναφέρει και το DTLCDR."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(true, dtype=np.float64).ravel()
    out = {
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae":  float(np.mean(np.abs(p - t))),
    }
    out["pcc"] = (float(np.corrcoef(p, t)[0, 1])
                  if p.std() > 1e-12 and t.std() > 1e-12 else float("nan"))
    if p.std() > 1e-12 and t.std() > 1e-12:
        try:
            out["spm"] = float(spearmanr(p, t).statistic)
        except Exception:
            out["spm"] = float("nan")
    else:
        out["spm"] = float("nan")
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    out["r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return out

# ════════════════════════════════════════════════════════════════
# Grouped k-fold με ανακατεμένη ανάθεση ανά seed
# ════════════════════════════════════════════════════════════════
def folds_file_path(cfg: Config, seed: int) -> Optional[str]:
    """
    Πού ζει η ανάθεση group -> fold. Μπαίνει δίπλα στο dataset, γιατί
    ανήκει στο dataset και όχι σε κάποιο run: κάθε μοντέλο που συγκρίνεται
    πρέπει να διαβάσει ΤΟ ΙΔΙΟ αρχείο.
    """
    if not cfg.use_folds_file:
        return None
    return os.path.join(cfg.data_dir,
                        f"folds_{cfg.split_type}_s{seed}_k{cfg.n_folds}.json")


def make_folds(pairs: pd.DataFrame, cfg: Config, seed: int,
               assign_path: Optional[str] = None):
    """
    Το GroupKFold είναι ντετερμινιστικό. Για να σημαίνει κάτι ο seed,
    ανακατεύουμε ΕΜΕΙΣ ποια group πάει σε ποιο fold, διατηρώντας ισορροπία
    μεγεθών: τα group ταξινομούνται κατά μέγεθος και μοιράζονται greedy
    στο μικρότερο fold, αφού πρώτα ανακατευτούν τα ισοπαλία.

    fold i: test = κομμάτι i, val = τα v επόμενα κομμάτια (i+1 .. i+v) mod k,
    train = τα υπόλοιπα. Κάθε group εμφανίζεται ακριβώς μία φορά στο test.

    Με v = cfg.val_folds > 1 το validation set μεγαλώνει, κάτι που έχει σημασία
    σε blind_drug: το ενεργό μέγεθος δείγματος είναι ο αριθμός των ΦΑΡΜΑΚΩΝ στο
    val, όχι ο αριθμός των ζευγών, και με ~41 φάρμακα η καμπύλη val είναι
    θορυβώδης. Χρειάζεται k >= v + 2, αλλιώς δεν μένει train set.
    """
    col = "canon" if cfg.split_type == "blind_drug" else "cell_row"
    groups = pairs[col].to_numpy()
    uniq, counts = np.unique(groups, return_counts=True)

    k = cfg.n_folds
    v = int(cfg.val_folds)
    if v < 1:
        raise ValueError(f"val_folds={v}: χρειάζεται τουλάχιστον 1")
    if k < v + 2:
        raise ValueError(
            f"n_folds={k} με val_folds={v}: το σχήμα test=1 fold / val={v} folds "
            f"/ train=υπόλοιπα χρειάζεται τουλάχιστον {v + 2} folds, αλλιώς δεν "
            f"μένει train set.\nΓια γρήγορη δοκιμή: --folds 10 --only-folds 0")
    if len(uniq) < k:
        raise ValueError(f"{len(uniq)} groups < {k} folds")

    # ── ΠΑΓΩΜΕΝΗ ΑΝΑΘΕΣΗ ──────────────────────────────────────────────
    # Η ανάθεση group -> fold εξαρτάται από ΤΟ ΣΥΝΟΛΟ των groups: αν ένα
    # μοντέλο κρατήσει διαφορετικό σύνολο δομών (π.χ. χωρίς το φιλτράρισμα
    # των μορίων που αποτυγχάνουν στο conformer), το greedy ξαναμοιράζει
    # και οι συγκρίσεις ΠΑΥΟΥΝ να είναι paired — σιωπηλά. Γι' αυτό η
    # ανάθεση γράφεται μία φορά σε αρχείο και μετά διαβάζεται. Αν λείπει
    # έστω ένα group, σκάμε αντί να ξαναμοιράσουμε.
    assign: Dict[Any, int] = {}
    loaded_from = None

    if assign_path and os.path.exists(assign_path):
        saved = json.load(open(assign_path, encoding="utf-8"))
        if saved.get("group_col") != col:
            raise ValueError(f"{assign_path}: group_col={saved.get('group_col')} "
                             f"αλλά το τρέχον split θέλει '{col}'")
        if int(saved.get("n_folds", -1)) != k:
            raise ValueError(f"{assign_path}: n_folds={saved.get('n_folds')} "
                             f"αλλά ζητήθηκαν {k}")
        if int(saved.get("seed", -1)) != int(seed):
            raise ValueError(f"{assign_path}: seed={saved.get('seed')} "
                             f"αλλά ζητήθηκε {seed}")

        sav = saved["assign"]
        missing = sorted({str(g) for g in uniq} - set(sav))
        if missing:
            raise ValueError(
                f"{len(missing)} groups δεν υπάρχουν στο "
                f"{os.path.basename(assign_path)} — αυτό το run δεν τρέχει "
                f"στο ίδιο σύνολο {col} με τη βάση αναφοράς, άρα η σύγκριση "
                f"ΔΕΝ θα ήταν paired.\nΠαραδείγματα: {missing[:3]}\n"
                f"Αν το dataset όντως άλλαξε, σβήσε το αρχείο για να "
                f"ξαναφτιαχτεί η ανάθεση — και ξανάτρεξε ΟΛΑ τα μοντέλα.")

        extra = sorted(set(sav) - {str(g) for g in uniq})
        if extra:
            log(f"ΠΡΟΣΟΧΗ: {len(extra)} groups του αρχείου λείπουν από αυτό το "
                f"run (π.χ. {extra[:3]}) — το test fold τους θα είναι μικρότερο. "
                f"Οι μετρικές δεν είναι αυστηρά συγκρίσιμες.")

        assign = {g: int(sav[str(g)]) for g in uniq}
        loaded_from = assign_path

    elif assign_path:
        # Αυτό το script ΔΕΝ γράφει πια ανάθεση. Η ανάθεση είναι αντικείμενο
        # του dataset, όχι του μοντέλου, και πρέπει να υπάρχει ΜΙΑ πηγή: το
        # `make_folds.py`. Αν γραφόταν κι από εδώ, το αρχείο θα κουβαλούσε
        # μόνο τις δομές ΑΥΤΟΥ του μοντέλου (413 με 3D γράφο αντί για 416),
        # και κάθε άλλο μοντέλο θα έσκαγε με «λείπουν groups».
        raise SystemExit(
            f"Δεν υπάρχει {assign_path}.\n"
            f"Γράψε πρώτα την ανάθεση folds, από ΟΛΕΣ τις δομές του dataset:\n"
            f"    python make_folds.py --data {cfg.data_dir} "
            f"--split {cfg.split_type} --folds {k} --seeds {seed}\n"
            f"και βάλε το αρχείο στο git. Για απομονωμένη δοκιμή χωρίς "
            f"παγωμένα folds: --no-folds-file.")

    else:
        # Μόνο με --no-folds-file: τοπική ανάθεση, ΔΕΝ γράφεται πουθενά.
        # Ταυτόσημη με το assign_groups του make_folds.py (το ελέγχει το
        # selftest εκεί). Ανακάτεμα ΜΟΝΟ: ταξινόμηση κατά μέγεθος θα έκανε
        # την ανάθεση σχεδόν ανεξάρτητη από τον seed.
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(uniq))
        uniq_s, counts_s = uniq[order], counts[order]

        load = np.zeros(k, dtype=np.int64)
        for g, c in zip(uniq_s, counts_s):
            f = int(np.argmin(load))
            assign[g] = f
            load[f] += c
        log("ΠΡΟΣΟΧΗ: --no-folds-file — τοπική ανάθεση folds, ΜΗ "
            "συγκρίσιμη με άλλα μοντέλα.")

    fold_of_row = np.array([assign[g] for g in groups])
    idx = np.arange(len(pairs))

    folds = []
    for i in range(k):
        val_parts = [(i + j) % k for j in range(1, v + 1)]
        is_test = fold_of_row == i
        is_val = np.isin(fold_of_row, val_parts)

        test_idx = idx[is_test]
        val_idx = idx[is_val]
        train_idx = idx[~is_test & ~is_val]

        g_tr, g_va, g_te = (set(groups[train_idx]), set(groups[val_idx]),
                            set(groups[test_idx]))
        assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te)
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(pairs)
        if not (len(train_idx) and len(val_idx) and len(test_idx)):
            raise ValueError(
                f"fold {i}: κενό σύνολο (train={len(train_idx)}, "
                f"val={len(val_idx)}, test={len(test_idx)})")

        folds.append((train_idx, val_idx, test_idx, {
            "fold": i, "seed": seed, "group_col": col,
            "n_train": len(train_idx), "n_val": len(val_idx),
            "n_test": len(test_idx),
            "n_train_groups": len(g_tr), "n_val_groups": len(g_va),
            "n_test_groups": len(g_te),
        }))

    seen = [g for _, _, te, _ in folds for g in set(groups[te])]
    assert len(seen) == len(set(seen)) == len(uniq)
    log(f"[seed {seed}] {k} folds σε {len(uniq)} {col} (val={v} folds) — "
        f"test ανά fold: {[f[3]['n_test_groups'] for f in folds]}"
        + (f" | ανάθεση από {os.path.basename(loaded_from)}"
           if loaded_from else " | ΝΕΑ ανάθεση"))
    return folds


def standardise_cells(X: np.ndarray, cell_row: np.ndarray,
                      train_idx: np.ndarray, top_k: int):
    """
    Επιλογή top-k γονιδίων και z-scoring, με στατιστικά ΑΝΑ ΓΡΑΜΜΗ του train
    (όχι ανά μοναδικό κύτταρο) — σταθμισμένα με τη συχνότητα εμφάνισης.
    Επιστρέφει μικρό πίνακα (n_cells, top_k).
    """
    w = np.bincount(cell_row[train_idx], minlength=X.shape[0]).astype(np.float64)
    tot = w.sum()
    if tot == 0:
        raise ValueError("κανένα train δείγμα")

    mean = (w[:, None] * X).sum(0) / tot
    var = (w[:, None] * (X - mean) ** 2).sum(0) / tot
    top = np.sort(np.argsort(var)[-top_k:])

    Xs = X[:, top]
    m = mean[top]
    s = np.sqrt(np.maximum(var[top], 1e-12))
    s[s < 1e-8] = 1.0
    return ((Xs - m) / s).astype(np.float32), top

# ════════════════════════════════════════════════════════════════
# Dataset & μοντέλο
# ════════════════════════════════════════════════════════════════
class PairDataset(Dataset):
    """Κρατά ΔΕΙΚΤΕΣ στον μικρό πίνακα κυττάρων, όχι αντίγραφα."""

    def __init__(self, idx, graphs, canon, cell_small, cell_row, extra, y):
        self.idx = np.asarray(idx)
        self.graphs = graphs
        self.canon = canon
        self.cell_small = cell_small
        self.cell_row = cell_row
        self.extra = extra               # (n_pairs, n_extra) ή None
        self.y = y

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        a, b = self.graphs[self.canon[r]]
        c = torch.from_numpy(self.cell_small[self.cell_row[r]])
        if self.extra is not None:
            c = torch.cat([c, torch.from_numpy(self.extra[r])])
        return a, b, c, torch.tensor(self.y[r], dtype=torch.float32).view(1)


class DrugGeoEncoder(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden, z_dim, dropout):
        super().__init__()
        self.atom_proj = nn.Linear(atom_dim, hidden)
        self.edge_proj_a = nn.Linear(bond_dim, hidden)
        mk = lambda: GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                            nn.Linear(hidden, hidden)))
        self.gin1, self.gin2 = mk(), mk()
        self.bn1, self.bn2 = BatchNorm(hidden), BatchNorm(hidden)
        self.bond_node_proj = nn.Linear(bond_dim, hidden)
        self.edge_proj_b = nn.Linear(1, hidden)
        self.gin_b1, self.gin_b2 = mk(), mk()
        self.bn_b, self.bn_b2 = BatchNorm(hidden), BatchNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden * 2, z_dim)

    def forward(self, ag, bg):
        xa = self.atom_proj(ag.x)
        ea = self.edge_proj_a(ag.edge_attr)
        xa = self.dropout(F.relu(self.bn1(self.gin1(xa, ag.edge_index, ea))))
        xa = self.dropout(F.relu(self.bn2(self.gin2(xa, ag.edge_index, ea))))
        ha = gmp(xa, ag.batch)
        xb = self.bond_node_proj(bg.x)
        eb = self.edge_proj_b(bg.edge_attr)
        xb = self.dropout(F.relu(self.bn_b(self.gin_b1(xb, bg.edge_index, eb))))
        xb = self.dropout(F.relu(self.bn_b2(self.gin_b2(xb, bg.edge_index, eb))))
        hb = gmp(xb, bg.batch)
        return F.relu(self.out_proj(torch.cat([ha, hb], dim=1)))


class MLP(nn.Module):
    def __init__(self, din, hidden, dout, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, dout))

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, cell_in: int, cfg: Config):
        super().__init__()
        self.drug = DrugGeoEncoder(9, 6, cfg.drug_hidden, cfg.z_dim, cfg.dropout)
        self.cell = MLP(cell_in, cfg.cell_hidden, cfg.z_dim, cfg.dropout)
        self.head = nn.Sequential(
            nn.Linear(cfg.z_dim * 2, cfg.z_dim), nn.BatchNorm1d(cfg.z_dim),
            nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.z_dim, cfg.z_dim // 2),
            nn.BatchNorm1d(cfg.z_dim // 2), nn.ReLU(),
            nn.Linear(cfg.z_dim // 2, 1))

    def forward(self, ag, bg, xc):
        return self.head(torch.cat([self.drug(ag, bg), self.cell(xc)], dim=1))

# ════════════════════════════════════════════════════════════════
# Εκπαίδευση / αξιολόγηση
# ════════════════════════════════════════════════════════════════
def train_epoch(model, loader, opt, loss_fn, device) -> float:
    model.train()
    tot, n = 0.0, 0
    for ag, bg, xc, y in loader:
        ag, bg, xc, y = ag.to(device), bg.to(device), xc.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(ag, bg, xc), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += loss.item() * y.size(0)
        n += y.size(0)
    return tot / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    tot, n, P, T = 0.0, 0, [], []
    for ag, bg, xc, y in loader:
        ag, bg, xc, y = ag.to(device), bg.to(device), xc.to(device), y.to(device)
        yh = model(ag, bg, xc)
        tot += loss_fn(yh, y).item() * y.size(0)
        n += y.size(0)
        P.append(yh.cpu().numpy())
        T.append(y.cpu().numpy())
    pred = np.concatenate(P).ravel()
    true = np.concatenate(T).ravel()
    return tot / max(n, 1), all_metrics(pred, true), pred, true


def run_fold(fold_i, seed, tr, va, te, info, pairs, graphs,
             X, extra, y, cfg, base_dir, device, group):
    fdir = os.path.join(base_dir, f"s{seed}_f{fold_i:02d}")
    os.makedirs(fdir, exist_ok=True)
    seed_everything(seed)

    log(f"── seed {seed} fold {fold_i+1}/{cfg.n_folds} | "
        f"train {info['n_train']:,} ({info['n_train_groups']}) "
        f"val {info['n_val']:,} ({info['n_val_groups']}) "
        f"test {info['n_test']:,} ({info['n_test_groups']})")

    cell_small, _ = standardise_cells(X, pairs["cell_row"].to_numpy(),
                                      tr, cfg.top_k_genes)
    canon = pairs["canon"].to_numpy()
    crow = pairs["cell_row"].to_numpy()

    def mk(idx, shuf):
        ds = PairDataset(idx, graphs, canon, cell_small, crow, extra, y)
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuf,
                          num_workers=cfg.num_workers)

    tl, vl, sl = mk(tr, True), mk(va, False), mk(te, False)

    cell_in = cell_small.shape[1] + (extra.shape[1] if extra is not None else 0)
    model = Predictor(cell_in, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5,
                                                     patience=3)
    loss_fn = nn.MSELoss()

    wb = None
    if cfg.use_wandb and _WANDB:
        wb = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity,
                        group=group, job_type="fold",
                        name=f"{group}_s{seed}_f{fold_i:02d}",
                        mode=cfg.wandb_mode, dir=fdir, reinit=True,
                        config={**cfg.__dict__, **info},
                        tags=[cfg.split_type, f"seed{seed}", f"fold{fold_i:02d}"])

    best, best_ep, pat, hist = float("inf"), -1, 0, []
    ckpt = os.path.join(fdir, cfg.best_ckpt)

    # ── ΔΕΥΤΕΡΟ ΚΡΙΤΗΡΙΟ ΕΠΙΛΟΓΗΣ CHECKPOINT ──────────────────────────
    # Το val RMSE είναι, σε blind_drug, κατά ~3/4 μέτρο του πόσο καλά
    # μαντεύτηκε η ΔΡΑΣΤΙΚΟΤΗΤΑ άγνωστων φαρμάκων (frac_from_drug_offset
    # ~0,77 στο test). Άρα το epoch που ελαχιστοποιεί το val RMSE δεν έχει
    # κανένα λόγο να είναι και το epoch που μεγιστοποιεί την κατάταξη
    # κυττάρων — που είναι ακριβώς η μετρική στην οποία κρίνονται τα
    # cell-side ablations. Κρατάμε ΚΑΙ ΤΑ ΔΥΟ checkpoints και αναφέρουμε
    # test μετρικές και στα δύο· έτσι το ερώτημα απαντιέται με μέτρηση
    # αντί να αποφασιστεί εκ των προτέρων.
    val_drug = pairs["canon"].to_numpy()[np.asarray(va)]
    do_split = cfg.log_val_decomp and _HAVE_SPLIT
    if cfg.log_val_decomp and not _HAVE_SPLIT:
        log(f"   ΠΡΟΣΟΧΗ: δεν φορτώθηκε το analyse_folds ({_SPLIT_ERR}) — "
            f"χωρίς διάσπαση val")
    ckpt_w = os.path.join(fdir, cfg.best_within_ckpt)
    best_w, best_w_ep = -float("inf"), -1

    for ep in range(1, cfg.epochs + 1):
        trl = train_epoch(model, tl, opt, loss_fn, device)
        vl_loss, vm, vpred, vtrue = evaluate(model, vl, loss_fn, device)
        sch.step(vl_loss)

        vsplit: Dict[str, float] = {}
        if do_split:
            vsplit = _corr_split(vpred, vtrue, val_drug)

        print(f"   ep {ep:02d} | train {trl:.4f} | val {vl_loss:.4f} "
              f"| RMSE {vm['rmse']:.4f} | PCC {vm['pcc']:.4f}"
              + (f" | within {vsplit['pcc_within_drug_mean']:.4f}"
                 f" | across {vsplit['pcc_across_drugs']:.4f}"
                 if vsplit else ""), flush=True)
        hist.append({"epoch": ep, "train_loss": trl, "val_loss": vl_loss,
                     **{f"val_{k}": v for k, v in vm.items()},
                     **{f"val_{k}": v for k, v in vsplit.items()},
                     "lr": opt.param_groups[0]["lr"]})

        improved = vm["rmse"] < best - cfg.min_delta
        if improved:
            best, best_ep, pat = vm["rmse"], ep, 0
            torch.save({"model_state": model.state_dict()}, ckpt)
        else:
            pat += 1

        if vsplit:
            w = vsplit["pcc_within_drug_mean"]
            if np.isfinite(w) and w > best_w + cfg.min_delta:
                best_w, best_w_ep = float(w), ep
                torch.save({"model_state": model.state_dict()}, ckpt_w)

        if wb:
            wb.log({"epoch": ep, "train/loss": trl, "val/loss": vl_loss,
                    **{f"val/{k}": v for k, v in vm.items()},
                    **{f"val/{k}": v for k, v in vsplit.items()},
                    "patience": pat}, step=ep)
        if cfg.patience > 0 and not improved and pat >= cfg.patience:
            print(f"   early stop @ {ep}")
            break

    with open(os.path.join(fdir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)

    # ── ΔΙΑΓΝΩΣΤΙΚΟ: test με τα βάρη του ΤΕΛΕΥΤΑΙΟΥ epoch, πριν φορτωθεί το
    # checkpoint. Η σύγκριση final vs best απαντά αν το early stopping βοηθά
    # ή βλάπτει: αν το final RMSE είναι σταθερά καλύτερο, το val set είναι
    # πολύ μικρό για να διαλέγει epoch και το patience κόβει πρόωρα.
    _, fm, _, _ = evaluate(model, sl, loss_fn, device)
    log(f"   final (ep {len(hist)}) RMSE {fm['rmse']:.4f} | PCC {fm['pcc']:.4f}")

    model.load_state_dict(torch.load(ckpt, map_location=device,
                                     weights_only=False)["model_state"])
    _, tm, pred, true = evaluate(model, sl, loss_fn, device)
    np.save(os.path.join(fdir, "test_pred.npy"), pred)
    np.save(os.path.join(fdir, "test_true.npy"), true)
    # δείκτες γραμμών του pairs για το test — επιτρέπουν ανάλυση ανά φάρμακο /
    # ανά κύτταρο χωρίς νέο inference. Η σειρά ταυτίζεται με pred/true, γιατί
    # ο test DataLoader τρέχει με shuffle=False.
    np.save(os.path.join(fdir, "test_idx.npy"), np.asarray(te))

    log(f"   TEST  PCC {tm['pcc']:.4f} | SPM {tm['spm']:.4f} | "
        f"RMSE {tm['rmse']:.4f} | R² {tm['r2']:.4f}")

    # ── test και στο checkpoint που επιλέχθηκε με val within-drug PCC ──
    wm: Dict[str, float] = {}
    if best_w_ep > 0 and os.path.exists(ckpt_w):
        if best_w_ep == best_ep:
            wm = dict(tm)        # ίδιο checkpoint, μην ξαναϋπολογίζεις
        else:
            model.load_state_dict(torch.load(ckpt_w, map_location=device,
                                             weights_only=False)["model_state"])
            _, wm, wpred, wtrue = evaluate(model, sl, loss_fn, device)
            np.save(os.path.join(fdir, "test_pred_within.npy"), wpred)
            np.save(os.path.join(fdir, "test_true_within.npy"), wtrue)
        log(f"   TEST@within (ep {best_w_ep}, val within {best_w:.4f}) "
            f"PCC {wm['pcc']:.4f} | RMSE {wm['rmse']:.4f} | R² {wm['r2']:.4f}")

    res = {**info, "best_epoch": best_ep, "n_epochs": len(hist),
           "best_val_rmse": float(best),
           "best_within_epoch": best_w_ep,
           "best_val_within_drug": (float(best_w) if np.isfinite(best_w)
                                    else float("nan")),
           "early_stopped": bool(cfg.patience > 0 and len(hist) < cfg.epochs),
           **{f"test_{k}": v for k, v in tm.items()},
           **{f"within_{k}": v for k, v in wm.items()},
           **{f"final_{k}": v for k, v in fm.items()}}
    json.dump(res, open(os.path.join(fdir, "metrics.json"), "w"), indent=2)

    if wb:
        wb.summary.update({f"test/{k}": v for k, v in tm.items()})
        wb.summary.update({"best/epoch": best_ep})
        wb.finish()

    del cell_small, model, tl, vl, sl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res

# ════════════════════════════════════════════════════════════════
# Συγκεντρωτικά
# ════════════════════════════════════════════════════════════════
METRIC_KEYS = ["test_pcc", "test_spm", "test_rmse", "test_r2", "test_mae",
               "final_pcc", "final_spm", "final_rmse", "final_r2", "final_mae",
               # test μετρικές στο checkpoint που διάλεξε το val within-drug PCC
               "within_pcc", "within_spm", "within_rmse", "within_r2",
               "within_mae", "best_within_epoch", "best_val_within_drug"]


def checkpoint_report(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Παίζει ρόλο ΠΟΙΟ κριτήριο διαλέγει το checkpoint;

    Σύγκριση κατά ζεύγη (ανά fold) του checkpoint που επιλέχθηκε με val RMSE
    έναντι εκείνου που επιλέχθηκε με val within-drug PCC. Αν τα epochs
    συμπίπτουν σχεδόν πάντα, το ζήτημα δεν υπάρχει και αρκεί το RMSE. Αν
    αποκλίνουν, τότε τα cell-side ablations πρέπει να κρίνονται στο δεύτερο.
    """
    need = {"best_epoch", "best_within_epoch", "test_pcc", "within_pcc"}
    if not need.issubset(df.columns):
        return {}
    e1 = df["best_epoch"].to_numpy(dtype=float)
    e2 = df["best_within_epoch"].to_numpy(dtype=float)
    ok = ~(np.isnan(e1) | np.isnan(e2)) & (e2 > 0)
    if ok.sum() < 3:
        return {}
    e1, e2 = e1[ok], e2[ok]
    rep: Dict[str, Any] = {
        "n_runs": int(ok.sum()),
        "n_same_epoch": int((e1 == e2).sum()),
        "mean_abs_epoch_gap": float(np.abs(e2 - e1).mean()),
        "median_epoch_gap": float(np.median(e2 - e1)),
    }
    for m in ("pcc", "rmse", "r2"):
        a = df[f"test_{m}"].to_numpy(dtype=float)[ok]
        b = df[f"within_{m}"].to_numpy(dtype=float)[ok]
        good = ~(np.isnan(a) | np.isnan(b))
        if good.sum() < 3:
            continue
        d = b[good] - a[good]
        rep[f"{m}_at_rmse_ckpt"] = float(a[good].mean())
        rep[f"{m}_at_within_ckpt"] = float(b[good].mean())
        rep[f"{m}_mean_diff"] = float(d.mean())
        if good.sum() >= 6 and np.any(d != 0):
            try:
                rep[f"{m}_wilcoxon_p"] = float(wilcoxon(b[good], a[good]).pvalue)
            except Exception:
                pass
    return rep


def early_stop_report(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Σύγκριση των test μετρικών στα βάρη του best_epoch έναντι του τελευταίου
    epoch, κατά ζεύγη ανά run. Αρνητική διαφορά σημαίνει ότι το τελευταίο epoch
    είναι καλύτερο, δηλαδή ότι το early stopping έκοψε πρόωρα.
    """
    if "final_rmse" not in df or "test_rmse" not in df:
        return {}
    b = df["test_rmse"].to_numpy(dtype=float)     # βάρη best_epoch
    f = df["final_rmse"].to_numpy(dtype=float)    # βάρη τελευταίου epoch
    ok = ~(np.isnan(b) | np.isnan(f))
    b, f = b[ok], f[ok]
    if len(b) < 3:
        return {}

    d = f - b
    n_better = int((d < 0).sum())
    rep: Dict[str, Any] = {
        "n_runs": int(len(b)),
        "rmse_at_best": float(b.mean()),
        "rmse_at_final": float(f.mean()),
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "n_final_better": n_better,
        "wilcoxon_p": None,
    }
    if len(b) >= 6 and np.any(d != 0):
        try:
            rep["wilcoxon_p"] = float(wilcoxon(f, b).pvalue)
        except Exception:
            pass

    frac = n_better / len(b)
    if d.mean() < 0 and frac > 0.6:
        rep["verdict"] = "premature"
    elif d.mean() > 0 and frac < 0.4:
        rep["verdict"] = "helps"
    else:
        rep["verdict"] = "unclear"
    return rep


def summarise(results: List[dict], cfg: Config, base_dir: str, group: str):
    df = pd.DataFrame(results)
    agg: Dict[str, float] = {}
    for k in METRIC_KEYS:
        if k not in df:
            continue
        v = df[k].to_numpy(dtype=float)
        v = v[~np.isnan(v)]
        if not len(v):
            continue
        agg[f"{k}_mean"] = float(v.mean())
        agg[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        agg[f"{k}_min"] = float(v.min())
        agg[f"{k}_max"] = float(v.max())

    # διασπορά μεταξύ folds έναντι διασποράς μεταξύ seeds
    var = {}
    if "seed" in df and df.seed.nunique() > 1:
        for k in ("test_pcc", "test_rmse"):
            per_seed = df.groupby("seed")[k].mean()
            per_fold = df.groupby("fold")[k].mean()
            var[f"{k}_sd_between_seeds"] = float(per_seed.std(ddof=1))
            var[f"{k}_sd_between_folds"] = float(per_fold.std(ddof=1))

    es = early_stop_report(df)
    ck = checkpoint_report(df)

    out = {"group": group, "split_type": cfg.split_type,
           "n_folds": cfg.n_folds, "val_folds": cfg.val_folds,
           "patience": cfg.patience,
           "seeds": list(cfg.seeds),
           "top_k_genes": cfg.top_k_genes, "n_runs": len(results),
           "aggregate": agg, "variance_decomposition": var,
           "early_stopping": es,
           "checkpoint_criterion": ck,
           "per_run": results}
    json.dump(out, open(os.path.join(base_dir, "summary.json"), "w"), indent=2)
    df.to_csv(os.path.join(base_dir, "per_run.csv"), index=False)

    print("\n" + "=" * 74)
    print(f"ΣΥΓΚΕΝΤΡΩΤΙΚΑ — {len(results)} runs "
          f"({cfg.n_folds} folds × {len(cfg.seeds)} seeds) — {cfg.split_type}")
    print("=" * 74)
    print(f"{'seed':>5} {'fold':>5} {'PCC':>8} {'SPM':>8} {'RMSE':>8} "
          f"{'R²':>8} {'ep':>4}")
    for r in results:
        print(f"{r.get('seed',''):>5} {r['fold']:>5} {r['test_pcc']:>8.4f} "
              f"{r['test_spm']:>8.4f} {r['test_rmse']:>8.4f} "
              f"{r['test_r2']:>8.4f} {r['best_epoch']:>4}")
    print("-" * 74)
    for k, lbl in (("test_pcc", "PCC"), ("test_spm", "SPM"),
                   ("test_rmse", "RMSE"), ("test_r2", "R²")):
        if f"{k}_mean" in agg:
            print(f"  {lbl:>5}: {agg[f'{k}_mean']:.4f} ± {agg[f'{k}_std']:.4f}"
                  f"   [{agg[f'{k}_min']:.4f}, {agg[f'{k}_max']:.4f}]")
    if var:
        print("\n  ανάλυση διασποράς:")
        for k, v in var.items():
            print(f"    {k:34s} {v:.4f}")

    if ck:
        print("\n  κριτήριο checkpoint — val RMSE έναντι val within-drug PCC:")
        print(f"    ίδιο epoch σε {ck['n_same_epoch']}/{ck['n_runs']} runs "
              f"| μέση |απόσταση| {ck['mean_abs_epoch_gap']:.1f} epochs")
        for m, lbl in (("pcc", "PCC"), ("rmse", "RMSE"), ("r2", "R²")):
            if f"{m}_mean_diff" in ck:
                p = ck.get(f"{m}_wilcoxon_p")
                print(f"    {lbl:>5}  @RMSE {ck[f'{m}_at_rmse_ckpt']:.4f} "
                      f"-> @within {ck[f'{m}_at_within_ckpt']:.4f} "
                      f"({ck[f'{m}_mean_diff']:+.4f}"
                      + (f", p={p:.4f})" if p is not None else ")"))

    if es:
        print("\n  early stopping — best_epoch έναντι τελευταίου epoch:")
        print(f"    RMSE στο best_epoch   {es['rmse_at_best']:.4f}")
        print(f"    RMSE στο τελευταίο    {es['rmse_at_final']:.4f}")
        print(f"    διαφορά (final-best)  {es['mean_diff']:+.4f} "
              f"± {es['sd_diff']:.4f}")
        print(f"    runs όπου το final είναι καλύτερο: "
              f"{es['n_final_better']}/{es['n_runs']}")
        if es.get("wilcoxon_p") is not None:
            print(f"    Wilcoxon κατά ζεύγη: p = {es['wilcoxon_p']:.4f}")
        if es["verdict"] == "premature":
            print("    => το early stopping ΚΟΒΕΙ ΠΡΟΩΡΑ· το val set είναι "
                  "πολύ μικρό για να διαλέγει epoch")
        elif es["verdict"] == "helps":
            print("    => το early stopping βοηθά· το μοντέλο υπερεκπαιδεύεται")
        else:
            print("    => δεν προκύπτει σαφής διαφορά")
    print("\nΓΙΑ ΤΗ ΔΙΑΤΡΙΒΗ:")
    print(f"  PCC  = {agg.get('test_pcc_mean', float('nan')):.3f} ± "
          f"{agg.get('test_pcc_std', float('nan')):.3f}")
    print(f"  SPM  = {agg.get('test_spm_mean', float('nan')):.3f} ± "
          f"{agg.get('test_spm_std', float('nan')):.3f}")
    print(f"  RMSE = {agg.get('test_rmse_mean', float('nan')):.3f} ± "
          f"{agg.get('test_rmse_std', float('nan')):.3f}")
    print(f"  R²   = {agg.get('test_r2_mean', float('nan')):.3f} ± "
          f"{agg.get('test_r2_std', float('nan')):.3f}")
    print("=" * 74)
    print(f"Αποθηκεύτηκε: {base_dir}")

    if cfg.use_wandb and _WANDB:
        wb = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity,
                        group=group, job_type="summary",
                        name=f"{group}_SUMMARY", mode=cfg.wandb_mode,
                        dir=base_dir, reinit=True,
                        config={**cfg.__dict__, "n_runs": len(results)})
        wb.summary.update({**agg, **var})
        wb.log({"per_run": wandb.Table(dataframe=df)})
        wb.finish()
    return out

# ════════════════════════════════════════════════════════════════
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--split", default="blind_drug",
                    choices=["blind_drug", "blind_cell"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--val-folds", type=int, default=1,
                    help="πόσα fold στο validation (1 = ως τώρα). "
                         "Χρειάζεται --folds >= val_folds + 2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[44, 42, 7])
    ap.add_argument("--genes", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20,
                    help="0 ή αρνητικό = χωρίς early stopping, "
                         "πλήρη epochs (διαγνωστικό)")
    ap.add_argument("--only-folds", type=int, nargs="*", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-folds-file", action="store_true",
                    help="ΜΗΝ διαβάσεις/γράψεις το folds_*.json — η ανάθεση "
                         "group->fold ξαναϋπολογίζεται από τον seed. Μόνο για "
                         "απομονωμένες δοκιμές· σπάει τη σύγκριση μοντέλων")
    ap.add_argument("--no-val-decomp", action="store_true",
                    help="μην υπολογίζεις τη διάσπαση εντός/μεταξύ φαρμάκων "
                         "στο val ανά epoch")
    a = ap.parse_args()

    cfg = Config(data_dir=a.data, split_type=a.split, n_folds=a.folds,
                 val_folds=a.val_folds, seeds=tuple(a.seeds),
                 top_k_genes=a.genes, epochs=a.epochs, patience=a.patience,
                 use_wandb=not a.no_wandb,
                 use_folds_file=not a.no_folds_file,
                 log_val_decomp=not a.no_val_decomp)
    if a.only_folds is not None:
        cfg.folds_to_run = tuple(a.only_folds)

    here = os.path.dirname(os.path.abspath(__file__))
    cfg.cache_dir = os.path.abspath(os.path.join(here, cfg.cache_dir))
    cfg.results_dir = os.path.abspath(os.path.join(here, cfg.results_dir))
    cfg.data_dir = os.path.abspath(os.path.join(here, cfg.data_dir))

    group = (f"{cfg.run_tag}_{cfg.split_type}_g{cfg.top_k_genes}"
             f"_k{cfg.n_folds}"
             + (f"_v{cfg.val_folds}" if cfg.val_folds != 1 else "")
             + ("_nostop" if cfg.patience <= 0 else ""))
    base_dir = os.path.join(cfg.results_dir,
                            f"{group}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(base_dir, exist_ok=True)
    device = torch.device(cfg.device)

    log(f"data   : {cfg.data_dir}")
    log(f"out    : {base_dir}")
    log(f"split  : {cfg.split_type} | folds {cfg.n_folds} "
        f"(val {cfg.val_folds}) | seeds {cfg.seeds}")
    log(f"epochs : {cfg.epochs} | patience "
        + (f"{cfg.patience}" if cfg.patience > 0
           else "απενεργοποιημένο (πλήρη epochs)"))
    log(f"genes  : top-{cfg.top_k_genes}")
    log(f"device : {device}" + (f" ({torch.cuda.get_device_name(0)})"
                                if device.type == "cuda" else ""))

    pairs, X, genes = load_dataset(cfg.data_dir)

    graphs = build_graph_cache(cfg, sorted(pairs["canon"].unique()))

    bad = {s for s, v in graphs.items() if v[0] is None}
    if bad:
        before = len(pairs)
        pairs = pairs[~pairs["canon"].isin(bad)].reset_index(drop=True)
        log(f"αφαιρέθηκαν {len(bad)} μόρια χωρίς 3D γράφο "
            f"({before - len(pairs):,} ζεύγη)")

    y = pairs["ln_ic50"].to_numpy(dtype=np.float64)
    extra = None
    if cfg.use_dataset_flag and "dataset" in pairs:
        extra = (pairs["dataset"].astype(str).eq("GDSC2")
                 .to_numpy().astype(np.float32).reshape(-1, 1))
        log(f"δείκτης dataset: {int(extra.sum()):,} GDSC2 / "
            f"{len(extra) - int(extra.sum()):,} GDSC1")

    json.dump({k: (list(v) if isinstance(v, tuple) else v)
               for k, v in cfg.__dict__.items()},
              open(os.path.join(base_dir, "cfg.json"), "w"), indent=2)

    results, t0 = [], time.time()
    todo_f = list(cfg.folds_to_run) if cfg.folds_to_run else list(range(cfg.n_folds))
    total = len(cfg.seeds) * len(todo_f)

    for seed in cfg.seeds:
        folds = make_folds(pairs, cfg, seed, assign_path=folds_file_path(cfg, seed))
        for i in todo_f:
            tr, va, te, info = folds[i]
            results.append(run_fold(i, seed, tr, va, te, info, pairs, graphs,
                                    X, extra, y, cfg, base_dir, device, group))
            done = len(results)
            per = (time.time() - t0) / done
            log(f"[πρόοδος] {done}/{total} | ~{per/60:.1f} λεπτά/run | "
                f"απομένουν ~{per*(total-done)/60:.0f} λεπτά")
            json.dump(results, open(os.path.join(base_dir, "partial.json"), "w"),
                      indent=2)

    summarise(results, cfg, base_dir, group)


if __name__ == "__main__":
    main()
