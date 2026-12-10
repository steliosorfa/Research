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


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


@dataclass
class Config:
    run_tag: str = "geognn_v2"
    data_dir: str = "../dataset"

    split_type: str = "blind_drug"      # "blind_drug" | "blind_cell"
    n_folds: int = 10
    seeds: Tuple[int, ...] = (44, 42, 7)
    folds_to_run: Tuple[int, ...] = ()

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
    patience: int = 20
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
        try:
            AllChem.Compute2DCoords(mol)
            conf = mol.GetConformer()
            m = mol
            pos = np.array([list(conf.GetAtomPosition(i))
                            for i in range(mol.GetNumAtoms())], dtype=np.float32)
        except Exception:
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
def make_folds(pairs: pd.DataFrame, cfg: Config, seed: int):
    """
    Το GroupKFold είναι ντετερμινιστικό. Για να σημαίνει κάτι ο seed,
    ανακατεύουμε ΕΜΕΙΣ ποια group πάει σε ποιο fold, διατηρώντας ισορροπία
    μεγεθών: τα group ταξινομούνται κατά μέγεθος και μοιράζονται greedy
    στο μικρότερο fold, αφού πρώτα ανακατευτούν τα ισοπαλία.

    fold i: test = κομμάτι i, val = κομμάτι (i+1) mod k, train = τα υπόλοιπα.
    Κάθε group εμφανίζεται ακριβώς μία φορά στο test.
    """
    col = "canon" if cfg.split_type == "blind_drug" else "cell_row"
    groups = pairs[col].to_numpy()
    uniq, counts = np.unique(groups, return_counts=True)

    # Ανακάτεμα ΜΟΝΟ: η σειρά επεξεργασίας είναι τυχαία και το greedy
    # εξισορροπεί τα μεγέθη. Ταξινόμηση κατά μέγεθος θα έκανε την ανάθεση
    # σχεδόν ανεξάρτητη από τον seed.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    uniq, counts = uniq[order], counts[order]

    k = cfg.n_folds
    if len(uniq) < k:
        raise ValueError(f"{len(uniq)} groups < {k} folds")

    load = np.zeros(k, dtype=np.int64)
    assign: Dict[Any, int] = {}
    for g, c in zip(uniq, counts):
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += c

    fold_of_row = np.array([assign[g] for g in groups])
    idx = np.arange(len(pairs))

    folds = []
    for i in range(k):
        test_idx = idx[fold_of_row == i]
        val_idx = idx[fold_of_row == (i + 1) % k]
        train_idx = idx[(fold_of_row != i) & (fold_of_row != (i + 1) % k)]

        g_tr, g_va, g_te = (set(groups[train_idx]), set(groups[val_idx]),
                            set(groups[test_idx]))
        assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te)
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(pairs)

        folds.append((train_idx, val_idx, test_idx, {
            "fold": i, "seed": seed, "group_col": col,
            "n_train": len(train_idx), "n_val": len(val_idx),
            "n_test": len(test_idx),
            "n_train_groups": len(g_tr), "n_val_groups": len(g_va),
            "n_test_groups": len(g_te),
        }))

    seen = [g for _, _, te, _ in folds for g in set(groups[te])]
    assert len(seen) == len(set(seen)) == len(uniq)
    log(f"[seed {seed}] {k} folds σε {len(uniq)} {col} — "
        f"test ανά fold: {[f[3]['n_test_groups'] for f in folds]}")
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

    for ep in range(1, cfg.epochs + 1):
        trl = train_epoch(model, tl, opt, loss_fn, device)
        vl_loss, vm, _, _ = evaluate(model, vl, loss_fn, device)
        sch.step(vl_loss)
        print(f"   ep {ep:02d} | train {trl:.4f} | val {vl_loss:.4f} "
              f"| RMSE {vm['rmse']:.4f} | PCC {vm['pcc']:.4f}", flush=True)
        hist.append({"epoch": ep, "train_loss": trl, "val_loss": vl_loss,
                     **{f"val_{k}": v for k, v in vm.items()},
                     "lr": opt.param_groups[0]["lr"]})

        improved = vm["rmse"] < best - cfg.min_delta
        if improved:
            best, best_ep, pat = vm["rmse"], ep, 0
            torch.save({"model_state": model.state_dict()}, ckpt)
        else:
            pat += 1
        if wb:
            wb.log({"epoch": ep, "train/loss": trl, "val/loss": vl_loss,
                    **{f"val/{k}": v for k, v in vm.items()},
                    "patience": pat}, step=ep)
        if not improved and pat >= cfg.patience:
            print(f"   early stop @ {ep}")
            break

    with open(os.path.join(fdir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)

    model.load_state_dict(torch.load(ckpt, map_location=device,
                                     weights_only=False)["model_state"])
    _, tm, pred, true = evaluate(model, sl, loss_fn, device)
    np.save(os.path.join(fdir, "test_pred.npy"), pred)
    np.save(os.path.join(fdir, "test_true.npy"), true)

    log(f"   TEST  PCC {tm['pcc']:.4f} | SPM {tm['spm']:.4f} | "
        f"RMSE {tm['rmse']:.4f} | R² {tm['r2']:.4f}")

    res = {**info, "best_epoch": best_ep, "n_epochs": len(hist),
           **{f"test_{k}": v for k, v in tm.items()}}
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
METRIC_KEYS = ["test_pcc", "test_spm", "test_rmse", "test_r2", "test_mae"]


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

    out = {"group": group, "split_type": cfg.split_type,
           "n_folds": cfg.n_folds, "seeds": list(cfg.seeds),
           "top_k_genes": cfg.top_k_genes, "n_runs": len(results),
           "aggregate": agg, "variance_decomposition": var,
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[44, 42, 7])
    ap.add_argument("--genes", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--only-folds", type=int, nargs="*", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    cfg = Config(data_dir=a.data, split_type=a.split, n_folds=a.folds,
                 seeds=tuple(a.seeds), top_k_genes=a.genes, epochs=a.epochs,
                 use_wandb=not a.no_wandb)
    if a.only_folds is not None:
        cfg.folds_to_run = tuple(a.only_folds)

    here = os.path.dirname(os.path.abspath(__file__))
    cfg.cache_dir = os.path.abspath(os.path.join(here, cfg.cache_dir))
    cfg.results_dir = os.path.abspath(os.path.join(here, cfg.results_dir))
    cfg.data_dir = os.path.abspath(os.path.join(here, cfg.data_dir))

    group = (f"{cfg.run_tag}_{cfg.split_type}_g{cfg.top_k_genes}"
             f"_k{cfg.n_folds}")
    base_dir = os.path.join(cfg.results_dir,
                            f"{group}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(base_dir, exist_ok=True)
    device = torch.device(cfg.device)

    log(f"data   : {cfg.data_dir}")
    log(f"out    : {base_dir}")
    log(f"split  : {cfg.split_type} | folds {cfg.n_folds} | seeds {cfg.seeds}")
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
        folds = make_folds(pairs, cfg, seed)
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
