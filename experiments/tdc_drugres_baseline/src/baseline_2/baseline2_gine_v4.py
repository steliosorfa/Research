"""
Baseline 2 — 2D GINE για Drug Response Prediction (έκδοση v4)

Ίδιο CLI με το 3d_baseline_v4.py, ώστε οι δύο να συγκρίνονται ΖΕΥΓΑΡΩΜΕΝΑ
πάνω σε πανομοιότυπα splits.

    # 5 splits, blind drug
    for s in 0 1 2 3 4; do
        python baseline2_gine_v4.py --split blind_drug --split-seed $s --run-tag gine2d
    done

    python collect_results.py --filter gine2d

ΠΡΟΣΟΧΗ — γιατί υπάρχει το --match-3d:
Το 3d_baseline πετάει 930 ζεύγη (1 φάρμακο που δεν παράγει 3D γράφο), άρα
δουλεύει σε 176.380 γραμμές. Το αρχικό 2D script δούλευε σε 177.310. Με
διαφορετικό μέγεθος df, το GroupShuffleSplit βάζει ΑΛΛΑ φάρμακα στο test
ακόμη και με ίδιο seed — οπότε η σύγκριση 2D vs 3D δεν θα ήταν ζευγαρωμένη.
Το --match-3d (ενεργό από προεπιλογή) διαβάζει το σύνολο έγκυρων φαρμάκων
από το cache του v4 και φιλτράρει ίδια.
"""

from __future__ import annotations

import os
import json
import glob
import random
import time
import csv
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit import RDLogger
from tdc.multi_pred import DrugRes

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool as gap
from torch_geometric.nn import BatchNorm

RDLogger.DisableLog("rdApp.*")


def save_cfg_yaml(cfg_dict: dict, path: str) -> None:
    lines = []
    for k, v in cfg_dict.items():
        if v is None:
            lines.append(f"{k}: null")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k}: {v}")
        else:
            s = str(v).replace('"', '\\"')
            lines.append(f'{k}: "{s}"')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ══════════════════════════════════════════
# Υπερπαράμετροι: ΟΙ ΔΙΚΕΣ ΤΟΥ 2D BASELINE
# (drug_hidden=64, dropout=0.5, lr=5e-5, wd=1e-3, min_delta=1e-4)
# Δεν τις ευθυγραμμίζουμε με το 3D: κάθε μοντέλο κρίνεται όπως
# συντονίστηκε. Αλλάζουν μόνο μέσω CLI.
# ══════════════════════════════════════════
@dataclass
class Config:
    run_tag: str = "gine2d_v4"
    dataset_name: str = "GDSC1"

    split_type: str = "random"
    test_size: float = 0.10
    val_size: float = 0.111

    z_dim: int = 128
    drug_hidden: int = 64
    cell_hidden: int = 512
    dropout: float = 0.5
    top_k_genes: int = 1000

    seed: int = 44            # βάρη / shuffling
    split_seed: int = 44      # ποια δείγματα πέφτουν πού

    batch_size: int = 128
    lr: float = 5e-5
    weight_decay: float = 1e-3
    epochs: int = 80
    patience: int = 20
    min_delta: float = 1e-4

    match_3d: bool = True     # φίλτραρε στα ίδια φάρμακα με το 3D

    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    cache_dir: str = ""
    results_dir: str = ""
    best_ckpt: str = "best_model.pt"
    feat_version: str = "v4"

    @property
    def graph_cache_file(self) -> str:
        return f"{self.dataset_name.lower()}_gine2d_{self.feat_version}.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------
# Featurizer: SMILES -> 2D graph  (αμετάβλητος)
# ----------------------------
def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append([
            float(atom.GetAtomicNum()),
            float(atom.GetDegree()),
            float(atom.GetFormalCharge()),
            float(atom.GetNumRadicalElectrons()),
            float(int(atom.GetHybridization())),
            float(atom.GetIsAromatic()),
            float(atom.GetTotalNumHs()),
            float(atom.IsInRing()),
        ])
    x = torch.tensor(atom_features, dtype=torch.float32)

    edges_list, edge_attrs = [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        b_feat = [float(bond.GetIsAromatic()), float(bond.GetIsConjugated())]
        edges_list.append([i, j]); edge_attrs.append(b_feat)
        edges_list.append([j, i]); edge_attrs.append(b_feat)

    if len(edges_list) > 0:
        edge_index = torch.tensor(edges_list, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, 2), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ----------------------------
# [v4] Ποια φάρμακα κρατάει το 3D pipeline
# ----------------------------
def valid_smiles_from_3d_cache(cache_dir: str, dataset: str) -> set | None:
    """
    Διαβάζει το cache του 3d_baseline_v4 και επιστρέφει τα SMILES που
    παρήγαγαν έγκυρο 3D γράφο. Έτσι τα δύο scripts φιλτράρουν ΙΔΙΑ και
    τα splits πέφτουν στα ίδια δείγματα.
    """
    pattern = os.path.join(cache_dir, f"{dataset.lower()}_geognn_v4_tor*_cseed*.pt")
    hits = sorted(glob.glob(pattern))
    if not hits:
        return None
    try:
        d = torch.load(hits[0], map_location="cpu", weights_only=False)
        graphs = d["graphs"]
        valid = {s for s, (da, db, _) in graphs.items()
                 if da is not None and db is not None}
        print(f"Διαβάστηκε 3D cache: {os.path.basename(hits[0])} "
              f"-> {len(valid)}/{len(graphs)} έγκυρα φάρμακα")
        return valid
    except Exception as e:
        print(f"ΠΡΟΣΟΧΗ: αποτυχία ανάγνωσης 3D cache ({e})")
        return None


# ----------------------------
# Dataset
# ----------------------------
class DrugResGraphDataset(Dataset):
    def __init__(self, drug_graphs: List[Data], cell_expr: np.ndarray, y: np.ndarray):
        self.drug_graphs = drug_graphs
        self.cell_expr   = cell_expr
        self.y           = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (self.drug_graphs[idx],
                torch.from_numpy(self.cell_expr[idx]),
                torch.tensor(self.y[idx], dtype=torch.float32).view(1))


# ----------------------------
# GNN Encoder (GINE) — αμετάβλητος
# ----------------------------
class DrugGNNEncoder(torch.nn.Module):
    def __init__(self, node_feat_dim: int, edge_feat_dim: int,
                 hidden_dim: int, z_dim: int, dropout: float):
        super().__init__()
        self.node_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_feat_dim, hidden_dim)

        nn1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                            nn.Linear(hidden_dim, hidden_dim))
        nn2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                            nn.Linear(hidden_dim, hidden_dim))
        nn3 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                            nn.Linear(hidden_dim, z_dim))

        self.conv1 = GINEConv(nn1)
        self.conv2 = GINEConv(nn2)
        self.conv3 = GINEConv(nn3)

        self.bn1     = BatchNorm(hidden_dim)
        self.bn2     = BatchNorm(hidden_dim)
        self.bn3     = BatchNorm(z_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug_graph):
        x         = self.node_proj(drug_graph.x)
        edge_attr = self.edge_proj(drug_graph.edge_attr)
        ei        = drug_graph.edge_index

        x = self.dropout(F.relu(self.bn1(self.conv1(x, ei, edge_attr))))
        x = self.dropout(F.relu(self.bn2(self.conv2(x, ei, edge_attr))))
        x = F.relu(self.bn3(self.conv3(x, ei, edge_attr)))
        return gap(x, drug_graph.batch)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class DrugResponsePredictor(nn.Module):
    def __init__(self, node_feat_dim: int, cell_in: int, cfg: Config):
        super().__init__()
        self.drug_gnn = DrugGNNEncoder(
            node_feat_dim=node_feat_dim, edge_feat_dim=2,
            hidden_dim=cfg.drug_hidden, z_dim=cfg.z_dim, dropout=cfg.dropout)
        self.cell_mlp = MLP(cell_in, cfg.cell_hidden, cfg.z_dim, cfg.dropout)
        self.head = nn.Sequential(
            nn.Linear(cfg.z_dim * 2, cfg.z_dim),
            nn.BatchNorm1d(cfg.z_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.z_dim, cfg.z_dim // 2),
            nn.BatchNorm1d(cfg.z_dim // 2),
            nn.ReLU(),
            nn.Linear(cfg.z_dim // 2, 1),
        )

    def forward(self, drug_graph, x_cell):
        z_drug = self.drug_gnn(drug_graph)
        z_cell = self.cell_mlp(x_cell)
        return self.head(torch.cat([z_drug, z_cell], dim=1))


# ----------------------------
# Metrics
# ----------------------------
@torch.no_grad()
def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred.view(-1) - target.view(-1)) ** 2)).item())


@torch.no_grad()
def pearsonr(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.view(-1).cpu().numpy()
    t = target.view(-1).cpu().numpy()
    if p.std() < 1e-12 or t.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(p, t)[0, 1])


# ----------------------------
# [v4] Graph cache ανά unique SMILES (όχι ανά γραμμή)
# ----------------------------
def build_or_load_unique_graphs(cfg: Config, unique_smiles: List[str]) -> Dict[str, Data]:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    cache_path = os.path.join(cfg.cache_dir, cfg.graph_cache_file)

    key = {"feat_version": cfg.feat_version, "dataset": cfg.dataset_name,
           "n_unique": len(unique_smiles)}

    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        if d.get("key") == key:
            print(f"Loaded 2D graph cache: {cache_path}")
            return d["graphs"]
        print("Cache key mismatch -> rebuilding...")

    print(f"Building 2D graph cache for {len(unique_smiles)} unique drugs...")
    graphs = {s: smiles_to_graph(s) for s in unique_smiles}
    torch.save({"graphs": graphs, "key": key}, cache_path)
    print(f"Saved cache: {cache_path}")
    return graphs


# ----------------------------
# Split — χρησιμοποιεί cfg.split_seed
# ----------------------------
def make_splits(df, cfg: Config):
    idx = np.arange(len(df))
    s   = cfg.split_seed

    if cfg.split_type == "random":
        dev_idx, test_idx = train_test_split(
            idx, test_size=cfg.test_size, random_state=s, shuffle=True)
        train_idx, val_idx = train_test_split(
            dev_idx, test_size=cfg.val_size, random_state=s, shuffle=True)

    elif cfg.split_type in ("blind_drug", "blind_cell"):
        group_col = ("Drug_ID"        if cfg.split_type == "blind_drug" and "Drug_ID" in df.columns
                     else "Drug"      if cfg.split_type == "blind_drug"
                     else "Cell Line_ID" if "Cell Line_ID" in df.columns
                     else "Cell Line")
        groups = df[group_col].astype(str).to_numpy()

        gss_test = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=s)
        dev_pos, test_pos = next(gss_test.split(idx, groups=groups))
        dev_idx, test_idx = idx[dev_pos], idx[test_pos]

        dev_groups = groups[dev_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=cfg.val_size, random_state=s)
        tr_pos, va_pos = next(gss_val.split(dev_idx, groups=dev_groups))
        train_idx, val_idx = dev_idx[tr_pos], dev_idx[va_pos]

        assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0
        assert len(set(groups[val_idx])   & set(groups[test_idx])) == 0
    else:
        raise ValueError(f"Unknown split_type: {cfg.split_type!r}")

    print(f"[Split:{cfg.split_type} seed={s}]  "
          f"train={len(train_idx):,}  val={len(val_idx):,}  test={len(test_idx):,}")
    return train_idx, val_idx, test_idx


# ----------------------------
# Train / Eval / Predict
# ----------------------------
def train_one_epoch(model, loader, opt, loss_fn, device) -> float:
    model.train()
    total, n = 0.0, 0
    for drug_graph, x_cell, y in loader:
        drug_graph = drug_graph.to(device)
        x_cell     = x_cell.to(device)
        y          = y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(drug_graph, x_cell), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        total += loss.item() * y.size(0); n += y.size(0)
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    total, n = 0.0, 0
    preds, targets = [], []
    for drug_graph, x_cell, y in loader:
        drug_graph = drug_graph.to(device)
        x_cell     = x_cell.to(device)
        y          = y.to(device)
        yh = model(drug_graph, x_cell)
        total += loss_fn(yh, y).item() * y.size(0); n += y.size(0)
        preds.append(yh.cpu()); targets.append(y.cpu())
    pred   = torch.cat(preds)
    target = torch.cat(targets)
    return total / max(n, 1), rmse(pred, target), pearsonr(pred, target)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for drug_graph, x_cell, y in loader:
        preds.append(model(drug_graph.to(device), x_cell.to(device)).cpu().view(-1))
        targets.append(y.view(-1))
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


# ----------------------------
# Plots
# ----------------------------
def save_learning_plots(history, run_dir):
    epochs     = [h["epoch"]       for h in history]
    train_loss = [h["train_loss"]  for h in history]
    val_loss   = [h["val_loss"]    for h in history]
    val_rmse   = [h["val_rmse"]    for h in history]
    val_p      = [h["val_pearson"] for h in history]

    for ys, labels, fname in [
        ([train_loss, val_loss], ["train_loss", "val_loss"], "loss_curve.png"),
        ([val_rmse],             ["val_RMSE"],               "rmse_curve.png"),
        ([val_p],                ["val_Pearson"],            "pearson_curve.png"),
    ]:
        plt.figure()
        for y, lbl in zip(ys, labels):
            plt.plot(epochs, y, label=lbl)
        plt.xlabel("epoch"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(run_dir, fname), dpi=150); plt.close()


def save_pred_scatter(y_true, y_pred, run_dir, tag="test"):
    plt.figure()
    plt.scatter(y_true, y_pred, s=8, alpha=0.5)
    plt.xlabel("y_true (ln IC50)"); plt.ylabel("y_pred (ln IC50)")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"pred_vs_true_{tag}.png"), dpi=150)
    plt.close()


# ----------------------------
# CLI — ίδιο με το 3d_baseline_v4
# ----------------------------
def parse_args() -> Config:
    p = argparse.ArgumentParser(description="2D GINE DRP baseline (v4)")
    p.add_argument("--dataset", default="GDSC1", choices=["GDSC1", "GDSC2"])
    p.add_argument("--split", default="blind_drug",
                   choices=["random", "blind_drug", "blind_cell"])
    p.add_argument("--split-seed", type=int, default=44)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--drug-hidden", type=int, default=64)
    p.add_argument("--val-size", type=float, default=0.111)
    p.add_argument("--run-tag", default="gine2d_v4")
    p.add_argument("--device", default=None)
    p.add_argument("--no-match-3d", action="store_true",
                   help="ΜΗΝ φιλτράρεις στα φάρμακα του 3D (σπάει τη ζευγάρωση)")
    a = p.parse_args()

    cfg = Config(
        run_tag      = a.run_tag,
        dataset_name = a.dataset,
        split_type   = a.split,
        split_seed   = a.split_seed,
        seed         = a.seed,
        epochs       = a.epochs,
        patience     = a.patience,
        batch_size   = a.batch_size,
        dropout      = a.dropout,
        lr           = a.lr,
        weight_decay = a.weight_decay,
        drug_hidden  = a.drug_hidden,
        val_size     = a.val_size,
        match_3d     = not a.no_match_3d,
    )
    if a.device:
        cfg.device = a.device
    return cfg


# ----------------------------
# Main
# ----------------------------
def main() -> None:
    cfg = parse_args()

    _this_file = os.path.abspath(__file__)
    _proj_root = os.path.dirname(os.path.dirname(os.path.dirname(_this_file)))

    cfg.cache_dir   = os.path.join(_proj_root, "cache")
    cfg.results_dir = os.path.join(_proj_root, "results", "baseline_2")

    seed_everything(cfg.seed)
    os.makedirs(cfg.cache_dir,   exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)

    run_id = (f"{cfg.run_tag}_{cfg.dataset_name}_{cfg.split_type}"
              f"_ss{cfg.split_seed}_s{cfg.seed}_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir = os.path.join(cfg.results_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    device = torch.device(cfg.device)

    print("=" * 64)
    print(f"Run id       : {run_id}")
    print(f"Model        : 2D GINE (3 layers, mean pool, D_bond=2)")
    print(f"Dataset      : {cfg.dataset_name}")
    print(f"Split        : {cfg.split_type} (split_seed={cfg.split_seed})")
    print(f"Device       : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Run dir      : {run_dir}")
    print("=" * 64)

    # 1. Data
    print(f"Loading {cfg.dataset_name}...")
    df = DrugRes(name=cfg.dataset_name).get_data()
    print(f"Total pairs: {len(df):,} | unique drugs: {df['Drug'].nunique()}")

    # 2. [v4] Ευθυγράμμιση με το 3D pipeline
    matched = False
    if cfg.match_3d:
        valid = valid_smiles_from_3d_cache(cfg.cache_dir, cfg.dataset_name)
        if valid is not None:
            before = len(df)
            df = df[df["Drug"].astype(str).isin(valid)].copy()
            df.reset_index(drop=True, inplace=True)
            print(f"Ευθυγράμμιση με 3D: αφαιρέθηκαν {before - len(df)} ζεύγη "
                  f"-> {len(df):,}")
            matched = True
        else:
            print("!" * 64)
            print("ΠΡΟΣΟΧΗ: δεν βρέθηκε 3D cache. Τα splits ΔΕΝ θα ταιριάζουν")
            print("με του 3D μοντέλου. Τρέξε πρώτα το 3d_baseline_v4.py, ή")
            print("πέρασε --no-match-3d αν το κάνεις σκόπιμα.")
            print("!" * 64)

    # 3. Split
    train_idx, val_idx, test_idx = make_splits(df, cfg)

    # 4. Gene selection on TRAIN only
    subset_size = min(10_000, len(train_idx))
    subset_idx  = np.random.choice(train_idx, size=subset_size, replace=False)
    subset_expr = np.array(df.iloc[subset_idx]["Cell Line"].tolist(), dtype=np.float32)
    gene_var    = np.var(subset_expr, axis=0)
    TOP_K       = cfg.top_k_genes
    top_indices = np.sort(np.argsort(gene_var)[-TOP_K:])
    del subset_expr

    # 5. cell_expr
    full_expr = df["Cell Line"].tolist()
    n         = len(df)
    cell_expr = np.zeros((n, TOP_K), dtype=np.float32)
    BS = 10_000
    for i in range(0, n, BS):
        batch = np.array(full_expr[i:i+BS], dtype=np.float32)
        cell_expr[i:i+BS] = batch[:, top_indices]
    del full_expr
    import gc; gc.collect()

    # 6. Standardisation (TRAIN only)
    tr_mean = cell_expr[train_idx].mean(axis=0, keepdims=True)
    tr_std  = cell_expr[train_idx].std(axis=0,  keepdims=True)
    tr_std[tr_std < 1e-8] = 1.0
    cell_expr = (cell_expr - tr_mean) / tr_std

    # 7. Graphs
    unique_smiles = sorted(df["Drug"].astype(str).unique())
    graph_map     = build_or_load_unique_graphs(cfg, unique_smiles)
    smiles        = df["Drug"].astype(str).tolist()
    drug_graphs   = [graph_map[s] for s in smiles]

    # 8. Target
    y = df["Y"].astype(float).to_numpy()

    # 9. Loaders
    def make_loader(idx, shuffle):
        ds = DrugResGraphDataset([drug_graphs[i] for i in idx], cell_expr[idx], y[idx])
        return DataLoader(ds, batch_size=cfg.batch_size,
                          shuffle=shuffle, num_workers=cfg.num_workers)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader   = make_loader(val_idx,   shuffle=False)
    test_loader  = make_loader(test_idx,  shuffle=False)

    # 10. Model
    model   = DrugResponsePredictor(node_feat_dim=8, cell_in=TOP_K, cfg=cfg).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # 11. Training
    best_val_rmse = float("inf")
    best_epoch    = -1
    history       = []
    pat           = 0
    best_path     = os.path.join(run_dir, cfg.best_ckpt)
    t_train       = time.time()

    for epoch in range(1, cfg.epochs + 1):
        tr_loss                   = train_one_epoch(model, train_loader, opt, loss_fn, device)
        val_loss, val_rmse, val_p = eval_epoch(model, val_loader, loss_fn, device)
        sched.step(val_loss)

        print(f"Epoch {epoch:02d}/{cfg.epochs} | "
              f"train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_RMSE={val_rmse:.4f} | val_Pearson={val_p:.4f}")

        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_loss": val_loss, "val_rmse": val_rmse,
                        "val_pearson": val_p, "lr": opt.param_groups[0]["lr"]})

        if val_rmse < best_val_rmse - cfg.min_delta:
            best_val_rmse = val_rmse; best_epoch = epoch; pat = 0
            torch.save({"model_state": model.state_dict(), "cfg": asdict(cfg)}, best_path)
        else:
            pat += 1
            if pat >= cfg.patience:
                print(f"Early stopping at epoch {epoch}"); break

    train_minutes = (time.time() - t_train) / 60.0

    # 12. History & plots
    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    save_learning_plots(history, run_dir)

    # 13. Best checkpoint
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)

    # 14. Test
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON HELD-OUT TEST SET")
    print("=" * 60)
    _, test_rmse, test_pearson = eval_epoch(model, test_loader, loss_fn, device)
    print(f"TEST RMSE    (ln IC50) : {test_rmse:.4f}")
    print(f"TEST Pearson           : {test_pearson:.4f}")
    print("=" * 60)

    y_pred_test, y_true_test = predict(model, test_loader, device)
    save_pred_scatter(y_true_test, y_pred_test, run_dir, tag="test")
    np.save(os.path.join(run_dir, "test_predictions.npy"), y_pred_test)
    np.save(os.path.join(run_dir, "test_targets.npy"),     y_true_test)

    # 15. Metrics — ΙΔΙΑ ΠΕΔΙΑ με το 3d_baseline_v4, ώστε ο collector
    #     να τα διαβάζει μαζί. bond_feat_dim=2 -> ξεχωριστή ομάδα.
    best_val_pearson = history[best_epoch - 1]["val_pearson"]

    group_col = ("Drug_ID"        if cfg.split_type == "blind_drug" and "Drug_ID" in df.columns
                 else "Drug"      if cfg.split_type == "blind_drug"
                 else "Cell Line_ID" if cfg.split_type == "blind_cell" and "Cell Line_ID" in df.columns
                 else "Cell Line" if cfg.split_type == "blind_cell"
                 else None)
    if group_col:
        groups    = df[group_col].astype(str).to_numpy()
        tr_groups = set(groups[train_idx])
        te_groups = set(groups[test_idx])
        overlap   = len(tr_groups & te_groups)
    else:
        tr_groups = te_groups = set(); overlap = "N/A"

    metrics = {
        "run_id"             : run_id,
        "model"              : "gine_2d",
        "dataset"            : cfg.dataset_name,
        "split_type"         : cfg.split_type,
        "split_seed"         : cfg.split_seed,
        "seed"               : cfg.seed,
        "use_torsion"        : False,
        "bond_feat_dim"      : 2,
        "matched_to_3d"      : bool(matched),
        "dropout"            : cfg.dropout,
        "lr"                 : cfg.lr,
        "batch_size"         : cfg.batch_size,
        "val_size"           : cfg.val_size,
        "drug_hidden"        : cfg.drug_hidden,
        "n_samples"          : int(len(df)),
        "n_train"            : int(len(train_idx)),
        "n_val"              : int(len(val_idx)),
        "n_test"             : int(len(test_idx)),
        "n_unique_drugs"     : int(df["Drug"].nunique()),
        "n_params"           : int(n_params),
        "n_train_groups"     : int(len(tr_groups)) if tr_groups else "N/A",
        "n_test_groups"      : int(len(te_groups)) if te_groups else "N/A",
        "group_overlap"      : overlap,
        "best_epoch"         : int(best_epoch),
        "best_val_rmse"      : float(best_val_rmse),
        "best_val_pearson"   : float(best_val_pearson),
        "test_rmse"          : float(test_rmse),
        "test_pearson"       : float(test_pearson),
        "train_minutes"      : round(train_minutes, 2),
    }

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    save_cfg_yaml(asdict(cfg), os.path.join(run_dir, "cfg.yaml"))

    print(f"\nResults saved to: {run_dir}")
    print(f"SUMMARY | 2D-GINE | {cfg.dataset_name} | {cfg.split_type} | "
          f"ss={cfg.split_seed} | test_RMSE={test_rmse:.4f} | "
          f"test_PCC={test_pearson:.4f} | {train_minutes:.1f} min")


if __name__ == "__main__":
    main()
