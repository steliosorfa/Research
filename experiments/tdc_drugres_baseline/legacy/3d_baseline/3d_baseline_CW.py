from __future__ import annotations

import os
import json
import random
import time
import csv
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, rdMolTransforms
from rdkit import RDLogger
from tdc.multi_pred import DrugRes

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn import BatchNorm

# [ΑΛΛΑΓΗ 0] Σίγαση των RDKit warnings — αλλιώς το log πνίγεται στα
# "UFFTYPER" / "Could not embed" μηνύματα και δεν βλέπεις τα δικά σου prints.
RDLogger.DisableLog("rdApp.*")


# ----------------------------
# YAML Saver
# ----------------------------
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
# UNIFIED EXPERIMENTAL SETTINGS — seed=44
# epochs=80, patience=20, split 80/10/10
# DO NOT CHANGE between models
# ══════════════════════════════════════════
@dataclass
class Config:
    run_tag: str = "geognn_3d_v3_clean"      # [ΑΛΛΑΓΗ 1] νέο tag
    dataset_name: str = "GDSC1"

    # ── Split strategy ──────────────────────────────────────────────
    # Options: "random" | "blind_drug" | "blind_cell"
    split_type: str = "random"

    # Ratios: 80 / 10 / 10
    test_size: float = 0.10
    val_size: float = 0.111       # 0.111 * 0.9 ≈ 0.10 overall

    # ── [ΑΛΛΑΓΗ 2] Conformer generation — ΝΤΕΤΕΡΜΙΝΙΣΤΙΚΟ ────────────
    conformer_seed: int = 44      # ETKDGv3 randomSeed
    num_confs: int = 10
    # ────────────────────────────────────────────────────────────────

    # Model dims
    z_dim: int = 128
    drug_hidden: int = 256
    cell_hidden: int = 512
    dropout: float = 0.2

    # Training — unified across all models
    seed: int = 44
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 80
    patience: int = 20
    min_delta: float = 1e-5

    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    subset_n: int | None = None

    # Paths — set dynamically in main() based on __file__
    cache_dir: str = ""
    # [ΑΛΛΑΓΗ 3] νέο όνομα cache: τα v2 graphs ΔΕΝ είναι συμβατά
    # (άλλαξε η γωνία, έφυγαν οι self-reverse ακμές, άλλαξαν τα conformers)
    graph_cache_file: str = "gdsc1_geognn_3d_v3.pt"
    feat_version: str = "v3_angle_fixed_seeded"   # [ΑΛΛΑΓΗ 3] κλειδί εγκυρότητας cache
    results_dir: str = ""
    best_ckpt: str = "best_model.pt"


# ----------------------------
# Reproducibility
# ----------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------
# Dihedral / Torsion Angle Calculation
# ----------------------------
def get_canonical_torsion(mol, conf, x_atom, y_atom):
    """
    GeoMol §2.4: ένα canonical torsion angle ανά μη-τερματικό δεσμό X-Y,
    permutation invariant ως προς τους γείτονες, με c_ij = 1.
    Επιστρέφει (sin(alpha), cos(alpha)), ή (0,0) αν ο δεσμός είναι τερματικός.
    """
    x = mol.GetAtomWithIdx(x_atom)
    y = mol.GetAtomWithIdx(y_atom)

    t_neighbors = [a.GetIdx() for a in x.GetNeighbors() if a.GetIdx() != y_atom]
    z_neighbors = [a.GetIdx() for a in y.GetNeighbors() if a.GetIdx() != x_atom]

    if not t_neighbors or not z_neighbors:
        return 0.0, 0.0  # τερματικός δεσμός -> δεν ορίζεται torsion

    s_cos, s_sin = 0.0, 0.0
    for ti in t_neighbors:
        for zj in z_neighbors:
            try:
                delta = rdMolTransforms.GetDihedralRad(conf, ti, x_atom, y_atom, zj)
            except Exception:
                continue  # π.χ. σχεδόν συγγραμμικά άτομα
            s_cos += np.cos(delta)
            s_sin += np.sin(delta)

    norm = np.sqrt(s_cos**2 + s_sin**2)
    if norm < 1e-6:
        return 0.0, 0.0  # symmetric cancellation (σπάνια περίπτωση, βλ. paper)

    return s_sin / norm, s_cos / norm


# ----------------------------
# [ΑΛΛΑΓΗ 4] Conformer generation — απομονωμένο & ντετερμινιστικό
# ----------------------------
def generate_conformer(mol, cfg_seed: int, num_confs: int):
    """
    Επιστρέφει (mol_with_conf, atom_poses, used_3d).

    used_3d = True  -> γνήσιο 3D conformer (ETKDGv3 + MMFF)
    used_3d = False -> fallback σε 2D συντεταγμένες (z=0)

    Διορθώσεις σε σχέση με v2:
      * randomSeed -> ίδια conformers σε κάθε εκτέλεση
      * χρήση cids[pos] αντί για τη θέση στη λίστα ως conformer id
      * φιλτράρισμα conformers που ΔΕΝ συνέκλιναν στο MMFF (flag x[0] != 0)
      * ρητό except Exception αντί για γυμνό except
    """
    try:
        mh = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed    = cfg_seed    # <-- το κρίσιμο
        params.pruneRmsThresh = -1.0       # χωρίς pruning: σταθερό πλήθος confs
        cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=num_confs, params=params))

        if len(cids) == 0:
            raise ValueError("embedding produced no conformers")

        res = AllChem.MMFFOptimizeMoleculeConfs(mh)
        # res[i] = (converged_flag, energy) — converged_flag == 0 σημαίνει OK
        converged = [(i, e) for i, (c, e) in enumerate(res) if c == 0]
        pool = converged if converged else [(i, e) for i, (c, e) in enumerate(res)]

        best_pos = min(pool, key=lambda t: t[1])[0]
        best_cid = int(cids[best_pos])      # <-- id, όχι θέση στη λίστα

        mh = Chem.RemoveHs(mh)
        conf = mh.GetConformer(id=best_cid)
        poses = np.array(conf.GetPositions(), dtype=np.float32)

        # ΣΗΜΑΝΤΙΚΟ: κρατάμε ΜΟΝΟ το επιλεγμένο conformer. Αλλιώς το μόριο
        # κουβαλάει και τα 10, και κάθε μετέπειτα mol.GetConformer() χωρίς id
        # θα επέστρεφε το ΠΡΩΤΟ (δηλ. λάθος) conformer — σιωπηλό σφάλμα που
        # θα μόλυνε όλα τα torsion angles.
        keep = Chem.Conformer(mh.GetNumAtoms())
        for i in range(mh.GetNumAtoms()):
            keep.SetAtomPosition(i, conf.GetAtomPosition(i))
        mh.RemoveAllConformers()
        mh.AddConformer(keep, assignId=True)

        return mh, poses, True

    except Exception:
        # fallback: επίπεδες 2D συντεταγμένες — ΔΕΝ είναι πραγματική 3D γεωμετρία
        try:
            AllChem.Compute2DCoords(mol)
            conf = mol.GetConformer()
            poses = np.array([list(conf.GetAtomPosition(i))
                              for i in range(mol.GetNumAtoms())], dtype=np.float32)
            return mol, poses, False
        except Exception:
            return None, None, False


# ----------------------------
# Featurizer: SMILES -> 3D graph
# ----------------------------
def smiles_to_graph_3d(smiles: str, cfg_seed: int = 44, num_confs: int = 10):
    """
    [ΑΛΛΑΓΗ 5] Returns (drug_atom, drug_bond, used_3d) — ΤΡΙΑ στοιχεία τώρα.
    Το used_3d επιτρέπει να μετρήσουμε πόσα μόρια έπεσαν σε 2D fallback.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, False

    new_mol, atom_poses, used_3d = generate_conformer(mol, cfg_seed, num_confs)
    if new_mol is None:
        return None, None, False

    # Atom features (A2A nodes)
    atom_features = []
    for atom in new_mol.GetAtoms():
        atom_features.append([
            float(atom.GetAtomicNum()),
            float(atom.GetDegree()),
            float(atom.GetFormalCharge()),
            float(atom.GetNumRadicalElectrons()),
            float(int(atom.GetHybridization())),
            float(atom.GetIsAromatic()),
            float(atom.GetTotalNumHs()),
            float(atom.IsInRing()),
            atom.GetMass(),
        ])
    x_atom = torch.tensor(atom_features, dtype=torch.float32)

    # Bond features + A2A edges
    edges_list = []
    edge_attrs = []

    for bond in new_mol.GetBonds():
        i     = bond.GetBeginAtomIdx()
        j     = bond.GetEndAtomIdx()
        b_len = float(np.linalg.norm(atom_poses[i] - atom_poses[j]))

        sin_a, cos_a = get_canonical_torsion(new_mol, conf_of(new_mol), i, j)

        b_feat = [
            float(bond.GetIsAromatic()),
            float(bond.GetIsConjugated()),
            float(str(bond.GetBondType()) == 'SINGLE'),
            float(str(bond.GetBondType()) == 'DOUBLE'),
            float(str(bond.GetBondType()) == 'AROMATIC'),
            b_len,
            sin_a, cos_a,
        ]
        edges_list.append([i, j]); edge_attrs.append(b_feat)
        edges_list.append([j, i]); edge_attrs.append(b_feat)

    if len(edges_list) == 0:
        return None, None, False

    edge_index_atom = torch.tensor(edges_list, dtype=torch.long).t().contiguous()
    edge_attr_atom  = torch.tensor(edge_attrs, dtype=torch.float32)

    # B2B graph with bond angles
    def get_angle(vec1, vec2):
        n1, n2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.arccos(np.clip(
            np.dot(vec1 / (n1 + 1e-5), vec2 / (n2 + 1e-5)), -1.0, 1.0)))

    edge_pairs  = edge_index_atom.t().numpy()
    super_edges = []
    bond_angles = []

    for bond_idx, (src, dst) in enumerate(edge_pairs):
        neighbor_bond_ids = np.where(edge_pairs[:, 1] == src)[0]
        for nb_idx in neighbor_bond_ids:
            # (ήδη διορθωμένο από εσένα) πετάμε το αντίστροφο αντίγραφο
            # του ΙΔΙΟΥ χημικού δεσμού -> ψευδοακμή με σταθερή γωνία 180deg
            if nb_idx // 2 == bond_idx // 2:
                continue
            nb_src, nb_dst = edge_pairs[nb_idx]
            super_edges.append([nb_idx, bond_idx])
            # (ήδη διορθωμένο από εσένα) και τα δύο διανύσματα ξεκινούν
            # από το κοινό άτομο src -> πραγματική γωνία θ, όχι π-θ
            vec1 = atom_poses[dst]    - atom_poses[src]
            vec2 = atom_poses[nb_src] - atom_poses[nb_dst]
            bond_angles.append(get_angle(vec1, vec2))

    if len(super_edges) == 0:
        return None, None, False

    edge_index_bond = torch.tensor(super_edges, dtype=torch.long).t().contiguous()
    edge_attr_bond  = torch.tensor(bond_angles, dtype=torch.float32).unsqueeze(1)
    x_bond          = edge_attr_atom   # bond features as B2B node features

    drug_atom = Data(x=x_atom, edge_index=edge_index_atom, edge_attr=edge_attr_atom)
    drug_bond = Data(x=x_bond, edge_index=edge_index_bond, edge_attr=edge_attr_bond)
    return drug_atom, drug_bond, used_3d


def conf_of(mol):
    """Βοηθητικό: το (μοναδικό πλέον) conformer του μορίου."""
    return mol.GetConformer()


# ----------------------------
# Dataset
# ----------------------------
class DrugResGraphDataset(Dataset):
    def __init__(self, atom_graphs, bond_graphs, cell_expr, y):
        self.atom_graphs = atom_graphs
        self.bond_graphs = bond_graphs
        self.cell_expr   = cell_expr
        self.y           = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (self.atom_graphs[idx], self.bond_graphs[idx],
                torch.from_numpy(self.cell_expr[idx]),
                torch.tensor(self.y[idx], dtype=torch.float32).view(1))


# ----------------------------
# Geometric Drug Encoder (A2A + B2B GINE)
# ----------------------------
class DrugGeoEncoder(nn.Module):
    def __init__(self, atom_feat_dim: int, bond_feat_dim: int,
                 hidden_dim: int, z_dim: int, dropout: float):
        super().__init__()

        # A2A stream
        self.atom_proj   = nn.Linear(atom_feat_dim, hidden_dim)
        self.edge_proj_a = nn.Linear(bond_feat_dim, hidden_dim)

        self.gin1 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)))
        self.gin2 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)))

        self.bn1 = BatchNorm(hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)

        # B2B stream
        self.bond_node_proj = nn.Linear(bond_feat_dim, hidden_dim)
        self.edge_proj_b    = nn.Linear(1, hidden_dim)

        self.gin_b1 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)))
        self.gin_b2 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)))

        self.bn_b  = BatchNorm(hidden_dim)
        self.bn_b2 = BatchNorm(hidden_dim)

        self.dropout  = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim * 2, z_dim)

    def forward(self, atom_graph, bond_graph):
        # A2A
        xa = self.atom_proj(atom_graph.x)
        ea = self.edge_proj_a(atom_graph.edge_attr)
        xa = self.dropout(F.relu(self.bn1(self.gin1(xa, atom_graph.edge_index, ea))))
        xa = self.dropout(F.relu(self.bn2(self.gin2(xa, atom_graph.edge_index, ea))))
        h_atom = gmp(xa, atom_graph.batch)

        # B2B
        xb = self.bond_node_proj(bond_graph.x)
        eb = self.edge_proj_b(bond_graph.edge_attr)
        xb = self.dropout(F.relu(self.bn_b(self.gin_b1(xb, bond_graph.edge_index, eb))))
        xb = self.dropout(F.relu(self.bn_b2(self.gin_b2(xb, bond_graph.edge_index, eb))))
        h_bond = gmp(xb, bond_graph.batch)

        h_geo = F.relu(self.out_proj(torch.cat([h_atom, h_bond], dim=1)))
        return h_geo


# ----------------------------
# Model
# ----------------------------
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
    def __init__(self, cell_in: int, cfg: Config):
        super().__init__()
        self.drug_gnn = DrugGeoEncoder(
            atom_feat_dim=9, bond_feat_dim=8,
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
            # ← No Sigmoid: direct ln(IC50) prediction
        )

    def forward(self, atom_graph, bond_graph, x_cell):
        z_drug = self.drug_gnn(atom_graph, bond_graph)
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
# [ΑΛΛΑΓΗ 6] Graph cache — ΕΝΑ πέρασμα, κλειδωμένο σε unique SMILES
# ----------------------------
def build_or_load_unique_graphs(cfg: Config, unique_smiles: List[str]) -> Dict[str, tuple]:
    """
    Επιστρέφει dict: smiles -> (atom_graph, bond_graph, used_3d).

    Σε σχέση με v2:
      * Υπολογίζει conformers ΜΙΑ φορά (το v2 τα υπολόγιζε δύο: μια για το
        φιλτράρισμα στο main() και μια στο cache -> διπλάσιος χρόνος).
      * Το cache κλειδώνεται στο σύνολο των unique SMILES + feat_version,
        όχι στο len() της πλήρους λίστας. Αν αλλάξει ο featurizer, το
        cache ακυρώνεται αυτόματα αντί να επιστρέψει σιωπηλά παλιά graphs.
    """
    os.makedirs(cfg.cache_dir, exist_ok=True)
    cache_path = os.path.join(cfg.cache_dir, cfg.graph_cache_file)

    key = {
        "feat_version"   : cfg.feat_version,
        "conformer_seed" : cfg.conformer_seed,
        "num_confs"      : cfg.num_confs,
        "n_unique"       : len(unique_smiles),
    }

    if os.path.exists(cache_path):
        cache_dict = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache_dict.get("key") == key:
            print(f"Loaded graph cache: {cache_path}")
            return cache_dict["graphs"]
        print("Cache key mismatch -> rebuilding...")
        print(f"  cached : {cache_dict.get('key')}")
        print(f"  wanted : {key}")

    print(f"Building 3D graph cache for {len(unique_smiles)} unique drugs "
          f"(conformer_seed={cfg.conformer_seed})...")
    graphs: Dict[str, tuple] = {}
    failed, fallback_2d = 0, 0

    t0 = time.time()
    for i, smi in enumerate(unique_smiles):
        da, db, used_3d = smiles_to_graph_3d(smi, cfg.conformer_seed, cfg.num_confs)
        graphs[smi] = (da, db, used_3d)
        if da is None:
            failed += 1
        elif not used_3d:
            fallback_2d += 1
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(unique_smiles)} | failed: {failed} | "
                  f"2D-fallback: {fallback_2d} | {time.time()-t0:.0f}s")

    print(f"Done in {time.time()-t0:.0f}s | failed: {failed} | 2D-fallback: {fallback_2d}")

    torch.save({"graphs": graphs, "key": key}, cache_path)
    print(f"Saved cache: {cache_path}")
    return graphs


# ----------------------------
# Unified 80 / 10 / 10 Split
# ----------------------------
def make_splits(df, cfg: Config):
    idx  = np.arange(len(df))
    seed = cfg.seed

    if cfg.split_type == "random":
        dev_idx, test_idx = train_test_split(
            idx, test_size=cfg.test_size, random_state=seed, shuffle=True)
        train_idx, val_idx = train_test_split(
            dev_idx, test_size=cfg.val_size, random_state=seed, shuffle=True)

    elif cfg.split_type in ("blind_drug", "blind_cell"):
        group_col = ("Drug_ID"        if cfg.split_type == "blind_drug" and "Drug_ID" in df.columns
                     else "Drug"      if cfg.split_type == "blind_drug"
                     else "Cell Line_ID" if "Cell Line_ID" in df.columns
                     else "Cell Line")
        groups = df[group_col].astype(str).to_numpy()

        gss_test = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=seed)
        dev_pos, test_pos = next(gss_test.split(idx, groups=groups))
        dev_idx, test_idx = idx[dev_pos], idx[test_pos]

        dev_groups = groups[dev_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=cfg.val_size, random_state=seed)
        tr_pos, va_pos = next(gss_val.split(dev_idx, groups=dev_groups))
        train_idx, val_idx = dev_idx[tr_pos], dev_idx[va_pos]

        assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, \
            f"{cfg.split_type}: overlap train/test!"
        assert len(set(groups[val_idx])   & set(groups[test_idx])) == 0, \
            f"{cfg.split_type}: overlap val/test!"
    else:
        raise ValueError(f"Unknown split_type: {cfg.split_type!r}")

    print(f"[Split:{cfg.split_type}]  "
          f"train={len(train_idx):,}  val={len(val_idx):,}  test={len(test_idx):,}")
    return train_idx, val_idx, test_idx


# ----------------------------
# Train / Eval / Predict
# ----------------------------
def train_one_epoch(model, loader, opt, loss_fn, device) -> float:
    model.train()
    total, n = 0.0, 0
    for atom_graph, bond_graph, x_cell, y in loader:
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        x_cell     = x_cell.to(device)
        y          = y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(atom_graph, bond_graph, x_cell), y)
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
    for atom_graph, bond_graph, x_cell, y in loader:
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        x_cell     = x_cell.to(device)
        y          = y.to(device)
        yh = model(atom_graph, bond_graph, x_cell)
        total += loss_fn(yh, y).item() * y.size(0); n += y.size(0)
        preds.append(yh.cpu()); targets.append(y.cpu())
    pred   = torch.cat(preds)
    target = torch.cat(targets)
    return total / max(n, 1), rmse(pred, target), pearsonr(pred, target)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for atom_graph, bond_graph, x_cell, y in loader:
        yh = model(atom_graph.to(device), bond_graph.to(device),
                   x_cell.to(device)).cpu().view(-1)
        preds.append(yh); targets.append(y.view(-1))
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


# ----------------------------
# Plotting helpers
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
# Main
# ----------------------------
def main() -> None:
    cfg = Config()

    # ── Change this line to switch split strategy ──────────────────
    cfg.split_type = "blind_drug"   # "random" | "blind_drug" | "blind_cell"
    # ──────────────────────────────────────────────────────────────

    _this_file = os.path.abspath(__file__)
    _proj_root = os.path.dirname(os.path.dirname(os.path.dirname(_this_file)))

    cfg.cache_dir   = os.path.join(_proj_root, "cache")
    cfg.results_dir = os.path.join(_proj_root, "results", "3d_baseline")

    seed_everything(cfg.seed)
    os.makedirs(cfg.cache_dir,   exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)
    run_id  = f"{cfg.run_tag}_{cfg.split_type}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(cfg.results_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    device  = torch.device(cfg.device)

    print(f"Project root : {_proj_root}")
    print(f"Run dir      : {run_dir}")
    print(f"Cache dir    : {cfg.cache_dir}")
    print(f"Split        : {cfg.split_type}")

    # 1. Load data
    print("Loading FULL GDSC1 dataset...")
    data = DrugRes(name=cfg.dataset_name)
    df   = data.get_data()
    print(f"Total pairs: {len(df):,}")

    # ── [ΑΛΛΑΓΗ 7] 2. Graphs ΚΑΙ φιλτράρισμα σε ΕΝΑ πέρασμα ────────
    # Το v2 έτρεχε smiles_to_graph_3d δύο φορές για κάθε μόριο.
    unique_smiles = sorted(df["Drug"].astype(str).unique())   # sorted -> ντετερμινιστική σειρά
    graph_map = build_or_load_unique_graphs(cfg, unique_smiles)

    valid_smiles = {s for s, (da, db, _) in graph_map.items()
                    if da is not None and db is not None}
    n_fallback_2d = sum(1 for s, (da, _, u3d) in graph_map.items()
                        if da is not None and not u3d)

    initial_len = len(df)
    df = df[df["Drug"].astype(str).isin(valid_smiles)].copy()
    df.reset_index(drop=True, inplace=True)
    print(f"Removed {initial_len - len(df)} pairs | Remaining: {len(df):,}")
    print(f"Drugs: {len(valid_smiles)}/{len(unique_smiles)} valid | "
          f"{n_fallback_2d} fell back to 2D coords")
    # ──────────────────────────────────────────────────────────────

    # 3. Unified split
    train_idx, val_idx, test_idx = make_splits(df, cfg)

    # 4. Gene selection on TRAIN only
    subset_size = min(10_000, len(train_idx))
    subset_idx  = np.random.choice(train_idx, size=subset_size, replace=False)
    subset_expr = np.array(df.iloc[subset_idx]["Cell Line"].tolist(), dtype=np.float32)
    gene_var    = np.var(subset_expr, axis=0)
    TOP_K       = 1_000
    top_indices = np.sort(np.argsort(gene_var)[-TOP_K:])
    del subset_expr

    # 5. Build cell_expr matrix
    full_expr = df["Cell Line"].tolist()
    n         = len(df)
    cell_expr = np.zeros((n, TOP_K), dtype=np.float32)
    BS = 10_000
    for i in range(0, n, BS):
        batch = np.array(full_expr[i:i+BS], dtype=np.float32)
        cell_expr[i:i+BS] = batch[:, top_indices]
    del full_expr
    import gc; gc.collect()

    # 6. Cell standardisation (TRAIN stats only)
    tr_mean = cell_expr[train_idx].mean(axis=0, keepdims=True)
    tr_std  = cell_expr[train_idx].std(axis=0,  keepdims=True)
    tr_std[tr_std < 1e-8] = 1.0
    cell_expr = (cell_expr - tr_mean) / tr_std

    torch.save({"top_indices": top_indices, "train_mean": tr_mean, "train_std": tr_std},
               os.path.join(run_dir, "gdsc1_preprocessing_meta.pt"))

    # 7. [ΑΛΛΑΓΗ 8] Map graphs -> rows (χωρίς επανυπολογισμό)
    smiles      = df["Drug"].astype(str).tolist()
    atom_graphs = [graph_map[s][0] for s in smiles]
    bond_graphs = [graph_map[s][1] for s in smiles]

    # 8. Target — raw ln(IC50), no normalization
    y = df["Y"].astype(float).to_numpy()

    # 9. Datasets & loaders
    def make_loader(idx, shuffle):
        ds = DrugResGraphDataset(
            [atom_graphs[i] for i in idx],
            [bond_graphs[i] for i in idx],
            cell_expr[idx], y[idx])
        return DataLoader(ds, batch_size=cfg.batch_size,
                          shuffle=shuffle, num_workers=cfg.num_workers)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader   = make_loader(val_idx,   shuffle=False)
    test_loader  = make_loader(test_idx,  shuffle=False)

    # 10. Model
    model   = DrugResponsePredictor(cell_in=TOP_K, cfg=cfg).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # 11. Training loop
    best_val_rmse = float("inf")
    best_epoch    = -1
    history       = []
    pat           = 0
    best_path     = os.path.join(run_dir, cfg.best_ckpt)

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
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__}, best_path)
        else:
            pat += 1
            if pat >= cfg.patience:
                print(f"Early stopping at epoch {epoch}"); break

    # 12. Save history & plots
    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    save_learning_plots(history, run_dir)

    # 13. [ΑΛΛΑΓΗ 9] strict=True — θέλουμε να ΣΚΑΣΕΙ αν δεν ταιριάζουν τα βάρη
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)

    # 14. Final evaluation on held-out TEST SET
    print("\n" + "="*60)
    print("FINAL EVALUATION ON HELD-OUT TEST SET")
    print("="*60)
    _, test_rmse, test_pearson = eval_epoch(model, test_loader, loss_fn, device)
    print(f"TEST RMSE    (ln IC50) : {test_rmse:.4f}")
    print(f"TEST Pearson           : {test_pearson:.4f}")
    print("="*60)

    y_pred_test, y_true_test = predict(model, test_loader, device)
    save_pred_scatter(y_true_test, y_pred_test, run_dir, tag="test")
    np.save(os.path.join(run_dir, "test_predictions.npy"), y_pred_test)
    np.save(os.path.join(run_dir, "test_targets.npy"),     y_true_test)

    y_pred_val, y_true_val = predict(model, val_loader, device)
    save_pred_scatter(y_true_val, y_pred_val, run_dir, tag="val")

    # 15. Metrics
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
        "run_id"           : run_id,
        "split_type"       : cfg.split_type,
        "seed"             : cfg.seed,
        "conformer_seed"   : cfg.conformer_seed,      # [ΑΛΛΑΓΗ 10]
        "feat_version"     : cfg.feat_version,        # [ΑΛΛΑΓΗ 10]
        "n_samples"        : int(len(df)),
        "n_train"          : int(len(train_idx)),
        "n_val"            : int(len(val_idx)),
        "n_test"           : int(len(test_idx)),
        "n_unique_drugs"   : int(df["Drug"].nunique()),
        "n_drugs_2d_fallback": int(n_fallback_2d),    # [ΑΛΛΑΓΗ 10]
        "n_params"         : int(n_params),           # [ΑΛΛΑΓΗ 10]
        "n_train_groups"   : int(len(tr_groups)) if tr_groups else "N/A",
        "n_test_groups"    : int(len(te_groups)) if te_groups else "N/A",
        "group_overlap"    : overlap,
        "best_epoch"       : int(best_epoch),
        "best_val_rmse"    : float(best_val_rmse),
        "best_val_pearson" : float(best_val_pearson),
        "test_rmse"        : float(test_rmse),
        "test_pearson"     : float(test_pearson),
    }

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    save_cfg_yaml(cfg.__dict__, os.path.join(run_dir, "cfg.yaml"))

    print(f"\nResults saved to: {run_dir}")
    print(f"SUMMARY  |  split={cfg.split_type}  "
          f"test_RMSE={test_rmse:.4f}  test_Pearson={test_pearson:.4f}")


if __name__ == "__main__":
    main()
