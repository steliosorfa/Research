from __future__ import annotations

import os
import json
import random
import time
import csv
import gc
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from tdc.multi_pred import DrugRes

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn import BatchNorm

# ── Weights & Biases (προαιρετικό) ──────────────────────────────────────
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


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
    run_tag: str = "3d_geognn_kfold"
    dataset_name: str = "GDSC1"

    # ── Split strategy ──────────────────────────────────────────────
    # Options: "random" | "blind_drug" | "blind_cell"
    split_type: str = "blind_drug"

    # Ratios: 80 / 10 / 10
    test_size: float = 0.10
    val_size: float = 0.111       # 0.111 * 0.9 ≈ 0.10 overall

    # Model dims
    z_dim: int = 128
    drug_hidden: int = 256
    cell_hidden: int = 512
    dropout: float = 0.2

    # ── ChemBERTa (ΝΕΟ) ─────────────────────────────────────────────
    use_chemberta: bool = False
    chemberta_model: str = "seyonec/ChemBERTa-zinc-base-v1"
    chemberta_cache_file: str = "gdsc1_chemberta_v1.pt"
    # "gate"   -> gated fusion των δύο drug modalities
    # "concat" -> απλή συνένωση (ablation)
    fusion_mode: str = "gate"
    # πιθανότητα να μηδενιστεί ένας drug κλάδος στο training
    modality_dropout: float = 0.15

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

    # ── Weights & Biases ────────────────────────────────────────────
    use_wandb: bool = True
    wandb_project: str = "drp-gdsc1"
    wandb_entity: str | None = None      # None -> ο default λογαριασμός σου
    wandb_group: str = ""                # κενό -> παράγεται αυτόματα
    wandb_mode: str = "online"           # "online" | "offline" | "disabled"

    # ── Grouped k-fold (ΝΕΟ) ────────────────────────────────────────
    # Κάθε group (φάρμακο ή κυτταρική σειρά) μπαίνει ΑΚΡΙΒΩΣ μία φορά στο test.
    # fold i:  test = fold_i,  val = fold_(i+1) mod k,  train = τα υπόλοιπα
    n_folds: int = 10
    folds_to_run: tuple = ()             # () -> όλα· π.χ. (0,1,2) για δοκιμή
    # Ίδιο seed αρχικοποίησης σε κάθε fold, ώστε η διασπορά μεταξύ folds
    # να οφείλεται ΜΟΝΟ στα δεδομένα και όχι στην αρχικοποίηση.
    same_init_every_fold: bool = True

    # Paths — set dynamically in main() based on __file__
    cache_dir: str = ""
    graph_cache_file: str = "gdsc1_geognn_3d_v1.pt"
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
# Featurizer: SMILES -> 3D graph
# ----------------------------
def smiles_to_graph_3d(smiles: str):
    """Returns (drug_atom, drug_bond) — two PyG Data objects."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    try:
        new_mol = Chem.AddHs(mol)
        cids    = AllChem.EmbedMultipleConfs(new_mol, numConfs=10)
        res     = AllChem.MMFFOptimizeMoleculeConfs(new_mol)
        index   = np.argmin([x[1] for x in res])
        new_mol = Chem.RemoveHs(new_mol)
        conf    = new_mol.GetConformer(id=int(index))
        atom_poses = np.array([list(conf.GetAtomPosition(i))
                                for i in range(new_mol.GetNumAtoms())], dtype=np.float32)
    except:
        AllChem.Compute2DCoords(mol)
        conf    = mol.GetConformer()
        new_mol = mol
        atom_poses = np.array([list(conf.GetAtomPosition(i))
                                for i in range(mol.GetNumAtoms())], dtype=np.float32)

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
        b_feat = [
            float(bond.GetIsAromatic()),
            float(bond.GetIsConjugated()),
            float(str(bond.GetBondType()) == 'SINGLE'),
            float(str(bond.GetBondType()) == 'DOUBLE'),
            float(str(bond.GetBondType()) == 'AROMATIC'),
            b_len,
        ]
        edges_list.append([i, j]); edge_attrs.append(b_feat)
        edges_list.append([j, i]); edge_attrs.append(b_feat)

    if len(edges_list) == 0:
        return None, None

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
            if nb_idx == bond_idx:
                continue
            nb_src, nb_dst = edge_pairs[nb_idx]
            super_edges.append([nb_idx, bond_idx])
            vec1 = atom_poses[src]   - atom_poses[dst]
            vec2 = atom_poses[nb_src] - atom_poses[nb_dst]
            bond_angles.append(get_angle(vec1, vec2))

    if len(super_edges) == 0:
        return None, None

    edge_index_bond = torch.tensor(super_edges, dtype=torch.long).t().contiguous()
    edge_attr_bond  = torch.tensor(bond_angles, dtype=torch.float32).unsqueeze(1)
    x_bond          = edge_attr_atom   # bond features as B2B node features

    drug_atom = Data(x=x_atom, edge_index=edge_index_atom, edge_attr=edge_attr_atom)
    drug_bond = Data(x=x_bond, edge_index=edge_index_bond, edge_attr=edge_attr_bond)
    return drug_atom, drug_bond


# ════════════════════════════════════════════════════════════════
# ΝΕΟ: ChemBERTa embeddings (frozen, υπολογισμένα μία φορά)
# ════════════════════════════════════════════════════════════════
def canonical_smiles(smi: str) -> str:
    """Ίδια κανονικοποίηση με τον graph pipeline, ώστε να μην αποκλίνουν."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    return Chem.MolToSmiles(mol)


@torch.no_grad()
def build_or_load_chemberta_cache(cfg: Config, smiles_list: List[str]) -> np.ndarray:
    """
    Επιστρέφει πίνακα (len(smiles_list), H) με ChemBERTa embeddings.

    Υπολογίζεται μία φορά ανά ΜΟΝΑΔΙΚΟ canonical SMILES και αποθηκεύεται.
    Το μοντέλο μένει παγωμένο — δεν συμμετέχει στο training graph.
    """
    os.makedirs(cfg.cache_dir, exist_ok=True)
    cache_path = os.path.join(cfg.cache_dir, cfg.chemberta_cache_file)

    uniq = sorted(set(canonical_smiles(s) for s in smiles_list))

    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if blob["meta"].get("model") == cfg.chemberta_model and \
           set(blob["emb"].keys()) >= set(uniq):
            print(f"Loaded ChemBERTa cache: {cache_path}")
            emb = blob["emb"]
            H   = len(next(iter(emb.values())))
            out = np.zeros((len(smiles_list), H), dtype=np.float32)
            for i, s in enumerate(smiles_list):
                out[i] = emb[canonical_smiles(s)]
            return out
        print("ChemBERTa cache mismatch -> rebuilding...")

    from transformers import AutoTokenizer, AutoModel

    print(f"Building ChemBERTa cache with {cfg.chemberta_model} ...")
    tok = AutoTokenizer.from_pretrained(cfg.chemberta_model)
    mdl = AutoModel.from_pretrained(cfg.chemberta_model).eval()
    dev = torch.device(cfg.device)
    mdl = mdl.to(dev)

    emb: Dict[str, np.ndarray] = {}
    BS = 32
    for i in range(0, len(uniq), BS):
        chunk = uniq[i:i + BS]
        enc = tok(chunk, padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(dev)
        out = mdl(**enc).last_hidden_state              # [B, T, H]
        # mean pooling ΜΟΝΟ πάνω στα non-padding tokens
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        for s, v in zip(chunk, pooled.cpu().numpy().astype(np.float32)):
            emb[s] = v
        print(f"  {min(i + BS, len(uniq))}/{len(uniq)}")

    torch.save({"emb": emb, "meta": {"model": cfg.chemberta_model}}, cache_path)
    print(f"Saved ChemBERTa cache: {cache_path}  (dim={len(next(iter(emb.values())))})")

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    H   = len(next(iter(emb.values())))
    out = np.zeros((len(smiles_list), H), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        out[i] = emb[canonical_smiles(s)]
    return out


# ----------------------------
# Dataset
# ----------------------------
class DrugResGraphDataset(Dataset):
    def __init__(self, atom_graphs, bond_graphs, cell_expr, chem_emb, y):
        self.atom_graphs = atom_graphs
        self.bond_graphs = bond_graphs
        self.cell_expr   = cell_expr
        self.chem_emb    = chem_emb        # ΝΕΟ (ή None)
        self.y           = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        chem = (torch.from_numpy(self.chem_emb[idx])
                if self.chem_emb is not None else torch.zeros(1))
        return (self.atom_graphs[idx], self.bond_graphs[idx],
                torch.from_numpy(self.cell_expr[idx]),
                chem,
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


# ════════════════════════════════════════════════════════════════
# ΝΕΟ: Gated fusion των δύο drug modalities
# ════════════════════════════════════════════════════════════════
class DrugFusion(nn.Module):
    """
    Συγχωνεύει z_geo (γεωμετρία/τοπολογία) και z_sem (ChemBERTa).

    mode="gate"   -> βάρη μαθαίνονται ανά δείγμα, έξοδος z_dim
    mode="concat" -> συνένωση, έξοδος z_dim (μέσω προβολής)
    """
    def __init__(self, z_dim: int, sem_dim: int, mode: str = "gate",
                 dropout: float = 0.2, modality_dropout: float = 0.15):
        super().__init__()
        self.mode = mode
        self.modality_dropout = modality_dropout

        # κοινή κλίμακα για τις δύο modalities, αλλιώς κυριαρχεί η μία
        self.proj_geo = nn.Sequential(
            nn.Linear(z_dim, z_dim), nn.LayerNorm(z_dim), nn.SiLU())
        self.proj_sem = nn.Sequential(
            nn.Linear(sem_dim, z_dim), nn.LayerNorm(z_dim), nn.SiLU(),
            nn.Dropout(dropout))

        if mode == "gate":
            self.gate = nn.Sequential(
                nn.Linear(z_dim * 2, z_dim), nn.SiLU(),
                nn.Linear(z_dim, 2))
        elif mode == "concat":
            self.out = nn.Linear(z_dim * 2, z_dim)
        else:
            raise ValueError(f"Unknown fusion mode: {mode!r}")

    def forward(self, h_geo, h_sem):
        z_geo = self.proj_geo(h_geo)
        z_sem = self.proj_sem(h_sem)

        # modality dropout: εμποδίζει το head να καταρρεύσει σε έναν κλάδο
        if self.training and self.modality_dropout > 0:
            B = z_geo.size(0)
            d = torch.rand(B, device=z_geo.device)
            drop_sem = (d < self.modality_dropout / 2).float().unsqueeze(1)
            drop_geo = ((d >= self.modality_dropout / 2) &
                        (d < self.modality_dropout)).float().unsqueeze(1)
            z_sem = z_sem * (1.0 - drop_sem)
            z_geo = z_geo * (1.0 - drop_geo)

        if self.mode == "gate":
            w = torch.softmax(self.gate(torch.cat([z_geo, z_sem], dim=1)), dim=-1)
            return w[:, 0:1] * z_geo + w[:, 1:2] * z_sem, w
        else:
            return self.out(torch.cat([z_geo, z_sem], dim=1)), None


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
    def __init__(self, cell_in: int, cfg: Config, sem_dim: int | None = None):
        super().__init__()
        self.use_chemberta = cfg.use_chemberta and sem_dim is not None

        self.drug_gnn = DrugGeoEncoder(
            atom_feat_dim=9, bond_feat_dim=6,
            hidden_dim=cfg.drug_hidden, z_dim=cfg.z_dim, dropout=cfg.dropout)
        self.cell_mlp = MLP(cell_in, cfg.cell_hidden, cfg.z_dim, cfg.dropout)

        if self.use_chemberta:
            self.fusion = DrugFusion(
                z_dim=cfg.z_dim, sem_dim=sem_dim, mode=cfg.fusion_mode,
                dropout=cfg.dropout, modality_dropout=cfg.modality_dropout)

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
        self.last_gate = None       # για διαγνωστικά

    def forward(self, atom_graph, bond_graph, x_cell, chem=None):
        z_geo  = self.drug_gnn(atom_graph, bond_graph)
        if self.use_chemberta:
            z_drug, w = self.fusion(z_geo, chem)
            self.last_gate = w
        else:
            z_drug = z_geo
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
# Graph cache
# ----------------------------
def build_or_load_graph_cache(cfg: Config, smiles_list: List[str]):
    os.makedirs(cfg.cache_dir, exist_ok=True)
    cache_path = os.path.join(cfg.cache_dir, cfg.graph_cache_file)

    if os.path.exists(cache_path):
        cache_dict = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache_dict["meta"].get("n") == len(smiles_list):
            print(f"Loaded Graph cache: {cache_path}")
            return cache_dict["atom_graphs"], cache_dict["bond_graphs"]
        print("Cache mismatch -> rebuilding...")

    print("Building 3D Graph cache...")
    unique_smiles  = list(set(smiles_list))
    print(f"Found {len(unique_smiles)} unique drugs. Generating 3D conformers...")
    smiles_to_graphs = {}
    failed = 0

    for i, smi in enumerate(unique_smiles):
        da, db = smiles_to_graph_3d(smi)
        smiles_to_graphs[smi] = (da, db)
        if da is None:
            failed += 1
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(unique_smiles)} | failed: {failed}")

    print("Mapping 3D graphs to full dataset...")
    atom_graphs, bond_graphs = [], []
    for smi in smiles_list:
        da, db = smiles_to_graphs[smi]
        atom_graphs.append(da)
        bond_graphs.append(db)

    torch.save({"atom_graphs": atom_graphs, "bond_graphs": bond_graphs,
                "meta": {"n": len(smiles_list)}}, cache_path)
    print(f"Saved cache: {cache_path}")
    return atom_graphs, bond_graphs


# ----------------------------
# Train / Eval / Predict
# ----------------------------
def train_one_epoch(model, loader, opt, loss_fn, device) -> float:
    model.train()
    total, n = 0.0, 0
    for atom_graph, bond_graph, x_cell, chem, y in loader:
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        x_cell     = x_cell.to(device)
        chem       = chem.to(device)
        y          = y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(atom_graph, bond_graph, x_cell, chem), y)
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
    for atom_graph, bond_graph, x_cell, chem, y in loader:
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        x_cell     = x_cell.to(device)
        chem       = chem.to(device)
        y          = y.to(device)
        yh = model(atom_graph, bond_graph, x_cell, chem)
        total += loss_fn(yh, y).item() * y.size(0); n += y.size(0)
        preds.append(yh.cpu()); targets.append(y.cpu())
    pred   = torch.cat(preds)
    target = torch.cat(targets)
    return total / max(n, 1), rmse(pred, target), pearsonr(pred, target)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for atom_graph, bond_graph, x_cell, chem, y in loader:
        yh = model(atom_graph.to(device), bond_graph.to(device),
                x_cell.to(device), chem.to(device)).cpu().view(-1)
        preds.append(yh); targets.append(y.view(-1))
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


@torch.no_grad()
def gate_statistics(model, loader, device, max_batches: int = 20):
    """ΝΕΟ: πόσο βάρος δίνει το μοντέλο σε κάθε drug modality."""
    if not getattr(model, "use_chemberta", False) or model.fusion.mode != "gate":
        return None
    model.eval()
    ws = []
    for b, (atom_graph, bond_graph, x_cell, chem, y) in enumerate(loader):
        if b >= max_batches:
            break
        model(atom_graph.to(device), bond_graph.to(device),
              x_cell.to(device), chem.to(device))
        ws.append(model.last_gate.cpu())
    if not ws:
        return None
    w = torch.cat(ws).numpy()
    return {"w_geo_mean": float(w[:, 0].mean()),
            "w_sem_mean": float(w[:, 1].mean()),
            "w_geo_std":  float(w[:, 0].std()),
            "w_sem_std":  float(w[:, 1].std())}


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



# ════════════════════════════════════════════════════════════════
# Grouped k-fold splits
# ════════════════════════════════════════════════════════════════
def make_kfold_splits(df, cfg: Config):
    """
    Επιστρέφει λίστα από (train_idx, val_idx, test_idx, info) για κάθε fold.

    Κάθε group εμφανίζεται ακριβώς μία φορά στο test και μία στο val.
    Με n_folds=10 οι αναλογίες είναι 80/10/10, ίδιες με το αρχικό setup.
    """
    from sklearn.model_selection import GroupKFold

    if cfg.split_type == "blind_drug":
        group_col = "Drug_ID" if "Drug_ID" in df.columns else "Drug"
    elif cfg.split_type == "blind_cell":
        group_col = "Cell Line_ID" if "Cell Line_ID" in df.columns else "Cell Line"
    else:
        raise ValueError("Το k-fold έχει νόημα μόνο για blind_drug / blind_cell. "
                         f"Δόθηκε: {cfg.split_type!r}")

    groups = df[group_col].astype(str).to_numpy()
    idx    = np.arange(len(df))
    k      = cfg.n_folds

    n_groups = len(set(groups))
    if n_groups < k:
        raise ValueError(f"{n_groups} groups < {k} folds")

    gkf   = GroupKFold(n_splits=k)
    parts = [te for _, te in gkf.split(idx, groups=groups)]   # k ξένα κομμάτια

    folds = []
    for i in range(k):
        test_idx = parts[i]
        val_idx  = parts[(i + 1) % k]
        taken    = np.concatenate([test_idx, val_idx])
        mask     = np.ones(len(df), dtype=bool)
        mask[taken] = False
        train_idx = idx[mask]

        g_tr = set(groups[train_idx]); g_va = set(groups[val_idx]); g_te = set(groups[test_idx])
        assert not (g_tr & g_va), f"fold {i}: overlap train/val groups"
        assert not (g_tr & g_te), f"fold {i}: overlap train/test groups"
        assert not (g_va & g_te), f"fold {i}: overlap val/test groups"
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

        folds.append((train_idx, val_idx, test_idx, {
            "fold": i, "group_col": group_col,
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "n_train_groups": len(g_tr), "n_val_groups": len(g_va),
            "n_test_groups": len(g_te),
        }))

    # κάθε group ακριβώς μία φορά στο test, σε όλα τα folds μαζί
    seen = [g for _, _, te, _ in folds for g in set(groups[te])]
    assert len(seen) == len(set(seen)) == n_groups, \
        "Τα test folds δεν καλύπτουν ακριβώς μία φορά κάθε group!"
    print(f"[k-fold] {k} folds πάνω σε {n_groups} {group_col} — "
          f"κάθε group μία φορά στο test")
    return folds


# ════════════════════════════════════════════════════════════════
# Προεπεξεργασία ανά fold (στατιστικά ΜΟΝΟ από train)
# ════════════════════════════════════════════════════════════════
def preprocess_fold(df, train_idx, cfg, top_k: int = 1000):
    rng         = np.random.default_rng(cfg.seed)
    subset_size = min(10_000, len(train_idx))
    subset_idx  = rng.choice(train_idx, size=subset_size, replace=False)
    subset_expr = np.array(df.iloc[subset_idx]["Cell Line"].tolist(), dtype=np.float32)
    gene_var    = np.var(subset_expr, axis=0)
    top_indices = np.sort(np.argsort(gene_var)[-top_k:])
    del subset_expr

    full_expr = df["Cell Line"].tolist()
    n         = len(df)
    cell_expr = np.zeros((n, top_k), dtype=np.float32)
    BS = 10_000
    for i in range(0, n, BS):
        batch = np.array(full_expr[i:i + BS], dtype=np.float32)
        cell_expr[i:i + BS] = batch[:, top_indices]
    del full_expr
    gc.collect()

    tr_mean = cell_expr[train_idx].mean(axis=0, keepdims=True)
    tr_std  = cell_expr[train_idx].std(axis=0,  keepdims=True)
    tr_std[tr_std < 1e-8] = 1.0
    cell_expr = (cell_expr - tr_mean) / tr_std
    return cell_expr, top_indices


# ════════════════════════════════════════════════════════════════
# Ένα fold
# ════════════════════════════════════════════════════════════════
def run_one_fold(fold_i, train_idx, val_idx, test_idx, info,
                 df, atom_graphs, bond_graphs, chem_raw, y,
                 cfg, base_dir, device, group_name):
    import copy

    fold_dir = os.path.join(base_dir, f"fold{fold_i:02d}")
    os.makedirs(fold_dir, exist_ok=True)

    if cfg.same_init_every_fold:
        seed_everything(cfg.seed)
    else:
        seed_everything(cfg.seed + fold_i)

    print("\n" + "─" * 60)
    print(f"FOLD {fold_i + 1}/{cfg.n_folds}   "
          f"train={info['n_train']:,} ({info['n_train_groups']} groups)  "
          f"val={info['n_val']:,} ({info['n_val_groups']})  "
          f"test={info['n_test']:,} ({info['n_test_groups']})")
    print("─" * 60)

    cell_expr, _ = preprocess_fold(df, train_idx, cfg)

    if cfg.use_chemberta:
        ch_mean = chem_raw[train_idx].mean(axis=0, keepdims=True)
        ch_std  = chem_raw[train_idx].std(axis=0,  keepdims=True)
        ch_std[ch_std < 1e-8] = 1.0
        chem_emb = (chem_raw - ch_mean) / ch_std
        sem_dim  = chem_emb.shape[1]
    else:
        chem_emb, sem_dim = None, None

    wb = None
    if cfg.use_wandb and _WANDB_AVAILABLE:
        wb = wandb.init(
            project=cfg.wandb_project, entity=cfg.wandb_entity,
            group=group_name, job_type="fold",
            name=f"{group_name}_fold{fold_i:02d}",
            mode=cfg.wandb_mode, dir=fold_dir, reinit=True,
            config={**cfg.__dict__, **info, "fold_dir": fold_dir},
            tags=[cfg.split_type, f"fold{fold_i:02d}",
                  "chemberta" if cfg.use_chemberta else "nochem"],
        )

    def make_loader(idx, shuffle):
        ds = DrugResGraphDataset(
            [atom_graphs[i] for i in idx], [bond_graphs[i] for i in idx],
            cell_expr[idx], chem_emb[idx] if chem_emb is not None else None, y[idx])
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=cfg.num_workers)

    train_loader = make_loader(train_idx, True)
    val_loader   = make_loader(val_idx,   False)
    test_loader  = make_loader(test_idx,  False)

    model   = DrugResponsePredictor(cell_in=cell_expr.shape[1], cfg=cfg,
                                    sem_dim=sem_dim).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                               weight_decay=cfg.weight_decay)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                         factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    best_val_rmse, best_epoch, pat = float("inf"), -1, 0
    history   = []
    best_path = os.path.join(fold_dir, cfg.best_ckpt)

    for epoch in range(1, cfg.epochs + 1):
        tr_loss                   = train_one_epoch(model, train_loader, opt, loss_fn, device)
        val_loss, val_rmse, val_p = eval_epoch(model, val_loader, loss_fn, device)
        sched.step(val_loss)

        print(f"  [f{fold_i:02d}] ep {epoch:02d}/{cfg.epochs} | "
              f"train={tr_loss:.4f} | val={val_loss:.4f} | "
              f"RMSE={val_rmse:.4f} | PCC={val_p:.4f}")

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
                        "val_rmse": val_rmse, "val_pearson": val_p,
                        "lr": opt.param_groups[0]["lr"]})

        improved = val_rmse < best_val_rmse - cfg.min_delta
        if improved:
            best_val_rmse, best_epoch, pat = val_rmse, epoch, 0
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__}, best_path)
        else:
            pat += 1

        if wb:
            wb.log({"epoch": epoch, "train/loss": tr_loss, "val/loss": val_loss,
                    "val/rmse": val_rmse, "val/pearson": val_p,
                    "lr": opt.param_groups[0]["lr"], "patience_counter": pat,
                    "best_val_rmse": best_val_rmse}, step=epoch)

        if not improved and pat >= cfg.patience:
            print(f"  [f{fold_i:02d}] early stop @ {epoch}")
            break

    with open(os.path.join(fold_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    save_learning_plots(history, fold_dir)

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)

    _, test_rmse, test_pearson = eval_epoch(model, test_loader, loss_fn, device)
    gstats = gate_statistics(model, test_loader, device)

    print(f"  [f{fold_i:02d}] TEST RMSE={test_rmse:.4f}  PCC={test_pearson:.4f}"
          + (f"  | w_sem={gstats['w_sem_mean']:.3f}" if gstats else ""))

    y_pred, y_true = predict(model, test_loader, device)
    save_pred_scatter(y_true, y_pred, fold_dir, tag="test")
    np.save(os.path.join(fold_dir, "test_predictions.npy"), y_pred)
    np.save(os.path.join(fold_dir, "test_targets.npy"),     y_true)

    res = {**info,
           "best_epoch": int(best_epoch),
           "n_epochs_run": len(history),
           "best_val_rmse": float(best_val_rmse),
           "best_val_pearson": float(history[best_epoch - 1]["val_pearson"]),
           "test_rmse": float(test_rmse),
           "test_pearson": float(test_pearson)}
    if gstats:
        res.update(gstats)

    with open(os.path.join(fold_dir, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)

    if wb:
        wb.summary.update({f"test/{k}": v for k, v in
                           {"rmse": test_rmse, "pearson": test_pearson}.items()})
        wb.summary.update({"best/epoch": best_epoch,
                           "best/val_rmse": best_val_rmse})
        if gstats:
            wb.summary.update({f"gate/{k}": v for k, v in gstats.items()})
        wb.finish()

    del cell_expr, chem_emb, model, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# ════════════════════════════════════════════════════════════════
# Συγκεντρωτικά
# ════════════════════════════════════════════════════════════════
def summarise(results, cfg, base_dir, group_name):
    keys = ["test_rmse", "test_pearson", "best_val_rmse", "best_epoch"]
    if any("w_sem_mean" in r for r in results):
        keys += ["w_sem_mean", "w_geo_mean"]

    agg = {}
    for k in keys:
        vals = np.array([r[k] for r in results if k in r], dtype=float)
        if len(vals) == 0:
            continue
        agg[f"{k}_mean"] = float(vals.mean())
        agg[f"{k}_std"]  = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        agg[f"{k}_min"]  = float(vals.min())
        agg[f"{k}_max"]  = float(vals.max())

    summary = {"run_group": group_name, "split_type": cfg.split_type,
               "use_chemberta": cfg.use_chemberta,
               "fusion_mode": cfg.fusion_mode if cfg.use_chemberta else None,
               "n_folds_run": len(results), "seed": cfg.seed,
               "aggregate": agg, "per_fold": results}

    with open(os.path.join(base_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(base_dir, "per_fold.csv"), "w", newline="") as f:
        cols = sorted({c for r in results for c in r})
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(results)

    print("\n" + "=" * 68)
    print(f"ΣΥΓΚΕΝΤΡΩΤΙΚΑ — {len(results)} folds — "
          f"{cfg.split_type}, chemberta={cfg.use_chemberta}")
    print("=" * 68)
    print(f"{'fold':>5}  {'test RMSE':>10}  {'test PCC':>9}  {'best ep':>8}")
    for r in results:
        print(f"{r['fold']:>5}  {r['test_rmse']:>10.4f}  "
              f"{r['test_pearson']:>9.4f}  {r['best_epoch']:>8d}")
    print("-" * 68)
    print(f"{'mean':>5}  {agg['test_rmse_mean']:>10.4f}  {agg['test_pearson_mean']:>9.4f}")
    print(f"{'std':>5}  {agg['test_rmse_std']:>10.4f}  {agg['test_pearson_std']:>9.4f}")
    print(f"{'min':>5}  {agg['test_rmse_min']:>10.4f}  {agg['test_pearson_min']:>9.4f}")
    print(f"{'max':>5}  {agg['test_rmse_max']:>10.4f}  {agg['test_pearson_max']:>9.4f}")
    print("=" * 68)
    print(f"\nΓΙΑ ΤΗ ΔΙΑΤΡΙΒΗ:  RMSE = {agg['test_rmse_mean']:.3f} ± "
          f"{agg['test_rmse_std']:.3f}   "
          f"PCC = {agg['test_pearson_mean']:.3f} ± {agg['test_pearson_std']:.3f}")
    print(f"Αποθηκεύτηκε: {base_dir}")

    if cfg.use_wandb and _WANDB_AVAILABLE:
        wb = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity,
                        group=group_name, job_type="summary",
                        name=f"{group_name}_SUMMARY", mode=cfg.wandb_mode,
                        dir=base_dir, reinit=True,
                        config={**cfg.__dict__, "n_folds_run": len(results)},
                        tags=[cfg.split_type, "summary",
                              "chemberta" if cfg.use_chemberta else "nochem"])
        wb.summary.update(agg)
        tbl = wandb.Table(columns=["fold", "test_rmse", "test_pearson", "best_epoch"],
                          data=[[r["fold"], r["test_rmse"], r["test_pearson"],
                                 r["best_epoch"]] for r in results])
        wb.log({"per_fold": tbl})
        wb.finish()
    return summary


# ----------------------------
# Main
# ----------------------------
def main() -> None:
    cfg = Config()

    # ── ΡΥΘΜΙΣΕΙΣ ──────────────────────────────────────────────────
    cfg.split_type    = "blind_drug"    # "blind_drug" | "blind_cell"
    cfg.use_chemberta = False           # τρέξε δύο φορές: False, μετά True
    cfg.n_folds       = 10
    cfg.folds_to_run  = ()              # () = όλα· (0,1,2) για γρήγορη δοκιμή
    # ──────────────────────────────────────────────────────────────

    _this_file = os.path.abspath(__file__)
    _proj_root = os.path.dirname(os.path.dirname(os.path.dirname(_this_file)))
    cfg.cache_dir   = os.path.join(_proj_root, "cache")
    cfg.results_dir = os.path.join(_proj_root, "results", "3d_kfold")

    chem_tag   = "chem" if cfg.use_chemberta else "nochem"
    group_name = (f"{cfg.run_tag}_{cfg.split_type}_{chem_tag}_"
                  f"k{cfg.n_folds}_s{cfg.seed}")
    if not cfg.wandb_group:
        cfg.wandb_group = group_name

    base_dir = os.path.join(cfg.results_dir,
                            f"{group_name}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(base_dir, exist_ok=True)
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)

    print(f"Project root : {_proj_root}")
    print(f"Base dir     : {base_dir}")
    print(f"Split        : {cfg.split_type}   folds={cfg.n_folds}")
    print(f"ChemBERTa    : {cfg.use_chemberta}  (fusion={cfg.fusion_mode})")
    print(f"Device       : {device}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}")

    # ── Δεδομένα: ΜΙΑ φορά για όλα τα folds ────────────────────────
    print("\nLoading FULL GDSC1 dataset...")
    df = DrugRes(name=cfg.dataset_name).get_data()
    print(f"Total pairs: {len(df):,}")

    print("Filtering drugs that cannot be parsed into 3D graphs...")
    valid = {s for s in df["Drug"].unique()
             if all(g is not None for g in smiles_to_graph_3d(s))}
    n0 = len(df)
    df = df[df["Drug"].isin(valid)].copy().reset_index(drop=True)
    print(f"Removed {n0 - len(df)} pairs | Remaining: {len(df):,} | "
          f"drugs: {df['Drug'].nunique()}")

    smiles = df["Drug"].astype(str).tolist()
    atom_graphs, bond_graphs = build_or_load_graph_cache(cfg, smiles)
    chem_raw = build_or_load_chemberta_cache(cfg, smiles) if cfg.use_chemberta else None
    y = df["Y"].astype(float).to_numpy()

    folds = make_kfold_splits(df, cfg)
    todo  = list(cfg.folds_to_run) if cfg.folds_to_run else list(range(cfg.n_folds))

    save_cfg_yaml(cfg.__dict__, os.path.join(base_dir, "cfg.yaml"))

    results = []
    t0 = time.time()
    for i in todo:
        train_idx, val_idx, test_idx, info = folds[i]
        res = run_one_fold(i, train_idx, val_idx, test_idx, info,
                           df, atom_graphs, bond_graphs, chem_raw, y,
                           cfg, base_dir, device, group_name)
        results.append(res)
        done, left = len(results), len(todo) - len(results)
        per = (time.time() - t0) / done
        print(f"  [πρόοδος] {done}/{len(todo)} folds  |  "
              f"~{per/60:.1f} λεπτά/fold  |  απομένουν ~{per*left/60:.0f} λεπτά")
        with open(os.path.join(base_dir, "partial_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    summarise(results, cfg, base_dir, group_name)


if __name__ == "__main__":
    main()
