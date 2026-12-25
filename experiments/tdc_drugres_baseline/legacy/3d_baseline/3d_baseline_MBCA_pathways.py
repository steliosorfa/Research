from __future__ import annotations

import os
import json
import random
import time
import csv
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem
from tdc.multi_pred import DrugRes

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch_geometric.nn import BatchNorm
from torch_geometric.utils import to_dense_batch

import wandb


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
    run_tag: str = "reactome_pathA_text_pathB"   # used in results dir
    dataset_name: str = "GDSC1"

    # ── Split strategy ──────────────────────────────────────────────
    # Options: "random" | "blind_drug" | "blind_cell"
    split_type: str = "random"

    # Ratios: 80 / 10 / 10
    test_size: float = 0.10
    val_size: float = 0.111       # 0.111 * 0.9 ≈ 0.10 overall

    # Model dims
    z_dim: int = 128
    drug_hidden: int = 256
    cell_hidden: int = 512
    dropout: float = 0.4

    # Training — unified across all models
    seed: int = 44
    batch_size: int = 256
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
    graph_cache_file: str = "gdsc1_geognn_3d_v1.pt"
    results_dir: str = ""
    best_ckpt: str = "best_model.pt"

    # MBCA
    mbca_d_model:  int = 64
    mbca_heads:    int = 4

    # ── NEW: cell encoder (Αρχιτεκτονική 1) ─────────────────────────
    use_text:        bool  = True    # FiLM με τα Reactome text embeddings (False -> learned ID)
    use_raw:         bool  = True    # Δρόμος Β (PCA όλων των γονιδίων -> raw tokens)
    units_per_pw:    int   = 4       # k νευρώνες ανά pathway στο masked layer
    n_pcs:           int   = 256     # κύριες συνιστώσες για τον Δρόμο Β (fit μόνο στις train cell lines)
    raw_hidden:      int   = 128
    raw_tokens:      int   = 2       # R
    branch_dropout:  float = 0.3     # πιθανότητα να «κρυφτούν» τα raw tokens στο training
    gene_dropout:    float = 0.1     # input dropout στα γονίδια του Δρόμου Α
    cell_dropout:    float = 0.1     # dropout μέσα στον cell encoder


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


# ----------------------------
# Dataset
# ----------------------------
class DrugResGraphDataset(Dataset):
    """CHANGED: επιστρέφει τον δείκτη της cell line (γραμμή του X_cells), όχι το διάνυσμα expression."""
    def __init__(self, atom_graphs, bond_graphs, cell_idx, y):
        self.atom_graphs = atom_graphs
        self.bond_graphs = bond_graphs
        self.cell_idx    = cell_idx
        self.y           = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (self.atom_graphs[idx], self.bond_graphs[idx],
                torch.tensor(self.cell_idx[idx], dtype=torch.long),
                torch.tensor(self.y[idx], dtype=torch.float32).view(1))


# ----------------------------
# NEW: Cell encoder (Αρχιτεκτονική 1)
# ----------------------------
class SparsePathwayLayer(nn.Module):
    """
    Δρόμος Α: κάθε pathway p έχει k νευρώνες που βλέπουν ΜΟΝΟ τα γονίδια του p.
        h[b, p, j] = GELU( Σ_{g ∈ p} W[(p,g), j] · x[b, g] + bias[p, j] )
    Υλοποίηση sparse: ένα βάρος ανά ζεύγος (pathway, γονίδιο), όχι dense πίνακας P·k × G.
    Input : x [B, G_A]      Output: h [B, P, k]
    """
    def __init__(self, pathway_mask: torch.Tensor, k: int):
        super().__init__()
        P = pathway_mask.size(0)
        p_idx, g_idx = pathway_mask.nonzero(as_tuple=True)          # ζεύγη (pathway, γονίδιο)
        n_per_p = pathway_mask.sum(1).clamp(min=1)                   # [P]
        self.register_buffer("p_idx", p_idx)
        self.register_buffer("g_idx", g_idx)
        self.P, self.k = P, k
        # αρχικοποίηση ~ N(0, 1/n_p): κάθε νευρώνας ξεκινά με έξοδο ~ μοναδιαίας κλίμακας
        self.W    = nn.Parameter(torch.randn(len(p_idx), k) / n_per_p[p_idx].sqrt().unsqueeze(1))
        self.bias = nn.Parameter(torch.zeros(P, k))

    def forward(self, x):                                            # [B, G_A]
        contrib = x[:, self.g_idx].unsqueeze(-1) * self.W            # [B, E, k]
        out = x.new_zeros(x.size(0), self.P, self.k)
        out.index_add_(1, self.p_idx, contrib)                       # Σ ανά pathway
        return F.gelu(out + self.bias)                               # [B, P, k]


class CellEncoder(nn.Module):
    """
    Δρόμος Α : masked layer (Reactome) -> U·h_p -> FiLM με το text embedding t_p -> P tokens
    Δρόμος Β : PCA(όλα τα γονίδια) -> MLP -> R raw tokens  (branch dropout στο training)
    Έξοδος   : tokens [B, P(+R), d], mask [B, P(+R)] (True = πραγματικό token)
    """
    def __init__(self, X_path, X_pca, pathway_mask, text_emb, cfg: Config):
        super().__init__()
        d = cfg.mbca_d_model
        P = pathway_mask.size(0)
        self.P, self.use_text, self.use_raw = P, cfg.use_text, cfg.use_raw
        self.branch_dropout = cfg.branch_dropout

        # δεδομένα ανά cell line (z-scored), πάνε στη GPU μαζί με το μοντέλο
        self.register_buffer("X_path", X_path)                       # [C, G_A]
        self.gene_drop = nn.Dropout(cfg.gene_dropout)

        # ── Δρόμος Α ──
        self.pw_layer = SparsePathwayLayer(pathway_mask, cfg.units_per_pw)
        self.U        = nn.Linear(cfg.units_per_pw, d)               # κοινό για όλα τα pathways

        if self.use_text:
            self.register_buffer("T", text_emb)                      # [P, 768], centered + normalized
            self.W_gamma = nn.Linear(text_emb.size(1), d)
            self.W_beta  = nn.Linear(text_emb.size(1), d)
            nn.init.zeros_(self.W_gamma.weight); nn.init.zeros_(self.W_gamma.bias)   # γ = 1 στην αρχή
            self.delta = nn.Parameter(torch.zeros(P, d))             # learned διόρθωση πάνω στο text
        else:
            self.pw_id = nn.Parameter(torch.randn(P, d) * 0.02)      # learned ID (ablation χωρίς text)
        self.ln_pw = nn.LayerNorm(d)

        # ── Δρόμος Β ──
        if self.use_raw:
            self.register_buffer("X_pca", X_pca)                     # [C, n_pcs]
            self.R = cfg.raw_tokens
            self.raw_mlp = nn.Sequential(
                nn.Linear(X_pca.size(1), cfg.raw_hidden), nn.LayerNorm(cfg.raw_hidden), nn.GELU(),
                nn.Dropout(cfg.cell_dropout), nn.Linear(cfg.raw_hidden, self.R * d))
            self.ln_raw = nn.LayerNorm(d)

        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)       # 0 = pathway, 1 = raw
        self.drop     = nn.Dropout(cfg.cell_dropout)

    def forward(self, cell_ids):                                     # [Bu] δείκτες cell lines
        # ── Δρόμος Α ──
        x  = self.gene_drop(self.X_path[cell_ids])                   # [Bu, G_A]
        h  = self.pw_layer(x)                                        # [Bu, P, k]
        a  = self.U(h)                                               # [Bu, P, d]
        if self.use_text:
            gamma = 1.0 + self.W_gamma(self.T)                       # [P, d]
            beta  = self.W_beta(self.T) + self.delta                 # [P, d]
            tok_p = gamma.unsqueeze(0) * a + beta.unsqueeze(0)
        else:
            tok_p = a + self.pw_id.unsqueeze(0)
        tok_p = self.drop(self.ln_pw(tok_p)) + self.type_emb[0]
        mask  = torch.ones(tok_p.shape[:2], dtype=torch.bool, device=tok_p.device)

        if not self.use_raw:
            return tok_p, mask

        # ── Δρόμος Β ──
        r = self.raw_mlp(self.X_pca[cell_ids]).view(-1, self.R, tok_p.size(-1))   # [Bu, R, d]
        r = self.drop(self.ln_raw(r)) + self.type_emb[1]
        r_mask = torch.ones(r.shape[:2], dtype=torch.bool, device=r.device)
        if self.training and self.branch_dropout > 0:
            keep = torch.rand(r.size(0), 1, device=r.device) >= self.branch_dropout
            r_mask = r_mask & keep                                   # κρύβει ΟΛΑ τα raw tokens του κυττάρου
        return torch.cat([tok_p, r], dim=1), torch.cat([mask, r_mask], dim=1)


# ----------------------------
# Geometric Drug Encoder (A2A + B2B GINE) — UNCHANGED
# ----------------------------
class DrugGeoEncoder(nn.Module):
    def __init__(self, atom_feat_dim: int, bond_feat_dim: int,
                 hidden_dim: int, d_model: int, dropout: float):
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

        self.dropout   = nn.Dropout(dropout)
        self.proj_atom = nn.Linear(hidden_dim, d_model)
        self.proj_bond = nn.Linear(hidden_dim, d_model)

    def forward(self, atom_graph, bond_graph):
        # A2A
        xa = self.atom_proj(atom_graph.x)
        ea = self.edge_proj_a(atom_graph.edge_attr)
        xa = self.dropout(F.relu(self.bn1(self.gin1(xa, atom_graph.edge_index, ea))))
        xa = self.dropout(F.relu(self.bn2(self.gin2(xa, atom_graph.edge_index, ea))))
        atom_tokens, atom_mask = to_dense_batch(xa, atom_graph.batch)
        atom_tokens = self.proj_atom(atom_tokens)

        # B2B
        xb = self.bond_node_proj(bond_graph.x)
        eb = self.edge_proj_b(bond_graph.edge_attr)
        xb = self.dropout(F.relu(self.bn_b(self.gin_b1(xb, bond_graph.edge_index, eb))))
        xb = self.dropout(F.relu(self.bn_b2(self.gin_b2(xb, bond_graph.edge_index, eb))))
        bond_tokens, bond_mask = to_dense_batch(xb, bond_graph.batch)
        bond_tokens = self.proj_bond(bond_tokens)

        return atom_tokens, atom_mask, bond_tokens, bond_mask


# ----------------------------
# MBCA — UNCHANGED
# ----------------------------
class MBCABlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout, ff_mult=2):
        super().__init__()
        self.d2c = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.c2d = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ln_d1, self.ln_d2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ln_c1, self.ln_c2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn_d = nn.Sequential(nn.Linear(d_model, d_model*ff_mult), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(d_model*ff_mult, d_model))
        self.ffn_c = nn.Sequential(nn.Linear(d_model, d_model*ff_mult), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(d_model*ff_mult, d_model))

    def forward(self, drug_tok, drug_mask, cell_tok, cell_mask, return_attn=False):
        drug_kp = ~drug_mask if drug_mask is not None else None
        cell_kp = ~cell_mask if cell_mask is not None else None

        d_upd, attn_d2c = self.d2c(
            drug_tok, cell_tok, cell_tok,
            key_padding_mask=cell_kp,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        drug_tok = self.ln_d1(drug_tok + d_upd)
        drug_tok = self.ln_d2(drug_tok + self.ffn_d(drug_tok))

        c_upd, attn_c2d = self.c2d(
            cell_tok, drug_tok, drug_tok,
            key_padding_mask=drug_kp,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        cell_tok = self.ln_c1(cell_tok + c_upd)
        cell_tok = self.ln_c2(cell_tok + self.ffn_c(cell_tok))

        if return_attn:
            return drug_tok, cell_tok, {"d2c": attn_d2c, "c2d": attn_c2d}
        return drug_tok, cell_tok


def masked_mean(tokens, mask):
    if mask is None:
        return tokens.mean(dim=1)
    m = mask.float().unsqueeze(-1)
    return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)


# ----------------------------
# Model
# ----------------------------
class DrugResponsePredictor(nn.Module):
    def __init__(self, cfg: Config, X_path, X_pca, pathway_mask, text_emb):
        super().__init__()
        d_model = cfg.mbca_d_model

        self.drug_gnn = DrugGeoEncoder(
            atom_feat_dim=9, bond_feat_dim=6,
            hidden_dim=cfg.drug_hidden, d_model=d_model, dropout=cfg.dropout)

        # CHANGED: PathwayCellTokenizer -> CellEncoder
        self.cell_encoder = CellEncoder(X_path, X_pca, pathway_mask, text_emb, cfg)

        self.mbca_atom = MBCABlock(d_model, cfg.mbca_heads, cfg.dropout)
        self.mbca_bond = MBCABlock(d_model, cfg.mbca_heads, cfg.dropout)

        fused_dim = d_model * 4
        self.head = nn.Sequential(
            nn.Linear(fused_dim, cfg.z_dim),
            nn.BatchNorm1d(cfg.z_dim), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.z_dim, cfg.z_dim // 2),
            nn.BatchNorm1d(cfg.z_dim // 2), nn.ReLU(),
            nn.Linear(cfg.z_dim // 2, 1),
        )

    def encode_cells(self, cell_idx):
        """NEW: ο cell encoder τρέχει μία φορά ανά ΜΟΝΑΔΙΚΗ cell line του batch."""
        uniq, inv = torch.unique(cell_idx, return_inverse=True)
        tok_u, mask_u = self.cell_encoder(uniq)
        return tok_u[inv], mask_u[inv]

    def forward(self, atom_graph, bond_graph, cell_idx):
        atom_tok, atom_m, bond_tok, bond_m = self.drug_gnn(atom_graph, bond_graph)
        cell_tok, cell_m                   = self.encode_cells(cell_idx)

        atom_upd, cell_from_atom = self.mbca_atom(atom_tok, atom_m, cell_tok, cell_m)
        bond_upd, cell_from_bond = self.mbca_bond(bond_tok, bond_m, cell_tok, cell_m)

        h_atom   = masked_mean(atom_upd,       atom_m)
        h_bond   = masked_mean(bond_upd,       bond_m)
        h_cell_a = masked_mean(cell_from_atom, cell_m)
        h_cell_b = masked_mean(cell_from_bond, cell_m)

        return self.head(torch.cat([h_atom, h_cell_a, h_bond, h_cell_b], dim=1))

    @torch.no_grad()
    def forward_with_attention(self, atom_graph, bond_graph, cell_idx):
        self.eval()
        atom_tok, atom_m, bond_tok, bond_m = self.drug_gnn(atom_graph, bond_graph)
        cell_tok, cell_m                   = self.encode_cells(cell_idx)

        atom_upd, cell_from_atom, attn_atom = self.mbca_atom(
            atom_tok, atom_m, cell_tok, cell_m, return_attn=True)
        bond_upd, cell_from_bond, attn_bond = self.mbca_bond(
            bond_tok, bond_m, cell_tok, cell_m, return_attn=True)

        h_atom   = masked_mean(atom_upd,       atom_m)
        h_bond   = masked_mean(bond_upd,       bond_m)
        h_cell_a = masked_mean(cell_from_atom, cell_m)
        h_cell_b = masked_mean(cell_from_bond, cell_m)
        y_hat    = self.head(torch.cat([h_atom, h_cell_a, h_bond, h_cell_b], dim=1))

        return y_hat, {
            "atom_branch": attn_atom,   # {"d2c": [B,H,N_a,T], "c2d": [B,H,T,N_a]},  T = P (+R)
            "bond_branch": attn_bond,
            "atom_mask":   atom_m,
            "bond_mask":   bond_m,
        }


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
def build_or_load_graph_cache(cfg: Config, smiles_list):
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
# Train / Eval / Predict — UNCHANGED (το 3ο στοιχείο του batch είναι πλέον cell_idx)
# ----------------------------
def train_one_epoch(model, loader, opt, loss_fn, device) -> float:
    model.train()
    total, n, skipped = 0.0, 0, 0
    for step, (atom_graph, bond_graph, cell_idx, y) in enumerate(loader):
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        cell_idx   = cell_idx.to(device)
        y          = y.to(device)
        opt.zero_grad(set_to_none=True)

        out = model(atom_graph, bond_graph, cell_idx)
        if not torch.isfinite(out).all():
            bad_w = [nm for nm, p in model.named_parameters() if not torch.isfinite(p).all()]
            raise RuntimeError(f"[NaN] στην έξοδο, step {step}. Χαλασμένα βάρη: {bad_w[:10]}")

        loss = loss_fn(out, y)
        loss.backward()

        bad_g = [nm for nm, p in model.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
        if bad_g:
            skipped += 1
            if skipped <= 3:
                print(f"  [NaN grad] step {step}: {bad_g[:10]}")
            opt.zero_grad(set_to_none=True)
            continue                                   # δεν κάνουμε step με χαλασμένα gradients

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        total += loss.item() * y.size(0); n += y.size(0)

    if skipped:
        print(f"  ⚠ παραλείφθηκαν {skipped} batches με NaN gradients")
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    total, n = 0.0, 0
    preds, targets = [], []
    for atom_graph, bond_graph, cell_idx, y in loader:
        atom_graph = atom_graph.to(device)
        bond_graph = bond_graph.to(device)
        cell_idx   = cell_idx.to(device)
        y          = y.to(device)
        yh = model(atom_graph, bond_graph, cell_idx)
        total += loss_fn(yh, y).item() * y.size(0); n += y.size(0)
        preds.append(yh.cpu()); targets.append(y.cpu())
    pred   = torch.cat(preds)
    target = torch.cat(targets)
    return total / max(n, 1), rmse(pred, target), pearsonr(pred, target)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for atom_graph, bond_graph, cell_idx, y in loader:
        yh = model(atom_graph.to(device), bond_graph.to(device),
                   cell_idx.to(device)).cpu().view(-1)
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


def short(name: str, n: int = 45) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def create_pathway_mask(gmt_file_path, gdsc_gene_symbols):
    # 1. Load pathways from GMT file (format: name \t id \t gene1 \t gene2 \t ...)
    pathways = {}
    with open(gmt_file_path, "r") as f:
        for row in csv.reader(f, delimiter="\t"):
            pathways[row[0]] = set(row[2:])

    # 2. Union of all pathway-member genes
    all_pathway_genes = set().union(*pathways.values())

    # 3. Keep the INDICES and SYMBOLS of pathway-member genes, in original expression-vector order
    kept_indices = [i for i, g in enumerate(gdsc_gene_symbols) if g in all_pathway_genes]
    kept_genes   = [gdsc_gene_symbols[i] for i in kept_indices]

    num_genes, num_pathways = len(kept_genes), len(pathways)
    print(f"Loaded {num_pathways} pathways.")
    print(f"Kept {num_genes} / {len(gdsc_gene_symbols)} genes with pathway membership.")

    # 4. Build [P, G] float mask
    pathway_mask  = torch.zeros((num_pathways, num_genes), dtype=torch.float32)
    pathway_names = list(pathways.keys())
    gene_to_col   = {g: j for j, g in enumerate(kept_genes)}
    for i, pw_name in enumerate(pathway_names):
        for gene in pathways[pw_name]:
            j = gene_to_col.get(gene)
            if j is not None:
                pathway_mask[i, j] = 1.0

    return kept_indices, kept_genes, pathway_mask, pathway_names


# ----------------------------
# Main
# ----------------------------
def main() -> None:
    cfg = Config()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)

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

    wandb.init(project="drp-reactome", name=run_id, group=cfg.split_type,
           config=cfg.__dict__, dir=run_dir)

    device  = torch.device(cfg.device)

    print(f"Project root : {_proj_root}")
    print(f"Run dir      : {run_dir}")
    print(f"Split        : {cfg.split_type}")

    # 1. Load data
    print("Loading FULL GDSC1 dataset...")
    data = DrugRes(name=cfg.dataset_name)
    df   = data.get_data()
    print(f"Total pairs: {len(df):,}")

    # 2. Filter drugs that fail 3D generation
    print("Filtering drugs that cannot be parsed into 3D graphs...")
    unique_smiles = df["Drug"].unique()
    valid_smiles  = set()
    for smi in unique_smiles:
        da, db = smiles_to_graph_3d(smi)
        if da is not None and db is not None:
            valid_smiles.add(smi)
    initial_len = len(df)
    df = df[df["Drug"].isin(valid_smiles)].copy()
    df.reset_index(drop=True, inplace=True)
    print(f"Removed {initial_len - len(df)} pairs | Remaining: {len(df):,}")

    # 3. Unified split
    train_idx, val_idx, test_idx = make_splits(df, cfg)

    # 4. Reactome pathways + text embeddings
    gene_symbols  = list(data.get_gene_symbols())
    GMT_PATH      = os.path.join(_proj_root, "cache", "reactome", "reactome_filtered.symbols.gmt")
    TEXT_EMB_PATH = os.path.join(_proj_root, "cache", "reactome", "reactome_text_emb.pt")

    pt_data          = torch.load(TEXT_EMB_PATH, map_location="cpu", weights_only=False)
    pt_pathway_names = pt_data["pathway_names"]

    kept_indices, kept_genes, pathway_mask, pathway_names = create_pathway_mask(GMT_PATH, gene_symbols)
    assert pathway_names == pt_pathway_names, (
        f"Mismatch στη σειρά pathways: GMT={len(pathway_names)}, .pt={len(pt_pathway_names)}")

    # 5. Text embeddings: αφαίρεση μέσου όρου + κανονικοποίηση (τονίζει τις διαφορές μεταξύ pathways)
    text_emb = pt_data["emb"].float()
    text_emb = F.normalize(text_emb - text_emb.mean(dim=0, keepdim=True), dim=1)   # [P, 768]

    # 6. Expression ΑΝΑ CELL LINE (όχι ανά ζεύγος) + δείκτης cell_idx ανά ζεύγος
    cell_ids = df["Cell Line_ID"].astype(str).to_numpy()
    uniq_cell_ids, first_row, cell_idx = np.unique(cell_ids, return_index=True, return_inverse=True)
    X_cells = np.array(df["Cell Line"].iloc[first_row].tolist(), dtype=np.float32)   # [C, 17737]
    assert X_cells.shape[1] == len(gene_symbols), "expression length != gene symbols"
    print(f"Cell lines: {len(uniq_cell_ids)} | expression matrix {X_cells.shape}")

    # 7. z-score με στατιστικά από τις ΜΟΝΑΔΙΚΕΣ train cell lines
    train_cells = np.unique(cell_idx[train_idx])
    tr_mean = X_cells[train_cells].mean(axis=0, keepdims=True)
    tr_std  = X_cells[train_cells].std(axis=0,  keepdims=True)
    tr_std[tr_std < 1e-8] = 1.0
    X_cells = (X_cells - tr_mean) / tr_std
    print(f"Train cell lines (για στατιστικά): {len(train_cells)}")

    # 8. Δρόμος Α: μόνο τα γονίδια των pathways
    X_path = X_cells[:, np.array(kept_indices)]                                       # [C, 8805]

    # 9. Δρόμος Β: PCA όλων των γονιδίων, fit ΜΟΝΟ στις train cell lines
    n_pcs = min(cfg.n_pcs, len(train_cells) - 1)
    _, S, Vt = np.linalg.svd(X_cells[train_cells], full_matrices=False)  # train mean = 0 μετά το z-score
    components = Vt[:n_pcs]                                                           # [n_pcs, 17737]
    X_pca = X_cells @ components.T                                                    # [C, n_pcs]
    pc_std = X_pca[train_cells].std(axis=0, keepdims=True); pc_std[pc_std < 1e-8] = 1.0
    X_pca = X_pca / pc_std
    expl = float((S[:n_pcs] ** 2).sum() / (S ** 2).sum())
    print(f"PCA: {n_pcs} components, explained variance (train) = {expl:.1%}")

    # Save meta
    torch.save({"kept_indices": np.array(kept_indices), "kept_genes": kept_genes,
                "train_mean": tr_mean, "train_std": tr_std,
                "pca_components": components, "pc_std": pc_std,
                "cell_line_ids": uniq_cell_ids, "pathway_mask": pathway_mask,
                "pathway_names": pathway_names, "gmt_path": GMT_PATH,
                "text_emb_path": TEXT_EMB_PATH},
               os.path.join(run_dir, "gdsc1_reactome_meta.pt"))

    # 10. Drug graphs (3D)
    smiles = df["Drug"].astype(str).tolist()
    atom_graphs, bond_graphs = build_or_load_graph_cache(cfg, smiles)

    # 11. Target — raw ln(IC50), no normalization
    y = df["Y"].astype(float).to_numpy()

    # 12. Datasets & loaders
    def make_loader(idx, shuffle):
        ds = DrugResGraphDataset(
            [atom_graphs[i] for i in idx],
            [bond_graphs[i] for i in idx],
            cell_idx[idx], y[idx])
        return DataLoader(ds, batch_size=cfg.batch_size,
                          shuffle=shuffle, num_workers=cfg.num_workers)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader   = make_loader(val_idx,   shuffle=False)
    test_loader  = make_loader(test_idx,  shuffle=False)

    # 13. Model
    model = DrugResponsePredictor(
        cfg,
        X_path=torch.from_numpy(X_path).float(),
        X_pca=torch.from_numpy(X_pca).float(),
        pathway_mask=pathway_mask,
        text_emb=text_emb,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_cell   = sum(p.numel() for p in model.cell_encoder.parameters() if p.requires_grad)
    print(f"Params: total={n_params:,} | cell encoder={n_cell:,}")

    opt     = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    # 14. Training loop (UNCHANGED)
    best_val_rmse = float("inf")
    best_epoch    = -1
    history       = []
    pat           = 0
    best_path     = os.path.join(run_dir, cfg.best_ckpt)

    WARMUP  = 5
    base_lr = cfg.lr

    def apply_warmup(epoch, opt):
        if epoch <= WARMUP:
            scale = epoch / WARMUP
            for pg in opt.param_groups:
                pg["lr"] = base_lr * scale

    for epoch in range(1, cfg.epochs + 1):
        apply_warmup(epoch, opt)
        tr_loss                   = train_one_epoch(model, train_loader, opt, loss_fn, device)
        val_loss, val_rmse, val_p = eval_epoch(model, val_loader, loss_fn, device)

        if epoch > WARMUP:
            sched.step(val_loss)

        print(f"Epoch {epoch:02d}/{cfg.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_RMSE={val_rmse:.4f} | val_Pearson={val_p:.4f} | lr={opt.param_groups[0]['lr']:.2e}")

        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_loss": val_loss, "val_rmse": val_rmse,
                        "val_pearson": val_p, "lr": opt.param_groups[0]["lr"]})

        wandb.log(history[-1], step=epoch)


        if epoch <= WARMUP:
            continue

        if epoch == WARMUP + 1:
            best_val_rmse = val_rmse
            best_epoch    = epoch
            pat           = 0
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__}, best_path)
            continue

        if val_rmse < best_val_rmse - cfg.min_delta:
            best_val_rmse = val_rmse; best_epoch = epoch; pat = 0
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__}, best_path)
        else:
            pat += 1
            if pat >= cfg.patience:
                print(f"Early stopping at epoch {epoch}"); break

    # 15. Save history & plots
    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    save_learning_plots(history, run_dir)

    # 16. Load best checkpoint
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)

    # 17. Final evaluation on held-out TEST SET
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

    # 18. Metrics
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
        "n_samples"        : int(len(df)),
        "n_train"          : int(len(train_idx)),
        "n_val"            : int(len(val_idx)),
        "n_test"           : int(len(test_idx)),
        "n_unique_drugs"   : int(df["Drug"].nunique()),
        "n_cell_lines"     : int(len(uniq_cell_ids)),
        "n_pathways"       : int(len(pathway_names)),
        "n_pathway_genes"  : int(len(kept_indices)),
        "n_pcs"            : int(n_pcs),
        "pca_explained"    : expl,
        "n_params"         : int(n_params),
        "n_train_groups"   : int(len(tr_groups)) if tr_groups else "N/A",
        "n_test_groups"    : int(len(te_groups)) if te_groups else "N/A",
        "group_overlap"    : overlap,
        "best_epoch"       : int(best_epoch),
        "best_val_rmse"    : float(best_val_rmse),
        "best_val_pearson" : float(best_val_pearson),
        "test_rmse"        : float(test_rmse),
        "test_pearson"     : float(test_pearson),
    }

    # ────────────────────────────────────────────────────────
    # 19. Attention extraction + plots (one test batch)
    # ────────────────────────────────────────────────────────
    atom_g, bond_g, cidx, y_true = next(iter(test_loader))
    atom_g = atom_g.to(device); bond_g = bond_g.to(device); cidx = cidx.to(device)
    y_pred, attn = model.forward_with_attention(atom_g, bond_g, cidx)
    P = len(pathway_names)

    torch.save({
        "attn_atom":     {k: v.cpu() for k, v in attn["atom_branch"].items()},
        "attn_bond":     {k: v.cpu() for k, v in attn["bond_branch"].items()},
        "atom_mask":     attn["atom_mask"].cpu(),
        "bond_mask":     attn["bond_mask"].cpu(),
        "pathway_names": pathway_names,
        "n_pathway_tokens": P,          # tokens [0, P) = pathways, [P, T) = raw (Δρόμος Β)
        "y_pred":        y_pred.cpu(),
        "y_true":        y_true.cpu(),
    }, os.path.join(run_dir, "attention_test_batch0.pt"))

    d2c    = attn["atom_branch"]["d2c"].cpu().float()     # [B, H, N_a, T]
    atom_m = attn["atom_mask"].cpu().float()
    B      = d2c.size(0)
    TOP_SHOW = 30                                         # 825 ονόματα δεν χωράνε σε άξονα

    # Μερίδιο attention σε raw tokens: δείχνει αν ο Δρόμος Β «κλέβει» τη δουλειά
    d2c_masked = d2c * atom_m.unsqueeze(1).unsqueeze(-1)
    n_valid    = atom_m.sum(dim=1, keepdim=True).clamp(min=1)
    per_sample = (d2c_masked.sum(dim=2) / n_valid.unsqueeze(1)).mean(dim=1)     # [B, T]
    raw_share  = float(per_sample[:, P:].sum(dim=1).mean()) if per_sample.size(1) > P else 0.0
    metrics["attn_share_raw_tokens"] = raw_share
    print(f"Attention share on raw tokens (Δρόμος Β): {raw_share:.1%}  "
          f"(ομοιόμορφο θα ήταν {max(per_sample.size(1) - P, 0) / per_sample.size(1):.1%})")

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    wandb.summary.update(metrics)

    save_cfg_yaml(cfg.__dict__, os.path.join(run_dir, "cfg.yaml"))

    print(f"\nResults saved to: {run_dir}")
    print(f"SUMMARY  |  split={cfg.split_type}  "
          f"test_RMSE={test_rmse:.4f}  test_Pearson={test_pearson:.4f}")

    # ── PLOT A: atom → top pathways για αντιπροσωπευτικά δείγματα ──
    for sample_idx in [0, 5, 10, 20, 50]:
        if sample_idx >= B:
            continue
        n_real = int(attn["atom_mask"][sample_idx].sum().item())
        if n_real == 0:
            continue
        atom_pw = d2c[sample_idx, :, :n_real, :P].mean(dim=0)                 # [N_atoms, P]
        top = torch.argsort(atom_pw.mean(dim=0), descending=True)[:TOP_SHOW]
        plt.figure(figsize=(14, max(6, n_real * 0.25)))
        plt.imshow(atom_pw[:, top].numpy(), aspect="auto", cmap="viridis")
        plt.xticks(range(len(top)), [short(pathway_names[i]) for i in top.tolist()],
                   rotation=90, fontsize=7)
        plt.yticks(range(n_real), [f"atom {i}" for i in range(n_real)], fontsize=8)
        plt.title(f"Atom → top-{TOP_SHOW} pathways, sample {sample_idx}\n"
                  f"drug: {df.iloc[test_idx[sample_idx]]['Drug'][:80]}")
        plt.colorbar(label="attention weight")
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f"attn_atom_pathway_sample{sample_idx}.png"), dpi=150)
        plt.close()

    # ── PLOT B: top-15 pathways συνολικά ──
    pw_mean = per_sample[:, :P].mean(dim=0)                                    # [P]
    top_k = 15
    order = torch.argsort(pw_mean, descending=True)[:top_k]
    plt.figure(figsize=(10, 6))
    plt.barh(range(top_k), pw_mean[order].numpy()[::-1], color="steelblue")
    plt.axvline(1.0 / per_sample.size(1), color="red", linestyle="--", linewidth=1,
                label=f"uniform (1/{per_sample.size(1)})")
    plt.yticks(range(top_k), [short(pathway_names[i], 60) for i in order.tolist()[::-1]], fontsize=9)
    plt.xlabel("mean attention weight (batch-averaged)")
    plt.title(f"Top-{top_k} pathways attended to by drug atoms")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "attn_top_pathways.png"), dpi=150)
    plt.close()

    # ── PLOT C / D: cell → drug attention, top pathways ──
    for branch, mask_key, tag, cmap_step in [("atom_branch", "atom_mask", "atom", 0.35),
                                             ("bond_branch", "bond_mask", "bond", 0.2)]:
        c2d = attn[branch]["c2d"].cpu().float()                                # [B, H, T, N]
        m   = attn[mask_key].cpu().float()
        for sample_idx in [0, 5, 10, 20, 50]:
            if sample_idx >= B:
                continue
            n_real = int(m[sample_idx].sum().item())
            if n_real == 0:
                continue
            pw_x = c2d[sample_idx, :, :P, :n_real].mean(dim=0)                 # [P, N]
            top  = torch.argsort(pw_x.max(dim=1).values, descending=True)[:TOP_SHOW]
            plt.figure(figsize=(max(10, n_real * cmap_step), 10))
            plt.imshow(pw_x[top].numpy(), aspect="auto", cmap="magma")
            plt.yticks(range(len(top)), [short(pathway_names[i]) for i in top.tolist()], fontsize=7)
            plt.xticks(range(n_real), [f"{tag[0]}{i}" for i in range(n_real)], rotation=90, fontsize=7)
            plt.xlabel(f"{tag} index"); plt.ylabel("pathway")
            plt.title(f"Cell → {tag} attention, top-{TOP_SHOW} pathways — sample {sample_idx}\n"
                      f"drug: {df.iloc[test_idx[sample_idx]]['Drug'][:80]}")
            plt.colorbar(label="attention weight")
            plt.tight_layout()
            plt.savefig(os.path.join(run_dir, f"attn_c2d_{tag}_sample{sample_idx}.png"), dpi=150)
            plt.close()

    print(f"\nAttention plots saved to: {run_dir}")

    for png in ["loss_curve", "pearson_curve", "pred_vs_true_test", "attn_top_pathways"]:
        path = os.path.join(run_dir, f"{png}.png")
        if os.path.exists(path):
            wandb.log({png: wandb.Image(path)})

    wandb.finish()  

if __name__ == "__main__":
    main()