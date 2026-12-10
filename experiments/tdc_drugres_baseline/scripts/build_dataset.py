#!/usr/bin/env python3
"""
build_dataset.py — Ενοποιημένο σύνολο δεδομένων GDSC1 ∪ GDSC2 + CCLE/DepMap έκφραση.

Τρέχει σε βήματα, καθένα με δικό του cache. Αν κάτι σκάσει, ξανατρέχεις
και συνεχίζει από εκεί που έμεινε.

    python build_dataset.py --out ./dataset

Έξοδος στον φάκελο --out:
    pairs.parquet        ένα ζεύγος (φάρμακο, κυτταρική σειρά) ανά γραμμή
    drugs.csv            μοναδικά φάρμακα με SMILES
    expression.npy       πίνακας (n_cells, n_genes) float32
    cells.csv            σειρά γραμμών του expression.npy
    genes.csv            σειρά στηλών του expression.npy
    report.json          μετρήσεις και έλεγχοι ποιότητας

ΧΕΙΡΟΚΙΝΗΤΟ ΒΗΜΑ: δύο αρχεία DepMap πρέπει να κατέβουν με το χέρι από
https://depmap.org/portal/data_page/  (απαιτεί αποδοχή όρων):
    OmicsExpressionProteinCodingGenesTPMLogp1.csv
    Model.csv
Βάλ' τα στον φάκελο --depmap (default: ./depmap).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────
# Ρυθμίσεις
# ─────────────────────────────────────────────────────────────────────
SANGER = "https://ftp.sanger.ac.uk/pub/project/cancerrxgene/releases/current_release"

GDSC_FILES = {
    "GDSC1": "GDSC1_fitted_dose_response_24Jul22.csv",
    "GDSC2": "GDSC2_fitted_dose_response_24Jul22.csv",
}
COMPOUNDS_FILE = "screened_compounds_rel_8.4.csv"

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
# Το PubChem μετονόμασε κάποια properties· δοκιμάζουμε με σειρά.
SMILES_PROPS = ["CanonicalSMILES", "SMILES", "ConnectivitySMILES", "IsomericSMILES"]

# Το DepMap έχει μετονομάσει αυτό το αρχείο μεταξύ εκδόσεων — δοκιμάζουμε όλα.
DEPMAP_EXPR_NAMES = [
    "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",   # τρέχουσα έκδοση
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv",        # παλιότερη
]
DEPMAP_MODEL = "Model.csv"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────
# Βήμα 1 — απόκριση από GDSC1 + GDSC2
# ─────────────────────────────────────────────────────────────────────
def fetch_csv(url: str, cache: str) -> pd.DataFrame:
    if os.path.exists(cache):
        log(f"cache: {os.path.basename(cache)}")
        return pd.read_csv(cache, low_memory=False)
    import requests
    log(f"κατέβασμα: {url}")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    with open(cache, "wb") as f:
        f.write(r.content)
    return pd.read_csv(io.BytesIO(r.content), low_memory=False)


def load_response(cache_dir: str) -> pd.DataFrame:
    frames = []
    for tag, fname in GDSC_FILES.items():
        df = fetch_csv(f"{SANGER}/{fname}", os.path.join(cache_dir, fname))
        cols = {c.upper(): c for c in df.columns}

        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            raise KeyError(f"{tag}: δεν βρέθηκε καμία από {names} — "
                           f"στήλες: {list(df.columns)[:20]}")

        out = pd.DataFrame({
            "drug_id":   df[pick("DRUG_ID")],
            "drug_name": df[pick("DRUG_NAME")].astype(str).str.strip(),
            "cosmic_id": df[pick("COSMIC_ID")],
            "cell_name": df[pick("CELL_LINE_NAME")].astype(str).str.strip(),
            "ln_ic50":   df[pick("LN_IC50")].astype(float),
            "auc":       df[pick("AUC")].astype(float),
            "dataset":   tag,
        })
        # Το Z_SCORE παράγεται από το LN_IC50 -> target leaking. Δεν το κρατάμε.
        out = out.dropna(subset=["cosmic_id", "ln_ic50"])
        out["cosmic_id"] = out["cosmic_id"].astype(np.int64)
        log(f"{tag}: {len(out):,} γραμμές, {out.drug_name.nunique()} φάρμακα, "
            f"{out.cosmic_id.nunique()} σειρές")
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────
# Βήμα 2 — επίλυση διπλοεγγραφών GDSC1/GDSC2
# ─────────────────────────────────────────────────────────────────────
def resolve_duplicates(resp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    GDSC1 και GDSC2 χρησιμοποιούν ΔΙΑΦΟΡΕΤΙΚΑ assays (Syto60/resazurin vs
    CellTiter-Glo), άρα οι τιμές δεν είναι άμεσα συγκρίσιμες.

    Πολιτική: όπου ένα ζεύγος (φάρμακο, σειρά) υπάρχει και στα δύο,
    κρατάμε το GDSC2 (νεότερο, καλύτερο assay). Μία γραμμή ανά ζεύγος.
    Η στήλη `dataset` μένει ως δείκτης για το μοντέλο.
    """
    # έλεγχος batch effect πριν πετάξουμε οτιδήποτε
    key = ["drug_name", "cosmic_id"]
    g1 = resp[resp.dataset == "GDSC1"].set_index(key)["ln_ic50"]
    g2 = resp[resp.dataset == "GDSC2"].set_index(key)["ln_ic50"]
    g1 = g1[~g1.index.duplicated()]
    g2 = g2[~g2.index.duplicated()]
    common = g1.index.intersection(g2.index)

    batch = {"n_common_pairs": int(len(common))}
    if len(common) > 50:
        a, b = g1.loc[common].to_numpy(), g2.loc[common].to_numpy()
        batch.update({
            "pearson_gdsc1_vs_gdsc2": float(np.corrcoef(a, b)[0, 1]),
            "mean_shift_g2_minus_g1": float((b - a).mean()),
            "sd_of_difference":       float((b - a).std(ddof=1)),
            "mean_gdsc1": float(a.mean()), "mean_gdsc2": float(b.mean()),
            "sd_gdsc1":   float(a.std(ddof=1)), "sd_gdsc2": float(b.std(ddof=1)),
        })
        log(f"batch check: {len(common):,} κοινά ζεύγη | "
            f"r={batch['pearson_gdsc1_vs_gdsc2']:.3f} | "
            f"μετατόπιση={batch['mean_shift_g2_minus_g1']:+.3f} ln(IC50)")

    # προτίμηση GDSC2
    resp = resp.copy()
    resp["_prio"] = (resp.dataset == "GDSC2").astype(int)
    resp = (resp.sort_values("_prio", ascending=False)
                .drop_duplicates(subset=key, keep="first")
                .drop(columns="_prio")
                .reset_index(drop=True))
    log(f"μετά την αποδιπλοποίηση: {len(resp):,} ζεύγη, "
        f"{resp.drug_name.nunique()} φάρμακα, {resp.cosmic_id.nunique()} σειρές")
    return resp, batch


# ─────────────────────────────────────────────────────────────────────
# Βήμα 3 — SMILES από PubChem
# ─────────────────────────────────────────────────────────────────────
def load_synonyms(cache_dir: str) -> Dict[str, List[str]]:
    """DRUG_NAME -> λίστα συνωνύμων, από το screened_compounds του Sanger."""
    df = fetch_csv(f"{SANGER}/{COMPOUNDS_FILE}",
                   os.path.join(cache_dir, COMPOUNDS_FILE))
    out: Dict[str, List[str]] = {}
    for _, r in df.iterrows():
        name = str(r.get("DRUG_NAME", "")).strip()
        if not name or name.lower() == "nan":
            continue
        out.setdefault(name, [])
        for s in str(r.get("SYNONYMS", "")).split(","):
            s = s.strip()
            if s and s.lower() != "nan" and s != name and s not in out[name]:
                out[name].append(s)
    n_syn = sum(len(v) for v in out.values())
    log(f"συνώνυμα: {len(out)} φάρμακα, {n_syn} εναλλακτικά ονόματα")
    return out


def _pubchem_smiles_by_name(name: str, session) -> Optional[str]:
    from urllib.parse import quote
    for prop in SMILES_PROPS:
        url = f"{PUBCHEM}/compound/name/{quote(name)}/property/{prop}/TXT"
        try:
            r = session.get(url, timeout=30)
        except Exception:
            return None
        if r.status_code == 200:
            s = r.text.strip().split("\n")[0].strip()
            if s:
                return s
        if r.status_code == 404:
            return None          # το όνομα δεν υπάρχει· άλλη property δεν βοηθά
    return None


def fetch_smiles(names: List[str], cache_path: str,
                 synonyms: Optional[Dict[str, List[str]]] = None,
                 retry_missing: bool = True) -> Dict[str, str]:
    """
    Όνομα φαρμάκου -> SMILES από το PubChem.

    Σειρά δοκιμών: το όνομα, το όνομα χωρίς παρενθέσεις, μετά κάθε συνώνυμο
    του Sanger. Τα αποτελέσματα μπαίνουν σε cache· όσα έμειναν κενά
    ξαναδοκιμάζονται σε επόμενη εκτέλεση (retry_missing).
    """
    import requests
    synonyms = synonyms or {}
    cache: Dict[str, str] = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
        have = sum(1 for v in cache.values() if v)
        log(f"cache SMILES: {have}/{len(cache)} με αποτέλεσμα")

    todo = [n for n in names
            if n not in cache or (retry_missing and not cache[n])]
    if not todo:
        return cache

    n_cand = sum(1 + len(synonyms.get(n, [])) for n in todo)
    log(f"PubChem: {len(todo)} ονόματα, έως {n_cand} αιτήματα "
        f"(~{n_cand * 0.25 / 60:.1f} λεπτά)")

    s = requests.Session()
    s.headers["User-Agent"] = "gdsc-dataset-builder/1.0"

    for i, name in enumerate(todo, 1):
        candidates = [name]
        alt = re.sub(r"\s*\(.*?\)", "", name).strip()
        if alt and alt not in candidates:
            candidates.append(alt)
        for syn in synonyms.get(name, []):
            if syn not in candidates:
                candidates.append(syn)

        smi = ""
        for cand in candidates:
            got = _pubchem_smiles_by_name(cand, s)
            time.sleep(0.22)                  # PubChem: <=5 αιτήματα/δευτ.
            if got:
                smi = got
                break
        cache[name] = smi

        if i % 25 == 0 or i == len(todo):
            found = sum(1 for v in cache.values() if v)
            log(f"  {i}/{len(todo)} | βρέθηκαν συνολικά {found}/{len(names)}")
            json.dump(cache, open(cache_path, "w", encoding="utf-8"))

    json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    return cache


# ─────────────────────────────────────────────────────────────────────
# Βήμα 4 — έκφραση από DepMap
# ─────────────────────────────────────────────────────────────────────
def _find_expression_file(depmap_dir: str) -> Optional[str]:
    import glob
    for name in DEPMAP_EXPR_NAMES:
        p = os.path.join(depmap_dir, name)
        if os.path.exists(p):
            return p
    hits = sorted(glob.glob(os.path.join(depmap_dir, "OmicsExpression*.csv")))
    return hits[0] if hits else None


def _read_expression_matrix(path: str) -> pd.DataFrame:
    """
    Διαβάζει τον πίνακα έκφρασης του DepMap, σε όποια μορφή κι αν έρθει.

    Δεν υποθέτει ποιες στήλες είναι μεταδεδομένα: διαβάζει πρώτα ένα δείγμα
    και κρατά ως γονίδια ΜΟΝΟ τις στήλες που είναι όντως αριθμητικές.
    Έτσι τυχόν επιπλέον στήλες (SequencingID, CDS-ids κ.λπ.) δεν ενοχλούν.

    Επιστρέφει DataFrame με index = ModelID και στήλες μόνο γονίδια.
    """
    KNOWN_META = {"profileid", "is_default_entry", "modelid", "sequencingid",
                  "cdsid", "cds_id", "depmap_id", "depmapid", "unnamed: 0", ""}

    sample = pd.read_csv(path, nrows=200, low_memory=False)
    meta_cols, gene_cols = [], []
    for c in sample.columns:
        s = sample[c]
        is_meta = (c.strip().lower() in KNOWN_META
                   or s.dtype == bool
                   or not pd.api.types.is_numeric_dtype(s))
        (meta_cols if is_meta else gene_cols).append(c)

    log(f"στήλες: {len(meta_cols)} μεταδεδομένων, {len(gene_cols)} γονιδίων")
    if meta_cols:
        log(f"  μεταδεδομένα: {meta_cols}")
    if not gene_cols:
        raise ValueError("Δεν αναγνωρίστηκε καμία αριθμητική στήλη γονιδίου.")

    id_col = next((c for c in sample.columns
                   if c.strip().lower() == "modelid"), None)

    dtypes = {c: np.float32 for c in gene_cols}
    expr = pd.read_csv(path, dtype=dtypes, low_memory=False)

    # Το DepMap ονομάζει αυτή τη στήλη διαφορετικά ανά έκδοση. Προτιμάμε
    # ρητά το "...ForModel" (ένα προφίλ ανά μοντέλο) έναντι του "...ForMC"
    # (ένα ανά model-condition, που αφήνει διπλά).
    def _norm(c: str) -> str:
        return re.sub(r"[^a-z]", "", str(c).lower())

    default_col = next((c for c in expr.columns
                        if _norm(c) == "isdefaultentryformodel"), None)
    if default_col is None:
        default_col = next((c for c in expr.columns
                            if _norm(c) in ("isdefaultentry",
                                            "isdefaultentryformc")), None)

    if default_col is not None:
        flag = expr[default_col]
        keep = (flag.astype(str).str.strip().str.lower()
                .isin(("true", "1", "yes", "t"))
                if flag.dtype == object else flag.fillna(False).astype(bool))
        before = len(expr)
        expr = expr[keep]
        log(f"κρατήθηκαν {len(expr):,}/{before:,} profiles ({default_col})")
    else:
        log("ΠΡΟΣΟΧΗ: δεν βρέθηκε στήλη default-entry· τυχόν διπλά ModelID "
            "θα λυθούν με 'κράτα το πρώτο'")

    if id_col is not None:
        idx = expr[id_col].astype(str)
    else:
        log("ΠΡΟΣΟΧΗ: δεν βρέθηκε ModelID — χρησιμοποιώ την πρώτη στήλη")
        idx = expr[expr.columns[0]].astype(str)

    expr = expr[gene_cols]
    expr.index = idx

    dup = expr.index.duplicated()
    if dup.any():
        log(f"αφαιρέθηκαν {int(dup.sum())} διπλά ModelID")
        expr = expr[~dup]

    return expr


def load_expression(depmap_dir: str, wanted: pd.DataFrame) -> tuple:
    expr_p  = _find_expression_file(depmap_dir)
    model_p = os.path.join(depmap_dir, DEPMAP_MODEL)

    problems = []
    if expr_p is None:
        problems.append("πίνακας έκφρασης (π.χ. "
                        + DEPMAP_EXPR_NAMES[0] + ")")
    if not os.path.exists(model_p):
        problems.append(DEPMAP_MODEL)
    if problems:
        raise FileNotFoundError(
            "Λείπουν αρχεία DepMap στον φάκελο " + os.path.abspath(depmap_dir)
            + ":\n  " + "\n  ".join(problems) +
            "\n\nΚατέβασέ τα από https://depmap.org/portal/data_page/ "
            "(DepMap Public, Current Release)."
        )

    log(f"αρχείο έκφρασης: {os.path.basename(expr_p)}")

    log("φόρτωση Model.csv")
    model = pd.read_csv(model_p, low_memory=False)
    cos_col = next((c for c in model.columns if c.upper().replace("_", "")
                    == "COSMICID"), None)
    if cos_col is None:
        raise KeyError(f"Δεν βρέθηκε στήλη COSMIC στο Model.csv: "
                       f"{list(model.columns)[:30]}")
    model["ModelID"] = model["ModelID"].astype(str)

    with_cos = model.dropna(subset=[cos_col]).copy()
    with_cos[cos_col] = with_cos[cos_col].astype(np.int64)
    ach_by_cosmic = dict(zip(with_cos[cos_col], with_cos["ModelID"]))
    log(f"Model.csv: {len(ach_by_cosmic):,} σειρές με COSMIC ID "
        f"(από {len(model):,} συνολικά)")

    # εφεδρική αντιστοίχιση με το όνομα, για σειρές χωρίς COSMIC ID
    def strip_name(x) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(x).upper())

    name_col = next((c for c in ("StrippedCellLineName", "CellLineName",
                                 "cell_line_name") if c in model.columns), None)
    ach_by_name: Dict[str, str] = {}
    if name_col:
        for nm, mid in zip(model[name_col], model["ModelID"]):
            k = strip_name(nm)
            if k and k not in ach_by_name:
                ach_by_name[k] = mid
        log(f"Model.csv: {len(ach_by_name):,} σειρές με όνομα ({name_col})")

    log("φόρτωση πίνακα έκφρασης (~400 MB, λίγα λεπτά)")
    expr = _read_expression_matrix(expr_p)
    log(f"έκφραση: {expr.shape[0]:,} μοντέλα × {expr.shape[1]:,} γονίδια")

    # "SYMBOL (12345)" -> "SYMBOL"
    expr.columns = [re.sub(r"\s*\(\d+\)\s*$", "", c).strip()
                    for c in expr.columns]
    expr = expr.loc[:, ~pd.Index(expr.columns).duplicated()]

    have = set(expr.index)
    rows, by_cos, by_name = [], 0, 0
    for cos, nm in zip(wanted["cosmic_id"], wanted["cell_name"]):
        mid = ach_by_cosmic.get(int(cos))
        how = "cosmic"
        if mid is None or mid not in have:
            mid = ach_by_name.get(strip_name(nm))
            how = "name"
        if mid is not None and mid in have:
            rows.append((int(cos), mid, how))
            by_cos += how == "cosmic"
            by_name += how == "name"

    rows.sort()
    seen, uniq = set(), []
    for cos, mid, how in rows:              # ένα ACH ανά COSMIC
        if cos in seen:
            continue
        seen.add(cos)
        uniq.append((cos, mid, how))

    keep_cosmic = [r[0] for r in uniq]
    ach         = [r[1] for r in uniq]
    sub         = expr.loc[ach]

    X = sub.to_numpy(dtype=np.float32)
    cells = pd.DataFrame({"cosmic_id": keep_cosmic, "model_id": ach,
                          "matched_by": [r[2] for r in uniq]})
    genes = pd.DataFrame({"gene": list(sub.columns)})
    log(f"αντιστοιχίστηκαν {len(keep_cosmic):,} σειρές από τις "
        f"{len(wanted):,} του GDSC  "
        f"(COSMIC: {by_cos:,} | όνομα: {by_name:,})")
    return X, cells, genes


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./dataset")
    ap.add_argument("--cache", default="./cache_raw")
    ap.add_argument("--depmap", default="./depmap")
    ap.add_argument("--skip-expression", action="store_true",
                    help="μόνο απόκριση + SMILES, χωρίς DepMap")
    a = ap.parse_args()

    for d in (a.out, a.cache, a.depmap):
        os.makedirs(d, exist_ok=True)

    report: dict = {"built": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1-2. απόκριση
    resp = load_response(a.cache)
    report["raw_rows"] = int(len(resp))
    resp, batch = resolve_duplicates(resp)
    report["batch_check"] = batch

    # 3. SMILES
    names = sorted(resp.drug_name.unique())
    report["n_drug_names"] = len(names)
    syn = load_synonyms(a.cache)
    smi_map = fetch_smiles(names, os.path.join(a.cache, "pubchem_smiles.json"),
                           synonyms=syn)

    resp["smiles"] = resp.drug_name.map(smi_map).fillna("")
    no_smi = sorted(set(resp.loc[resp.smiles == "", "drug_name"]))
    report["n_drugs_without_smiles"] = len(no_smi)
    report["drugs_without_smiles"] = no_smi
    lost = int((resp.smiles == "").sum())
    log(f"χωρίς SMILES: {len(no_smi)} φάρμακα ({lost:,} ζεύγη)")
    if no_smi:
        pd.DataFrame({"drug_name": no_smi,
                      "synonyms": [", ".join(syn.get(n, [])) for n in no_smi]}
                     ).to_csv(os.path.join(a.out, "missing_smiles.csv"),
                              index=False)
        log(f"-> γράφτηκε missing_smiles.csv για χειροκίνητη συμπλήρωση")
    resp = resp[resp.smiles != ""].reset_index(drop=True)

    # 4. έκφραση
    if not a.skip_expression:
        want = (resp[["cosmic_id", "cell_name"]]
                .drop_duplicates("cosmic_id").reset_index(drop=True))
        X, cells, genes = load_expression(a.depmap, want)
        resp = resp[resp.cosmic_id.isin(set(cells.cosmic_id))].reset_index(drop=True)
        np.save(os.path.join(a.out, "expression.npy"), X)
        cells.to_csv(os.path.join(a.out, "cells.csv"), index=False)
        genes.to_csv(os.path.join(a.out, "genes.csv"), index=False)
        report["n_cells"] = int(len(cells))
        report["n_genes"] = int(len(genes))

    # 5. έξοδος
    drugs = (resp[["drug_name", "smiles"]].drop_duplicates("drug_name")
             .sort_values("drug_name").reset_index(drop=True))
    drugs.to_csv(os.path.join(a.out, "drugs.csv"), index=False)

    try:
        resp.to_parquet(os.path.join(a.out, "pairs.parquet"), index=False)
    except Exception:
        resp.to_pickle(os.path.join(a.out, "pairs.pkl"))
        log("Δεν υπάρχει pyarrow -> γράφτηκε pairs.pkl")

    # φάρμακα με διαφορετικό όνομα αλλά ΤΑΥΤΟΣΗΜΟ SMILES: στο blind-drug
    # split πρέπει να ομαδοποιηθούν μαζί, αλλιώς διαρρέει χημεία.
    dup_smi = (drugs.groupby("smiles")["drug_name"].apply(list)
               .loc[lambda s: s.map(len) > 1])
    report["duplicate_smiles_groups"] = [v for v in dup_smi]
    if len(dup_smi):
        log(f"ΠΡΟΣΟΧΗ: {len(dup_smi)} ομάδες φαρμάκων μοιράζονται SMILES "
            f"— ομαδοποίησε στο SMILES, όχι στο όνομα")

    report.update({
        "n_pairs":            int(len(resp)),
        "n_drugs":            int(resp.drug_name.nunique()),
        "n_unique_smiles":    int(resp.smiles.nunique()),
        "n_cell_lines":       int(resp.cosmic_id.nunique()),
        "pairs_from_GDSC1":   int((resp.dataset == "GDSC1").sum()),
        "pairs_from_GDSC2":   int((resp.dataset == "GDSC2").sum()),
        "ln_ic50_min":        float(resp.ln_ic50.min()),
        "ln_ic50_max":        float(resp.ln_ic50.max()),
        "ln_ic50_mean":       float(resp.ln_ic50.mean()),
    })
    json.dump(report, open(os.path.join(a.out, "report.json"), "w",
                           encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n" + "=" * 62)
    print("ΤΕΛΙΚΟ ΣΥΝΟΛΟ")
    print("=" * 62)
    for k in ("n_pairs", "n_drugs", "n_unique_smiles", "n_cell_lines",
              "n_genes", "pairs_from_GDSC1", "pairs_from_GDSC2"):
        if k in report:
            print(f"  {k:22s} {report[k]:>10,}")
    if "pearson_gdsc1_vs_gdsc2" in batch:
        print(f"\n  συμφωνία GDSC1/GDSC2 στα κοινά ζεύγη: "
              f"r = {batch['pearson_gdsc1_vs_gdsc2']:.3f}")
        print(f"  μετατόπιση assay: {batch['mean_shift_g2_minus_g1']:+.3f} ln(IC50)")
    print(f"\nΓράφτηκε στο: {os.path.abspath(a.out)}")
    print("=" * 62)


if __name__ == "__main__":
    main()
