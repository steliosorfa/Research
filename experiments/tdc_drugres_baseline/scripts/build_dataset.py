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

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    _HAVE_RDKIT = True
except ImportError:          # το dataset χτίζεται και χωρίς rdkit, με
    _HAVE_RDKIT = False      # παράλειψη της αφαίρεσης άλατος και των ελέγχων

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
# ΠΡΟΣΟΧΗ ΣΤΗ ΣΕΙΡΑ — καθορίζει αν υπάρχει στερεοχημεία.
#   IsomericSMILES    : ΜΕ στερεοχημεία (παλιό API)
#   SMILES            : ΜΕ στερεοχημεία (νέο API, μετονομασία του IsomericSMILES)
#   CanonicalSMILES   : ΧΩΡΙΣ στερεοχημεία (παλιό API)
#   ConnectivitySMILES: ΧΩΡΙΣ στερεοχημεία (νέο API)
# Μέχρι τις 22/12/2026 η λίστα ξεκινούσε με CanonicalSMILES, άρα ΟΛΟ το dataset
# ήταν χωρίς στερεοχημεία: 170 από τα 416 μόρια έχουν στερεοκέντρα και όλα ήταν
# απροσδιόριστα, με αποτέλεσμα τα Doxorubicin και Epirubicin (4'-επιμερή) να
# έχουν ταυτόσημο SMILES και να συγχωνεύονται σε ένα group του blind-drug split.
# Τα conformers παράγονται από αυτά τα SMILES, άρα η χειρομορφία στο 3D ήταν
# αυθαίρετη για το 41% των μορίων. Η σειρά εδώ καλύπτει και τις δύο γενιές API.
SMILES_PROPS = ["IsomericSMILES", "SMILES", "CanonicalSMILES",
                "ConnectivitySMILES"]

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

        def pick_opt(*names):
            """Σαν pick, αλλά επιστρέφει None αν δεν υπάρχει η στήλη."""
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        out = pd.DataFrame({
            "drug_id":   df[pick("DRUG_ID")],
            "drug_name": df[pick("DRUG_NAME")].astype(str).str.strip(),
            "cosmic_id": df[pick("COSMIC_ID")],
            "cell_name": df[pick("CELL_LINE_NAME")].astype(str).str.strip(),
            "ln_ic50":   df[pick("LN_IC50")].astype(float),
            "auc":       df[pick("AUC")].astype(float),
            "dataset":   tag,
        })

        # ΠΟΙΟΤΗΤΑ ΤΟΥ ΣΤΟΧΟΥ. Δύο στήλες του Sanger που ως τώρα δεν
        # διαβάζονταν και που βάζουν οροφή στο πόσο καλά ΜΠΟΡΕΙ να πάει
        # οποιοδήποτε μοντέλο:
        #   MAX_CONC — μέγιστη δοκιμασμένη συγκέντρωση (μM). Όταν
        #     ln_ic50 > ln(MAX_CONC) το IC50 δεν μετρήθηκε ποτέ· είναι
        #     προεκβολή της προσαρμοσμένης καμπύλης πέρα από τα δεδομένα
        #     (το φάρμακο δεν σκότωσε το κύτταρο στο εύρος που δοκιμάστηκε).
        #   RMSE — σφάλμα της ίδιας της προσαρμογής της καμπύλης. Μεγάλο
        #     RMSE σημαίνει ότι το ln_ic50 είναι αναξιόπιστο ακόμα και όταν
        #     δεν είναι censored.
        # Δεν φιλτράρουμε εδώ — μόνο μεταφέρουμε τις στήλες και μετράμε
        # στο report. Το φιλτράρισμα είναι επιλογή του πειράματος (δες
        # --drop-censored / --max-fit-rmse), όχι του dataset.
        mc = pick_opt("MAX_CONC", "MAX_CONC_MICROMOLAR")
        out["max_conc"] = (df[mc].astype(float) if mc
                           else np.full(len(df), np.nan))
        fr = pick_opt("RMSE")
        out["fit_rmse"] = (df[fr].astype(float) if fr
                           else np.full(len(df), np.nan))
        for label, c in (("MAX_CONC", mc), ("RMSE", fr)):
            if c is None:
                log(f"ΠΡΟΣΟΧΗ {tag}: δεν βρέθηκε στήλη {label} — "
                    f"ο αντίστοιχος έλεγχος ποιότητας θα λείπει")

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
def replicate_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Αξιοπιστία του στόχου από ζεύγη επαναλαμβανόμενων μετρήσεων.

        var(a - b) = 2σ²            ->  σ = σφάλμα ανά μέτρηση
        r(a, b) = αξιοπιστία        ->  οροφή PCC = sqrt(r), οροφή R² = r

    Η οροφή ισχύει επειδή το θορυβώδες μέρος του y είναι απρόβλεπτο εξ
    ορισμού: το καλύτερο δυνατό μοντέλο προβλέπει τον αληθινό μέσο, και
    τότε η συσχέτισή του με τη ΜΕΤΡΗΜΕΝΗ τιμή είναι sqrt(αξιοπιστίας).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    var_noise = float(np.var(diff, ddof=1) / 2.0)
    rel = float(np.corrcoef(a, b)[0, 1])
    return {
        "n_pairs":            int(len(a)),
        "replicate_pearson":  rel,
        "mean_signed_diff":   float(diff.mean()),
        "sd_of_difference":   float(np.std(diff, ddof=1)),
        "sigma_per_measurement": float(np.sqrt(var_noise)),
        "var_observed":       float(np.var(np.concatenate([a, b]), ddof=1)),
        "pcc_ceiling":        (float(np.sqrt(rel)) if rel > 0 else float("nan")),
        "r2_ceiling":         (float(rel) if rel > 0 else float("nan")),
        "rmse_floor":         float(np.sqrt(var_noise)),
    }


def resolve_duplicates(resp: pd.DataFrame) -> tuple[pd.DataFrame, dict, Optional[pd.DataFrame]]:
    """
    GDSC1 και GDSC2 χρησιμοποιούν ΔΙΑΦΟΡΕΤΙΚΑ assays (Syto60/resazurin vs
    CellTiter-Glo), άρα οι τιμές δεν είναι άμεσα συγκρίσιμες.

    Πολιτική: όπου ένα ζεύγος (φάρμακο, σειρά) υπάρχει και στα δύο,
    κρατάμε το GDSC2 (νεότερο, καλύτερο assay). Μία γραμμή ανά ζεύγος.
    Η στήλη `dataset` μένει ως δείκτης για το μοντέλο.
    """
    key = ["drug_name", "cosmic_id"]
    batch: dict = {}

    # ── ΕΝΤΟΣ-DATASET ΔΙΠΛΑ: πόσα είναι και πόσο διαφέρουν ─────────────
    # Μέσα στο ΙΔΙΟ dataset, το ίδιο (drug_name, cosmic_id) μπορεί να
    # εμφανίζεται πάνω από μία φορά με διαφορετικό drug_id (διαφορετικό
    # screening της ίδιας ένωσης). Το drug_id ΔΕΝ είναι στο κλειδί, άρα
    # κάποια γραμμή θα πεταχτεί. Πριν πεταχτεί, μετράμε πόσο απέχουν οι
    # τιμές: αυτή η διασπορά είναι θόρυβος του ίδιου του στόχου και βάζει
    # οροφή στο PCC κάθε μοντέλου.
    dup_mask = resp.duplicated(subset=key + ["dataset"], keep=False)
    dup_pairs = None
    if dup_mask.any():
        spread = (resp[dup_mask].groupby(key + ["dataset"], sort=False)["ln_ic50"]
                  .agg(["size", "min", "max"]))
        rng = (spread["max"] - spread["min"]).to_numpy()
        wd = {
            "n_keys":      int(len(spread)),
            "n_rows":      int(dup_mask.sum()),
            "mean_range":  float(rng.mean()),
            "median_range": float(np.median(rng)),
            "p95_range":   float(np.quantile(rng, 0.95)),
            "max_range":   float(rng.max()),
        }
        log(f"εντός-dataset διπλά: {len(spread):,} κλειδιά "
            f"({int(dup_mask.sum()):,} γραμμές) | διαφορά ln(IC50) "
            f"μέση {rng.mean():.3f} | διάμεση {np.median(rng):.3f} "
            f"| p95 {np.quantile(rng, 0.95):.3f} | max {rng.max():.3f}")

        # ── ΑΞΙΟΠΙΣΤΙΑ ΤΟΥ ΣΤΟΧΟΥ, ΑΜΕΣΑ ─────────────────────────────
        # Τα κλειδιά με ΑΚΡΙΒΩΣ δύο μετρήσεις είναι τεχνικές επαναλήψεις
        # από τη σκοπιά του μοντέλου (ίδιο φάρμακο, ίδια σειρά, ίδιο assay,
        # άλλο drug_id — το οποίο το μοντέλο δεν βλέπει ποτέ). Η συσχέτιση
        # των δύο μετρήσεων είναι ΑΜΕΣΗ εκτίμηση της αξιοπιστίας, πολύ
        # καλύτερη από το να συμπεράνουμε το σ από το εύρος:
        #     var(a-b) = 2σ²  ->  σ² = var(a-b)/2
        #     αξιοπιστία r  ->  οροφή PCC = sqrt(r), οροφή R² = r
        # Η οροφή ισχύει επειδή κανένα μοντέλο δεν μπορεί να προβλέψει το
        # θορυβώδες κομμάτι του y· το καλύτερο δυνατό είναι ο αληθινός μέσος.
        d2 = (resp[dup_mask]
              .sort_values(key + ["dataset", "drug_id"], kind="stable")
              .copy())
        d2["_rep"] = d2.groupby(key + ["dataset"], sort=False).cumcount()
        d2 = d2[d2["_rep"] < 2]
        piv = (d2.pivot_table(index=key + ["dataset"], columns="_rep",
                              values="ln_ic50", aggfunc="first")
               .dropna())
        if len(piv) > 50 and 0 in piv.columns and 1 in piv.columns:
            rs = replicate_stats(piv[0].to_numpy(), piv[1].to_numpy())
            wd["reliability"] = rs
            log(f"αξιοπιστία στόχου: r(επανάληψη1, επανάληψη2) = "
                f"{rs['replicate_pearson']:.3f} σε {rs['n_pairs']:,} ζεύγη | "
                f"σ ανά μέτρηση {rs['sigma_per_measurement']:.3f} | "
                f"συστηματική μετατόπιση {rs['mean_signed_diff']:+.3f}")
            log(f"  -> οροφή PCC ≈ {rs['pcc_ceiling']:.3f}, "
                f"οροφή R² ≈ {rs['r2_ceiling']:.3f}, "
                f"δάπεδο RMSE ≈ {rs['rmse_floor']:.3f} ln(IC50)")

            dup_pairs = piv.reset_index()
            dup_pairs.columns = [*key, "dataset", "ln_ic50_rep1", "ln_ic50_rep2"]

        batch["within_dataset_dups"] = wd
    else:
        batch["within_dataset_dups"] = {"n_keys": 0, "n_rows": 0}

    # ── ΕΛΕΓΧΟΣ BATCH EFFECT, πριν πετάξουμε οτιδήποτε ────────────────
    # Η αποδιπλοποίηση εντός dataset γίνεται με τον ΙΔΙΟ ντετερμινιστικό
    # κανόνα με την τελική (μικρότερο drug_id, σταθερή ταξινόμηση), ώστε
    # το r και η μετατόπιση να είναι αναπαραγώγιμα. Το παλιό
    # `~index.duplicated()` έτρεχε πάνω στην αυθαίρετη σειρά ανάγνωσης.
    base = resp.sort_values(["dataset", "drug_id"], kind="stable")

    def _one_per_key(tag: str) -> pd.Series:
        s = base[base.dataset == tag].drop_duplicates(subset=key, keep="first")
        return s.set_index(key)["ln_ic50"]

    g1, g2 = _one_per_key("GDSC1"), _one_per_key("GDSC2")
    common = g1.index.intersection(g2.index)

    batch["n_common_pairs"] = int(len(common))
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

    # ── Προτίμηση GDSC2, ΝΤΕΤΕΡΜΙΝΙΣΤΙΚΑ ──────────────────────────────
    # Δύο διορθώσεις σε σχέση με πριν:
    #   kind="stable"  — το default quicksort είναι ΑΣΤΑΘΕΣ, άρα η σειρά
    #                    των ισοπαλιών (και συνεπώς ποια γραμμή κρατιέται)
    #                    άλλαζε αυθαίρετα μεταξύ εκτελέσεων.
    #   drug_id στο κλειδί ταξινόμησης — σπάει τις ισοπαλίες εντός
    #                    dataset με ρητό κανόνα: κρατάμε το μικρότερο
    #                    drug_id. Αυθαίρετος κανόνας, αλλά ΣΤΑΘΕΡΟΣ και
    #                    καταγεγραμμένος· η διασπορά που θυσιάζεται έχει
    #                    ήδη μετρηθεί παραπάνω (within_dataset_dups).
    resp = resp.copy()
    resp["_prio"] = (resp.dataset == "GDSC2").astype(int)
    resp = (resp.sort_values(["_prio", "drug_id"],
                             ascending=[False, True], kind="stable")
                .drop_duplicates(subset=key, keep="first")
                .drop(columns="_prio")
                .reset_index(drop=True))
    log(f"μετά την αποδιπλοποίηση: {len(resp):,} ζεύγη, "
        f"{resp.drug_name.nunique()} φάρμακα, {resp.cosmic_id.nunique()} σειρές")
    return resp, batch, dup_pairs


# ─────────────────────────────────────────────────────────────────────
# Βήμα 3 — SMILES από PubChem
# ─────────────────────────────────────────────────────────────────────
# Μέταλλα: σε σύμπλοκο μετάλλου το «μεγαλύτερο κομμάτι» ΔΕΝ είναι το φάρμακο.
# Χωρίς αυτόν τον έλεγχο, το Cisplatin (N.N.Cl[Pt]Cl) γίνεται αμμωνία και το
# Oxaliplatin χάνει το πλατίνιο.
_METALS = {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Al", "Ti",
           "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "Ru",
           "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "La", "Gd", "Pt", "Au",
           "Hg", "Tl", "Pb", "Bi", "As"}


def desalt_smiles(smi: str, max_counterion_heavy: int = 6) -> tuple[str, str]:
    """
    Αφαιρεί αντισταθμιστές (HCl, μεσυλικό, βρωμιούχο...) κρατώντας το δραστικό
    μόριο. Επιστρέφει (smiles, λόγος).

    ΓΙΑΤΙ ΧΡΕΙΑΖΕΤΑΙ — τρεις ανεξάρτητοι λόγοι:
    1. ΔΙΑΡΡΟΗ. Τα `Afuresertib` και `GSK2110183B` είναι το ΙΔΙΟ μόριο (το
       δεύτερο είναι το υδροχλωρικό άλας). Χωρίς αφαίρεση άλατος μπαίνουν σε
       ΔΙΑΦΟΡΕΤΙΚΑ groups του blind-drug split, δηλαδή η ίδια δραστική ουσία
       βρίσκεται ταυτόχρονα σε train και test. Αυτό ακριβώς υποτίθεται ότι
       απέτρεπε η ομαδοποίηση στο SMILES.
    2. 3D. Επτά από τις δέκα δομές χωρίς παραμέτρους MMFF είναι απλώς μορφές
       άλατος· μετά την αφαίρεση δίνουν κανονικό conformer.
    3. ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ. Το αντιόν μπαίνει αλλιώς στον γράφο του GNN και στο
       ECFP fingerprint ως θόρυβος.

    ΔΕΝ χρησιμοποιείται «μεγαλύτερο κομμάτι» σκέτο: σε σύμπλοκα μετάλλων αυτό
    καταστρέφει το φάρμακο (δες _METALS). Και αν κάποιο κομμάτι που θα
    πεταγόταν έχει πάνω από `max_counterion_heavy` βαρέα άτομα, το μόριο
    μένει ως έχει — δεν είναι άλας αλλά πραγματικό πολυσυστατικό σκεύασμα.
    """
    m = Chem.MolFromSmiles(smi) if _HAVE_RDKIT else None
    if m is None:
        return smi, "unparsable"
    try:
        frags = Chem.GetMolFrags(m, asMols=True)
    except Exception:
        return smi, "frag_error"
    if len(frags) == 1:
        return smi, "single"
    if any(at.GetSymbol() in _METALS for at in m.GetAtoms()):
        return smi, "metal_untouched"
    sizes = [f.GetNumHeavyAtoms() for f in frags]
    keep = int(np.argmax(sizes))
    if any(s > max_counterion_heavy
           for i, s in enumerate(sizes) if i != keep):
        return smi, "multicomponent_kept"
    try:
        return Chem.MolToSmiles(frags[keep]), "desalted"
    except Exception:
        return smi, "write_error"


def load_drug_annotations(cache_dir: str) -> pd.DataFrame:
    """
    DRUG_NAME -> TARGET, TARGET_PATHWAY από το screened_compounds του Sanger.

    Το αρχείο κατεβαίνει ήδη για τα συνώνυμα· αυτές οι δύο στήλες απλώς δεν
    διαβάζονταν. Κάλυψη στα 425 φάρμακά μας: TARGET 96,2%, TARGET_PATHWAY 100%
    (24 κατηγορίες). Δεν είναι leakage — είναι χημική γνώση γνωστή πριν από
    κάθε screening, όχι παράγωγο της απόκρισης.
    """
    df = fetch_csv(f"{SANGER}/{COMPOUNDS_FILE}",
                   os.path.join(cache_dir, COMPOUNDS_FILE))
    if "DRUG_NAME" not in df.columns:
        return pd.DataFrame(columns=["drug_name", "target", "target_pathway"])
    out = pd.DataFrame({
        "drug_name": df["DRUG_NAME"].astype(str).str.strip(),
        "target": df.get("TARGET", pd.Series(dtype=object)),
        "target_pathway": df.get("TARGET_PATHWAY", pd.Series(dtype=object)),
    })
    out = (out[out["drug_name"].str.lower() != "nan"]
           .sort_values("drug_name", kind="stable")
           .drop_duplicates("drug_name", keep="first")
           .reset_index(drop=True))
    return out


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
# Βήμα 3β — ποιότητα του στόχου (censoring + προσαρμογή καμπύλης)
# ─────────────────────────────────────────────────────────────────────
def censored_mask(resp: pd.DataFrame) -> pd.Series:
    """
    True όπου το ln(IC50) βρίσκεται ΠΑΝΩ από τη μέγιστη δοκιμασμένη
    συγκέντρωση, δηλαδή δεν μετρήθηκε αλλά προεκβλήθηκε από το fit.

    Το MAX_CONC δίνεται σε μM και το LN_IC50 είναι ln(μM), άρα η σύγκριση
    είναι ln_ic50 > ln(max_conc). Όπου λείπει το MAX_CONC -> False
    (δεν μπορούμε να ξέρουμε· δεν το δηλώνουμε censored).
    """
    if "max_conc" not in resp:
        return pd.Series(False, index=resp.index)
    mc = resp["max_conc"].to_numpy(dtype=float)
    ok = np.isfinite(mc) & (mc > 0)
    out = np.zeros(len(resp), dtype=bool)
    out[ok] = resp["ln_ic50"].to_numpy(dtype=float)[ok] > np.log(mc[ok])
    return pd.Series(out, index=resp.index)


def censoring_report(resp: pd.DataFrame) -> dict:
    """
    Πόσο από τη διασπορά του στόχου είναι πραγματική μέτρηση.

    Το κρίσιμο ζεύγος αριθμών είναι var_all έναντι var_uncensored: αν η
    διασπορά πέφτει πολύ όταν βγουν τα censored, τότε ένα μεγάλο μέρος του
    "σήματος" που καλείται να προβλέψει το μοντέλο είναι προεκβολή
    καμπύλης, όχι δραστικότητα — και αυτό βάζει οροφή στο PCC.
    """
    cen = resp["censored"].to_numpy(dtype=bool)
    y = resp["ln_ic50"].to_numpy(dtype=float)
    rep = {
        "n_pairs":          int(len(resp)),
        "n_censored":       int(cen.sum()),
        "frac_censored":    float(cen.mean()) if len(resp) else float("nan"),
        "var_all":          float(np.var(y, ddof=1)) if len(y) > 1 else float("nan"),
        "var_uncensored":   (float(np.var(y[~cen], ddof=1))
                             if (~cen).sum() > 1 else float("nan")),
        "mean_censored":    float(y[cen].mean()) if cen.any() else float("nan"),
        "mean_uncensored":  float(y[~cen].mean()) if (~cen).any() else float("nan"),
    }
    # ανά φάρμακο: πόσα φάρμακα είναι σχεδόν εξ ολοκλήρου censored —
    # αυτά μετακινούν τον άξονα της δραστικότητας χωρίς να τον μετρούν
    per_drug = resp.groupby("drug_name", sort=False)["censored"].mean()
    rep["drugs_over_80pct_censored"] = int((per_drug > 0.8).sum())
    rep["n_drugs"] = int(len(per_drug))
    if "fit_rmse" in resp and resp["fit_rmse"].notna().any():
        fr = resp["fit_rmse"].dropna().to_numpy(dtype=float)
        rep["fit_rmse_median"] = float(np.median(fr))
        rep["fit_rmse_p95"] = float(np.quantile(fr, 0.95))
        rep["frac_fit_rmse_over_0_3"] = float((fr > 0.3).mean())
    return rep


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./dataset")
    ap.add_argument("--cache", default="./cache_raw")
    # ΠΡΟΣΟΧΗ: οι διαδρομές είναι σχετικές με τον ΤΡΕΧΟΝΤΑ φάκελο, και το
    # script τρέχει από το scripts/. Τα DepMap αρχεία ζουν στη ρίζα του
    # πειράματος (tdc_drugres_baseline/depmap), όπως και το dataset/.
    ap.add_argument("--depmap", default="../depmap")
    ap.add_argument("--skip-expression", action="store_true",
                    help="μόνο απόκριση + SMILES, χωρίς DepMap")
    ap.add_argument("--drop-censored", action="store_true",
                    help="πέτα τα ζεύγη με ln_ic50 > ln(MAX_CONC) (προεκβολή "
                         "της καμπύλης, όχι μέτρηση). ΑΛΛΑΖΕΙ το dataset — "
                         "τα παλιά test_idx.npy δεν ισχύουν πια")
    ap.add_argument("--max-fit-rmse", type=float, default=None,
                    help="πέτα τα ζεύγη με RMSE προσαρμογής καμπύλης πάνω "
                         "από αυτή την τιμή (τυπικά 0.3). Ίδια προειδοποίηση")
    a = ap.parse_args()

    for d in (a.out, a.cache, a.depmap):
        os.makedirs(d, exist_ok=True)

    report: dict = {"built": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1-2. απόκριση
    resp = load_response(a.cache)
    report["raw_rows"] = int(len(resp))
    resp, batch, dup_pairs = resolve_duplicates(resp)
    report["batch_check"] = batch

    # 3. SMILES
    names = sorted(resp.drug_name.unique())
    report["n_drug_names"] = len(names)
    syn = load_synonyms(a.cache)
    smi_map = fetch_smiles(names, os.path.join(a.cache, "pubchem_smiles.json"),
                           synonyms=syn)

    resp["smiles"] = resp.drug_name.map(smi_map).fillna("")

    # 3α. αφαίρεση αντισταθμιστών (δες desalt_smiles για το γιατί)
    if _HAVE_RDKIT:
        uniq = sorted({s for s in resp.smiles.unique() if s})
        dmap, why = {}, {}
        n_desalted = 0
        for s in uniq:
            out, w = desalt_smiles(s)
            if out != s:
                n_desalted += 1
            # ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ ΟΛΩΝ, όχι μόνο όσων άλλαξαν. Το PubChem και το
            # RDKit γράφουν το ίδιο μόριο με διαφορετικό string, οπότε χωρίς
            # αυτό τα `Afuresertib` (string PubChem) και `GSK2110183B`
            # (RDKit, μετά την αφαίρεση άλατος) δεν ταιριάζουν ως κείμενο και
            # το report μετράει 417 δομές αντί για 416. Το split είναι σωστό
            # ούτως ή άλλως — το 3d_kfold_v2 κανονικοποιεί στη φόρτωση — αλλά
            # έτσι συμφωνούν pairs.parquet, drugs.csv, τα κλειδιά του cache
            # conformers και τα groups των folds στο ΙΔΙΟ string.
            m = Chem.MolFromSmiles(out)
            dmap[s] = Chem.MolToSmiles(m) if m is not None else out
            why[s] = w
        n_changed = sum(1 for s in uniq if dmap[s] != s)
        resp["smiles"] = resp.smiles.map(lambda s: dmap.get(s, s))
        from collections import Counter
        report["desalting"] = {
            "n_unique_in": len(uniq),
            "n_unique_out": int(len(set(dmap.values()))),
            "n_desalted": int(n_desalted),
            "n_restyled_total": int(n_changed),
            "reasons": dict(Counter(why.values())),
        }
        log(f"αφαίρεση άλατος: {n_desalted} μόρια | κανονικοποίηση: "
            f"{len(uniq)} -> {len(set(dmap.values()))} μοναδικές δομές | "
            f"{dict(Counter(why.values()))}")
    else:
        log("ΠΡΟΣΟΧΗ: χωρίς rdkit — ΚΑΜΙΑ αφαίρεση άλατος. Τα άλατα θα "
            "εμφανιστούν ως ξεχωριστές δομές στο split (κίνδυνος διαρροής).")
        report["desalting"] = {"skipped": "no rdkit"}

    # 3β. στόχοι και pathway — από το ίδιο αρχείο του Sanger, χωρίς κόστος
    ann = load_drug_annotations(a.cache)
    resp = resp.merge(ann, on="drug_name", how="left")
    for c in ("target", "target_pathway"):
        resp[c] = resp[c].astype(object).where(resp[c].notna(), "")
    log(f"σχολιασμοί φαρμάκων: TARGET σε "
        f"{resp.loc[resp.target != '', 'drug_name'].nunique()} ονόματα, "
        f"TARGET_PATHWAY σε "
        f"{resp.loc[resp.target_pathway != '', 'drug_name'].nunique()} "
        f"({resp.loc[resp.target_pathway != '', 'target_pathway'].nunique()} "
        f"κατηγορίες)")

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

    # 3β. ποιότητα του στόχου — προαιρετικό φιλτράρισμα
    # ΠΡΟΣΟΧΗ: by default ΔΕΝ φιλτράρεται τίποτα, ώστε το dataset να μένει
    # συγκρίσιμο με τα προηγούμενα runs. Τα flags υπάρχουν για να μετρηθεί
    # πόσο αλλάζει το αποτέλεσμα όταν ο στόχος καθαρίζει.
    resp["censored"] = censored_mask(resp)
    if a.drop_censored:
        before = len(resp)
        resp = resp[~resp.censored].reset_index(drop=True)
        log(f"--drop-censored: {before - len(resp):,} ζεύγη αφαιρέθηκαν "
            f"({len(resp):,} έμειναν)")
    if a.max_fit_rmse is not None:
        before = len(resp)
        resp = resp[resp.fit_rmse.notna()
                    & (resp.fit_rmse <= a.max_fit_rmse)].reset_index(drop=True)
        log(f"--max-fit-rmse {a.max_fit_rmse}: {before - len(resp):,} ζεύγη "
            f"αφαιρέθηκαν ({len(resp):,} έμειναν)")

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
    drugs = (resp[["drug_name", "smiles", "target", "target_pathway"]]
             .drop_duplicates("drug_name")
             .sort_values("drug_name").reset_index(drop=True))
    drugs.to_csv(os.path.join(a.out, "drugs.csv"), index=False)

    # ── ΕΠΑΛΗΘΕΥΣΗ ΣΤΕΡΕΟΧΗΜΕΙΑΣ ─────────────────────────────────────
    # Ο μόνος τρόπος να ξέρουμε ότι η σειρά του SMILES_PROPS δούλεψε. Αν
    # το n_with_stereo είναι 0 ενώ υπάρχουν μόρια με στερεοκέντρα, το
    # PubChem επέστρεψε πάλι τη μορφή χωρίς στερεοχημεία.
    stereo = {
        "n_smiles": int(len(drugs)),
        "n_with_at_sign": int(drugs.smiles.str.contains("@", regex=False).sum()),
        "n_with_bond_stereo": int(
            drugs.smiles.str.contains("/", regex=False).sum()
            + drugs.smiles.str.contains("\\", regex=False).sum()),
    }
    try:
        _C, _R = Chem, RDLogger

        pot = unassigned = 0
        for s in drugs.smiles:
            m = _C.MolFromSmiles(s)
            if m is None:
                continue
            cent = _C.FindMolChiralCenters(m, includeUnassigned=True,
                                           useLegacyImplementation=False)
            if cent:
                pot += 1
                if all(c[1] == "?" for c in cent):
                    unassigned += 1
        stereo.update({"n_with_stereocenters": pot,
                       "n_fully_unassigned": unassigned})
    except ImportError:
        stereo["rdkit"] = "μη διαθέσιμο — ο έλεγχος παραλείφθηκε"
    report["stereochemistry"] = stereo

    if stereo.get("n_with_stereocenters", 0) and not stereo["n_with_at_sign"]:
        log("ΣΦΑΛΜΑ: κανένα SMILES δεν έχει στερεοχημεία ενώ "
            f"{stereo['n_with_stereocenters']} μόρια έχουν στερεοκέντρα. "
            "Το PubChem επέστρεψε τη μορφή χωρίς στερεοχημεία — έλεγξε το "
            "SMILES_PROPS και σβήσε το pubchem_smiles.json πριν ξανατρέξεις.")
    else:
        log(f"στερεοχημεία: {stereo['n_with_at_sign']}/{len(drugs)} SMILES με "
            f"στερεοκέντρο, {stereo.get('n_fully_unassigned', '?')} μόρια "
            f"με όλα τα κέντρα απροσδιόριστα")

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

    # ── αξιοπιστία στόχου, ΠΕΡΙΟΡΙΣΜΕΝΗ ΣΤΟ ΤΕΛΙΚΟ DATASET ────────────
    # Τα στατιστικά της resolve_duplicates μετρήθηκαν πριν πεταχτούν τα
    # φάρμακα χωρίς SMILES και οι σειρές χωρίς έκφραση. Αυτός εδώ είναι ο
    # αριθμός που ισχύει για το dataset που όντως εκπαιδεύει το μοντέλο.
    if dup_pairs is not None and len(dup_pairs):
        dup_pairs.to_csv(os.path.join(a.out, "dup_pairs.csv"), index=False)
        final_keys = set(zip(resp["drug_name"],
                             resp["cosmic_id"].astype(np.int64)))
        keep = np.fromiter(
            ((d, int(c)) in final_keys
             for d, c in zip(dup_pairs["drug_name"], dup_pairs["cosmic_id"])),
            dtype=bool, count=len(dup_pairs))
        sub = dup_pairs[keep]
        if len(sub) > 50:
            rs = replicate_stats(sub["ln_ic50_rep1"].to_numpy(),
                                 sub["ln_ic50_rep2"].to_numpy())
            report["target_reliability_final"] = rs
            log(f"αξιοπιστία στόχου ΣΤΟ ΤΕΛΙΚΟ dataset: "
                f"r = {rs['replicate_pearson']:.3f} σε {rs['n_pairs']:,} ζεύγη "
                f"| οροφή PCC ≈ {rs['pcc_ceiling']:.3f} "
                f"| δάπεδο RMSE ≈ {rs['rmse_floor']:.3f}")
        else:
            log(f"μόνο {len(sub)} διπλά ζεύγη επιβιώνουν στο τελικό dataset — "
                f"η αξιοπιστία δεν εκτιμάται αξιόπιστα")

    report["censoring"] = censoring_report(resp)
    report["filters_applied"] = {"drop_censored": bool(a.drop_censored),
                                 "max_fit_rmse": a.max_fit_rmse}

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

    wd = batch.get("within_dataset_dups", {})
    if wd.get("n_keys"):
        print(f"\n  ΘΟΡΥΒΟΣ ΣΤΟΧΟΥ — εντός-dataset διπλά "
              f"({wd['n_keys']:,} κλειδιά):")
        print(f"    διαφορά ln(IC50)  μέση {wd['mean_range']:.3f} | "
              f"διάμεση {wd['median_range']:.3f} | max {wd['max_range']:.3f}")

    rs = report.get("target_reliability_final") or wd.get("reliability")
    if rs:
        scope = ("τελικό dataset" if "target_reliability_final" in report
                 else "ακατέργαστο")
        print(f"\n  ΟΡΟΦΗ ΕΠΙΔΟΣΗΣ — από επαναλαμβανόμενες μετρήσεις "
              f"({scope}, {rs['n_pairs']:,} ζεύγη):")
        print(f"    αξιοπιστία r      {rs['replicate_pearson']:.3f}  "
              f"(σ ανά μέτρηση {rs['sigma_per_measurement']:.3f})")
        print(f"    οροφή PCC         {rs['pcc_ceiling']:.3f}")
        print(f"    οροφή R²          {rs['r2_ceiling']:.3f}")
        print(f"    δάπεδο RMSE       {rs['rmse_floor']:.3f} ln(IC50)")

    c = report["censoring"]
    print(f"\n  ΠΟΙΟΤΗΤΑ ΣΤΟΧΟΥ — censoring στη μέγιστη συγκέντρωση:")
    print(f"    censored            {c['n_censored']:,} / {c['n_pairs']:,} "
          f"({c['frac_censored']*100:.1f}%)")
    print(f"    διασπορά ln(IC50)   όλα {c['var_all']:.3f} | "
          f"μόνο uncensored {c['var_uncensored']:.3f}")
    print(f"    φάρμακα >80% censored  {c['drugs_over_80pct_censored']} / "
          f"{c['n_drugs']}")
    if "fit_rmse_median" in c:
        print(f"    RMSE προσαρμογής    διάμεσο {c['fit_rmse_median']:.3f} | "
              f"p95 {c['fit_rmse_p95']:.3f} | "
              f"{c['frac_fit_rmse_over_0_3']*100:.1f}% πάνω από 0,3")
    print(f"\nΓράφτηκε στο: {os.path.abspath(a.out)}")
    print("=" * 62)


if __name__ == "__main__":
    main()
