#!/usr/bin/env python3
"""
Υπολογισμός ακριβούς επικάλυψης GDSC1 / GDSC2 (TDC version).

Τρέξε το από οπουδήποτε (οι διαδρομές είναι απόλυτες, βασισμένες στο __file__):
    source .venv/bin/activate
    python scripts/gdsc_overlap.py

Διαβάζει/γράφει στο experiments/tdc_drugres_baseline/data/ ώστε να βρει το ήδη
κατεβασμένο gdsc1.pkl. Το gdsc2.pkl ΔΕΝ υπάρχει ακόμα -> το TDC το κατεβάζει
αυτόματα (~50MB από dataverse.harvard.edu) στον ίδιο φάκελο.

Βγάζει:
  - πόσα μοναδικά φάρμακα / κύτταρα έχει το καθένα
  - πόσα φάρμακα είναι ΚΑΙΝΟΥΡΙΑ στο GDSC2 (το μόνο που μετράει για blind-drug)
  - πόσα ζεύγη (drug, cell) είναι διπλότυπα -> κίνδυνος leakage
  - συσχέτιση των ln(IC50) στα κοινά ζεύγη -> μέγεθος του batch effect
  - γράφει gdsc_merged.csv με έτοιμο το "Option A" merge
"""

import os

import numpy as np
import pandas as pd
from tdc.multi_pred import DrugRes

# ------------------------------------------------------------- paths
# scripts/gdsc_overlap.py  ->  dirname x2  ->  project root (Research/)
_THIS = os.path.abspath(__file__)
_ROOT = os.path.dirname(os.path.dirname(_THIS))
DATA_DIR = os.path.join(_ROOT, "experiments", "tdc_drugres_baseline", "data")
OUT_DIR = os.path.join(_ROOT, "experiments", "tdc_drugres_baseline", "results")
os.makedirs(OUT_DIR, exist_ok=True)

print(f"data dir: {DATA_DIR}")
print(f"  gdsc1.pkl υπάρχει: {os.path.exists(os.path.join(DATA_DIR, 'gdsc1.pkl'))}")
print(f"  gdsc2.pkl υπάρχει: {os.path.exists(os.path.join(DATA_DIR, 'gdsc2.pkl'))}"
      "   (αν False, το TDC το κατεβάζει τώρα)")

# ---------------------------------------------------------------- load
d1 = DrugRes(name="GDSC1", path=DATA_DIR).get_data()
d2 = DrugRes(name="GDSC2", path=DATA_DIR).get_data()

# Στο TDC: Drug_ID, Drug (SMILES), Cell Line_ID, Cell Line (expression), Y
for df, tag in ((d1, "GDSC1"), (d2, "GDSC2")):
    print(f"{tag}: {len(df):>7,} ζεύγη | "
          f"{df['Drug_ID'].nunique():>4} φάρμακα | "
          f"{df['Cell Line_ID'].nunique():>4} κυτταρικές σειρές")

# ------------------------------------------------- ταυτοποίηση φαρμάκων
# Το Drug_ID μπορεί να διαφέρει σε ονοματολογία -> κάνε match και σε SMILES.
def canon(s):
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else None
    except ImportError:
        return s  # fallback: raw SMILES string

print("\nΚανονικοποίηση SMILES...")
for df in (d1, d2):
    df["smi"] = df["Drug"].map(canon)

drugs1_name = set(d1["Drug_ID"].str.lower().str.strip())
drugs2_name = set(d2["Drug_ID"].str.lower().str.strip())
drugs1_smi  = set(d1["smi"].dropna())
drugs2_smi  = set(d2["smi"].dropna())

print(f"\n--- ΕΠΙΚΑΛΥΨΗ ΦΑΡΜΑΚΩΝ ---")
print(f"κατά όνομα : κοινά {len(drugs1_name & drugs2_name):>4} | "
      f"νέα στο GDSC2 {len(drugs2_name - drugs1_name):>4}")
print(f"κατά SMILES: κοινά {len(drugs1_smi  & drugs2_smi ):>4} | "
      f"νέα στο GDSC2 {len(drugs2_smi  - drugs1_smi ):>4}  <-- ΑΥΤΟ ΜΕΤΡΑΕΙ")

cells1 = set(d1["Cell Line_ID"])
cells2 = set(d2["Cell Line_ID"])
print(f"\n--- ΕΠΙΚΑΛΥΨΗ ΚΥΤΤΑΡΩΝ ---")
print(f"κοινά {len(cells1 & cells2):>4} | νέα στο GDSC2 {len(cells2 - cells1):>4}")

# ------------------------------------------------ διπλότυπα ζεύγη + batch effect
d1["pair"] = d1["smi"].astype(str) + "||" + d1["Cell Line_ID"].astype(str)
d2["pair"] = d2["smi"].astype(str) + "||" + d2["Cell Line_ID"].astype(str)

common_pairs = set(d1["pair"]) & set(d2["pair"])
print(f"\n--- ΔΙΠΛΟΤΥΠΑ ΖΕΥΓΗ (drug, cell) ---")
print(f"{len(common_pairs):,} ζεύγη μετρήθηκαν ΚΑΙ στα δύο "
      f"({100*len(common_pairs)/len(d2):.1f}% του GDSC2)")
print("-> αν μείνουν και τα δύο: αντιφατικά labels + leakage στο random split")

if common_pairs:
    m = (d1.groupby("pair")["Y"].mean().rename("y1")
         .to_frame()
         .join(d2.groupby("pair")["Y"].mean().rename("y2"), how="inner"))
    r = np.corrcoef(m["y1"], m["y2"])[0, 1]
    bias = (m["y2"] - m["y1"]).mean()
    sd   = (m["y2"] - m["y1"]).std()
    print(f"\n--- BATCH EFFECT στα κοινά ζεύγη ---")
    print(f"Pearson r(ln IC50_GDSC1, ln IC50_GDSC2) = {r:.3f}")
    print(f"συστηματικό offset (mean GDSC2 - GDSC1) = {bias:+.3f}")
    print(f"τυπική απόκλιση της διαφοράς            = {sd:.3f}")
    print("Σύγκρινε το sd με το RMSE σου (0.97-2.29): αν είναι συγκρίσιμο,")
    print("η ασυμφωνία των δύο assays είναι στην ίδια τάξη με το σφάλμα του μοντέλου.")

# -------------------------------------------------------- Option A merge
new_drug_smis = drugs2_smi - drugs1_smi
d2_new = d2[d2["smi"].isin(new_drug_smis)].copy()

d1_out = d1.copy();    d1_out["dataset_id"] = 0
d2_out = d2_new.copy(); d2_out["dataset_id"] = 1
merged = pd.concat([d1_out, d2_out], ignore_index=True)

print(f"\n--- MERGED DATASET (Option A: μόνο νέα φάρμακα από GDSC2) ---")
print(f"{len(merged):,} ζεύγη | "
      f"{merged['smi'].nunique()} μοναδικά φάρμακα | "
      f"{merged['Cell Line_ID'].nunique()} κυτταρικές σειρές")
print(f"κέρδος: +{len(merged)-len(d1):,} ζεύγη, "
      f"+{merged['smi'].nunique()-d1['smi'].nunique()} φάρμακα")

out_csv = os.path.join(OUT_DIR, "gdsc_merged.csv")
merged.drop(columns=["pair"]).to_csv(out_csv, index=False)
print(f"\nΓράφτηκε: {out_csv}  (στήλη dataset_id: 0=GDSC1, 1=GDSC2)")
print("\nΠΡΟΣΟΧΗ: κάνε το Leave-Drug-Out split πάνω στη στήλη 'smi' του merged,")
print("όχι ξεχωριστά ανά dataset, αλλιώς σπάει το blind σενάριο.")
