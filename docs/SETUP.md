# Drug Response Prediction — GDSC1 ∪ GDSC2 + DepMap

Πρόβλεψη `ln(IC50)` για ζεύγη (φάρμακο, κυτταρική σειρά) με 3D γεωμετρικό GNN
στο φάρμακο και gene expression στο κύτταρο.

Διπλωματική — Στυλιανός Ορφανίδης, Χαροκόπειο Πανεπιστήμιο Αθηνών.

---

## 1. Δομή

```
experiments/tdc_drugres_baseline/
├── scripts/
│   ├── build_dataset.py        # κατασκευή dataset από Sanger FTP + PubChem + DepMap
│   ├── 3d_kfold_v2.py          # k-fold runner (τρέχον πείραμα)
│   ├── gdsc_overlap.py
│   ├── cache_raw/
│   │   ├── pubchem_smiles.json # ΣΤΟ GIT — εγγυάται ίδιες δομές σε κάθε μηχανή
│   │   └── *.csv               # raw GDSC, ΕΚΤΟΣ git (rsync)
│   └── dataset/                # ΜΗΝ το φτιάξεις εδώ — το dataset είναι ένα επίπεδο πάνω
├── dataset/                    # έξοδος build_dataset.py
│   ├── pairs.parquet           # ΕΚΤΟΣ git (rsync)
│   ├── expression.npy          # ΕΚΤΟΣ git (rsync, ~56 MB)
│   ├── drugs.csv               # ΣΤΟ git
│   ├── cells.csv               # ΣΤΟ git
│   ├── genes.csv               # ΣΤΟ git
│   ├── report.json             # ΣΤΟ git — provenance του build
│   └── missing_smiles.csv      # ΣΤΟ git
├── cache/
│   └── geognn3d_by_smiles.pt   # ΕΚΤΟΣ git (rsync) — 416 conformers MMFF
├── depmap/                     # ΕΚΤΟΣ git — raw DepMap downloads
├── src/
│   ├── 3d_baseline/            # αρχιτεκτονική διατριβής + παραλλαγές
│   └── baseline_2/             # 2D GINE baseline
├── results/                    # metrics.json, cfg.yaml, history.csv, test_pred*.npy
└── slurm/
    └── run_kfold.sbatch
```

**Τι είναι στο git και τι όχι:** κώδικας, configs (`cfg.yaml`), μετρικές
(`metrics.json`, `per_run.csv`, `summary.json`), καμπύλες εκπαίδευσης
(`history.csv`), προβλέψεις test (`test_pred*.npy`, `test_true*.npy`,
`test_targets.npy`) και τα μεταδεδομένα του dataset. **Εκτός git:** πίνακες
δεδομένων, cache conformers, raw downloads, PNG (αναπαράγονται από τα
`history.csv`), `wandb/`, `literature/`.

Οι προβλέψεις test κρατιούνται επίτηδες: επιτρέπουν υπολογισμό νέας μετρικής,
νέο plot ή στατιστικό τεστ μεταξύ μοντέλων **χωρίς retraining**.

---

## 2. Μεταφορά σε άλλη μηχανή

```bash
git clone <repo> Research
cd Research/experiments/tdc_drugres_baseline

# από τη μηχανή που έχει τα δεδομένα:
rsync -avz --progress dataset/ <host>:~/Research/experiments/tdc_drugres_baseline/dataset/
rsync -avz --progress cache/   <host>:~/Research/experiments/tdc_drugres_baseline/cache/
```

Το `cache/` αξίζει να μεταφερθεί αντί να ξαναχτιστεί: οι γεωμετρίες MMFF δεν
είναι bit-identical μεταξύ εκδόσεων RDKit, και χωρίς αυτό τα αποτελέσματα δεν
συγκρίνονται με τα προηγούμενα.

Το `build_dataset.py` θέλει δίκτυο προς `ftp.sanger.ac.uk`, `pubchem.ncbi.nlm.nih.gov`
και DepMap. Σε compute nodes χωρίς outbound internet δεν τρέχει — γι' αυτό
rsync, όχι rebuild.

---

## 3. Περιβάλλον

| | τοπικά | cluster |
|---|---|---|
| GPU | AMD RX 7800 XT (16 GB) | NVIDIA A100 |
| backend | ROCm 7.2 | CUDA 11.8 |
| torch | 2.12.1+rocm7.2 | 2.1.0+cu118 |
| python | 3.11 (`.venv`) | 3.10 (conda `drp`) |

```bash
# τοπικά
source ~/Desktop/Courses/Research/.venv/bin/activate

# cluster
conda activate drp
```

Οι δύο γραμμές `(null): No such file or directory` στην αρχή κάθε τοπικού run
είναι γνωστό ROCm artifact, αβλαβές.

Το `torch_geometric` του cluster είναι παλιότερο. Αν σκάσει κάτι, τα πρώτα
ύποπτα είναι το `scatter` API και η υπογραφή του `GINEConv`.

**W&B:** entity `steliosorfa4-harokopio-university-of-athens`, project `drp-gdsc1`.
Το κλειδί δεν μπαίνει ποτέ στο repo — `wandb login` μία φορά, γράφεται στο
`~/.netrc`. Σε compute nodes χωρίς δίκτυο:

```bash
export WANDB_MODE=offline
# μετά το job, από το login node:
wandb sync wandb/offline-run-*
```

---

## 4. Το dataset

```bash
cd scripts
python build_dataset.py --out ../dataset
```

Τρέχον build (δες `dataset/report.json` για το αυθεντικό):

| | |
|---|---|
| ζεύγη | 275.636 |
| ονόματα φαρμάκων | 425 |
| **μοναδικές δομές** | **416** |
| κυτταρικές σειρές | 727 (710 μέσω COSMIC ID, 17 μέσω ονόματος) |
| γονίδια | 19.218 |
| από GDSC1 | 126.164 |
| από GDSC2 | 149.472 |

Σχεδιαστικές αποφάσεις:

- **Το `Z_SCORE` αποκλείεται** από τα features — είναι παράγωγο του στόχου
  (target leakage, βλ. PathXDRP).
- Όπου ένα ζεύγος (φάρμακο, κύτταρο) υπάρχει και στα δύο datasets, **προτιμάται
  το GDSC2** (νεότερο assay, CellTiter-Glo). Η συμφωνία των δύο είναι r = 0.811
  με συστηματική μετατόπιση +0.900 σε `ln(IC50)` — γι' αυτό το μοντέλο παίρνει
  **δείκτη dataset** ως επιπλέον feature στο διάνυσμα του κυττάρου.
- **Το split γίνεται στη canonical SMILES, όχι στο όνομα.** 425 ονόματα → 416
  δομές· split στο όνομα θα έβαζε την ίδια δομή σε train και test.
- 117 ονόματα δεν βρήκαν SMILES στο PubChem (92.475 ζεύγη χάθηκαν) — λίστα στο
  `dataset/missing_smiles.csv`. Πιθανή βελτίωση: fallback σε ChEMBL.
- Οι 17 σειρές με `matched_by == "name"` στο `cells.csv` **δεν έχουν ελεγχθεί
  χειροκίνητα** — ανοιχτό σημείο.

---

## 5. Το πείραμα

```bash
cd scripts

# γρήγορος έλεγχος (ένα fold, πραγματικές αναλογίες, ~2 λεπτά)
python 3d_kfold_v2.py --data ../dataset --folds 10 --only-folds 0 \
       --seeds 44 --epochs 5 --no-wandb

# κανονικό: 10 folds × 3 seeds
python 3d_kfold_v2.py --data ../dataset --folds 10 --seeds 44,42,0
```

Flags: `--data --split --folds --seeds --genes --epochs --only-folds --no-wandb`.

Το σχήμα είναι `test = fold i`, `val = fold (i+1) mod k`, `train = υπόλοιπα`,
δηλαδή ~80/10/10. **Χρειάζεται k ≥ 3** — με λιγότερα δεν μένει train set και ο
κώδικας σταματά με σαφές μήνυμα.

### Στο cluster

```bash
sbatch slurm/run_kfold.sbatch      # 3 array tasks, ένα seed το καθένα
```

---

## 6. Πού βρισκόμαστε

Το κεντρικό εύρημα που οδήγησε σε αυτό το πλαίσιο: δύο runs πανομοιότυπα εκτός
από το seed έδωσαν blind-drug test PCC **0.658** και **0.259**. Πλήρες 10-fold
στο παλιό dataset (207 δομές) έδωσε:

```
PCC  = 0.323 ± 0.221   (0.010 – 0.615)
RMSE = 2.659 ± 0.456   (1.982 – 3.380)
```

Το νούμερο 0.702 / 1.861 που αναφέρεται στη διατριβή πέφτει **έξω από το εύρος
και στις δύο μετρικές**, πράγμα που δείχνει διαφορά ρυθμίσεων και όχι τύχη. Για
σύγκριση, το DTLCDR δημοσιεύει σ = 0.147–0.242 σε drug cold start με βέλτιστο
0.621 ± 0.147, και το DeepCDR 0.503. Η μεταβλητότητα είναι λοιπόν φυσιολογική
για το πρόβλημα· το μη αναφερόμενο σ ήταν το πρόβλημα.

Smoke test στο νέο dataset (fold 0, μόνο 5 epochs, ουσιαστικά ανεκπαίδευτο):
PCC 0.5117 · SPM 0.4490 · RMSE 2.3438 · R² 0.1969.

Στα συγκεντρωτικά του πλήρους run, τα δύο νούμερα που κρίνουν τα επόμενα βήματα:

1. **Η τυπική απόκλιση.** Αν δεν πέσει αισθητά από το 0.22 με 416 δομές αντί
   207, το πρόβλημα δεν είναι το μέγεθος του dataset αλλά η αρχιτεκτονική ή το
   validation με ~40 φάρμακα.
2. **`sd_between_seeds` vs `sd_between_folds`.** Αν κυριαρχεί το δεύτερο, η
   μεταβλητότητα είναι βιολογική (ποια φάρμακα έτυχαν στο test) και θεμιτή. Αν
   κυριαρχεί το πρώτο, είναι αστάθεια εκπαίδευσης και πρέπει να διορθωθεί πριν
   από οποιοδήποτε ablation.

### Σειρά προτεραιότητας μετά το baseline

- 3000 γονίδια αντί 1000 (`--genes 3000`)
- drug-target features — Level C coverage 59,1% στο παλιό dataset (123/208),
  το `target_hgnc_mapping.ipynb` δεν έχει τρέξει ακόμα. Το DTLCDR δείχνει ότι η
  πληροφορία στόχων μόνη (0.563) ξεπερνά τη 2D δομή (0.536), και χρησιμοποιεί
  **προβλεπόμενα** προφίλ στόχων, που παρακάμπτει και το πρόβλημα κάλυψης και
  την αντίρρηση διαρροής
- ChemBERTa με `concat` fusion. Το `gate` έδωσε PCC 0.503 (w_geo 0.740 ±
  0.167), χειρότερα από baseline, αλλά η σύγκριση ήταν άκυρη: δεν είχε τρέξει
  πρώτα matched baseline και το gate αλλάζει δύο πράγματα μαζί
