#!/bin/bash
#SBATCH --job-name=drp-kfold
#SBATCH --partition=obiwan
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/kfold_%A_%a.out
#SBATCH --error=slurm/logs/kfold_%A_%a.err

# ---------------------------------------------------------------------------
# 10-fold blind-drug cross validation, ένα seed ανά array task.
#
# Κάθε task τρέχει ΟΛΑ τα 10 folds ενός seed και παράγει έναν πλήρη φάκελο
# αποτελεσμάτων με δικό του per_run.csv / summary.json. Αυτό είναι επίτηδες:
# το models/geognn3d.py ονομάζει τον φάκελο εξόδου με timestamp, οπότε 30
# ανεξάρτητα tasks θα έφτιαχναν 30 φακέλους που δεν συγκεντρώνονται. Με 3 tasks
# έχεις 3 φακέλους — ένα ανά seed — και η διάσπαση διασπορών βγαίνει σωστά.
#
# Wall clock: όσο ένα seed, δηλαδή ~1/3 του σειριακού χρόνου.
# Με --patience 0 (§5β) ένα seed είναι ~5,7 ώρες, γι' αυτό το όριο
# είναι 10 ώρες και όχι 6.
# ---------------------------------------------------------------------------

set -euo pipefail

SEEDS=(44 42 0)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

FOLDS=10
GENES=1000
SPLIT=blind_drug

# --- περιβάλλον ------------------------------------------------------------
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate drp

PROJECT_ROOT="$HOME/Research/experiments/tdc_drugres_baseline"
cd "$PROJECT_ROOT"

mkdir -p "$PROJECT_ROOT/slurm/logs"

# Τα compute nodes συνήθως δεν έχουν outbound internet. Offline logging και
# συγχρονισμός μετά, από το login node:  wandb sync wandb/offline-run-*
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR="$PROJECT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

# Απενεργοποίηση του tokenizers parallelism warning όταν μπει το ChemBERTa
export TOKENIZERS_PARALLELISM=false

# --- έλεγχοι πριν τρέξουμε -------------------------------------------------
# Το package drp πρέπει να είναι εγκατεστημένο στο conda env, αλλιώς το
# μοντέλο δεν βρίσκει τις κοινές συναρτήσεις. Τα compute nodes δεν έχουν
# internet, οπότε η εγκατάσταση γίνεται ΜΙΑ φορά από το login node.
if ! python -c "import drp.folds" 2>/dev/null; then
    echo "ΣΦΑΛΜΑ: το package drp δεν είναι εγκατεστημένο στο env 'drp'." >&2
    echo "Τρέξε ΜΙΑ φορά από το login node:" >&2
    echo "    conda activate drp && python -m pip install -e $PROJECT_ROOT --no-deps" >&2
    exit 1
fi

for f in dataset/pairs.parquet dataset/expression.npy dataset/genes.csv; do
    if [[ ! -f "$f" ]]; then
        echo "ΣΦΑΛΜΑ: λείπει $f — έκανες rsync το dataset/ ;" >&2
        exit 1
    fi
done

# Η ανάθεση folds ΔΕΝ γράφεται πια από το μοντέλο (§12β2): αν λείπει, το run
# σκάει μετά τη φόρτωση των δεδομένων. Καλύτερα να σκάσει εδώ, στο δευτερόλεπτο.
FOLDS_FILE="dataset/folds_${SPLIT}_s${SEED}_k${FOLDS}.json"
if [[ ! -f "$FOLDS_FILE" ]]; then
    echo "ΣΦΑΛΜΑ: λείπει $FOLDS_FILE — είναι η ταυτότητα του πρωτοκόλλου." >&2
    echo "Γράψ' το και βάλ' το στο git:" >&2
    echo "    python pipeline/make_folds.py --data dataset --split $SPLIT \\" >&2
    echo "           --folds $FOLDS --seeds $SEED" >&2
    exit 1
fi

if [[ ! -f cache/geognn3d_by_smiles.pt ]]; then
    echo "ΠΡΟΣΟΧΗ: λείπει το cache conformers — θα ξαναχτιστεί (λεπτά CPU)," >&2
    echo "         και οι γεωμετρίες MMFF μπορεί να διαφέρουν από τις τοπικές." >&2
fi

echo "=========================================================="
echo "task $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT  job $SLURM_JOB_ID"
echo "node     : $(hostname)"
echo "seed     : $SEED"
echo "folds    : $FOLDS   split: $SPLIT   genes: $GENES"
echo "ξεκίνησε : $(date '+%F %T')"
echo "=========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "----------------------------------------------------------"

# --- το πείραμα ------------------------------------------------------------
# --patience 0: ΔΕΝ απενεργοποιεί την επιλογή best checkpoint, μόνο την
# πρόωρη διακοπή. Με patience 20 τρία folds κόβονταν στο epoch ~20 ενώ το
# βέλτιστο ήταν 60-73, και το R² έπεφτε στο μισό (§5β).
srun python models/geognn3d.py \
    --data     dataset \
    --split    "$SPLIT" \
    --folds    "$FOLDS" \
    --genes    "$GENES" \
    --seeds    "$SEED" \
    --patience 0

echo "----------------------------------------------------------"
echo "τελείωσε : $(date '+%F %T')"
