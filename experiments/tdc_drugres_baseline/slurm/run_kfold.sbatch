#!/bin/bash
#SBATCH --job-name=drp-kfold
#SBATCH --partition=obiwan
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/kfold_%A_%a.out
#SBATCH --error=slurm/logs/kfold_%A_%a.err

# ---------------------------------------------------------------------------
# 10-fold blind-drug cross validation, ένα seed ανά array task.
#
# Κάθε task τρέχει ΟΛΑ τα 10 folds ενός seed και παράγει έναν πλήρη φάκελο
# αποτελεσμάτων με δικό του per_run.csv / summary.json. Αυτό είναι επίτηδες:
# το 3d_kfold_v2.py ονομάζει τον φάκελο εξόδου με timestamp, οπότε 30
# ανεξάρτητα tasks θα έφτιαχναν 30 φακέλους που δεν συγκεντρώνονται. Με 3 tasks
# έχεις 3 φακέλους — ένα ανά seed — και η διάσπαση διασπορών βγαίνει σωστά.
#
# Wall clock: όσο ένα seed, δηλαδή ~1/3 του σειριακού χρόνου.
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
cd "$PROJECT_ROOT/scripts"

mkdir -p "$PROJECT_ROOT/slurm/logs"

# Τα compute nodes συνήθως δεν έχουν outbound internet. Offline logging και
# συγχρονισμός μετά, από το login node:  wandb sync wandb/offline-run-*
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR="$PROJECT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

# Απενεργοποίηση του tokenizers parallelism warning όταν μπει το ChemBERTa
export TOKENIZERS_PARALLELISM=false

# --- έλεγχοι πριν τρέξουμε -------------------------------------------------
for f in ../dataset/pairs.parquet ../dataset/expression.npy ../dataset/genes.csv; do
    if [[ ! -f "$f" ]]; then
        echo "ΣΦΑΛΜΑ: λείπει $f — έκανες rsync το dataset/ ;" >&2
        exit 1
    fi
done

if [[ ! -f ../cache/geognn3d_by_smiles.pt ]]; then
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
srun python 3d_kfold_v2.py \
    --data   ../dataset \
    --split  "$SPLIT" \
    --folds  "$FOLDS" \
    --genes  "$GENES" \
    --seeds  "$SEED"

echo "----------------------------------------------------------"
echo "τελείωσε : $(date '+%F %T')"
