#!/usr/bin/env bash
# run_all_higeo.sh -- όλα τα runs του Hi-GeoMVP που χρειάζεται η ανάλυση.
# Τρέχει από τη ρίζα του repo. Επανεκκινήσιμο: παραλείπει ό,τι έχει ήδη
# checkpoint (π.χ. το db part 0 από χθες). FORCE=1 για να τα ξανατρέξει όλα.
#
#   nohup bash run_all_higeo.sh > run_all.log 2>&1 &
#   tail -f run_all.log            # ή: tr '\r' '\n' < run_all.log | tail -3
set -u
cd "$(dirname "$0")"
[ -f train_GeoMVP_5fold.py ] || { echo "ΣΦΑΛΜΑ: τρέξε το από τη ρίζα του repo"; exit 1; }

DEV=${DEV:-0}
BS=${BS:-256}
NW=${NW:-8}
FORCE=${FORCE:-0}
CKPT_NAME="False_OP_0.4.pth"

# Στάδιο 1: cell-blind part 0 -- ΠΙΣΤΟΠΟΙΗΣΗ. Το paper αναφέρει per-drug PCC
#   0,358 στο cb. Αν το dump το αναπαράγει, ο αγωγός μας μετράει το ίδιο
#   πράγμα με τους συγγραφείς. Περισσότερα epochs από το db: στο cb το train
#   έχει ~650 κυτταρικές σειρές, πολύ πιο πλούσιο σήμα από 144 φάρμακα.
# Στάδιο 2: drug-blind parts 1-4 -- το εύρος του δημοσιευμένου νούμερου πάνω
#   στο ΙΔΙΟ σταθερό test set των 17 φαρμάκων.
#               train_type  part  epochs  check_step
RUNS=(
  "cb 0 12 1"
  "db 1  6 1"
  "db 2  6 1"
  "db 3  6 1"
  "db 4  6 1"
)

ts() { date +%H:%M:%S; }
t0=$(date +%s)

echo "=========================================================="
echo "  Hi-GeoMVP -- πλήρης σειρά runs   [$(date)]"
echo "  device=$DEV batch=$BS workers=$NW force=$FORCE"
echo "=========================================================="

for r in "${RUNS[@]}"; do
  read -r TT P EP CS <<< "$r"
  CK="./TB_5_fold/best_model_${TT}_${P}_layernorm/${CKPT_NAME}"
  echo
  echo "---------- [$(ts)] ${TT} part ${P}  (${EP} epochs) ----------"
  if [ "$FORCE" != "1" ] && [ -f "$CK" ]; then
    echo "ΠΑΡΑΛΕΙΨΗ: υπάρχει ήδη $CK"
    continue
  fi
  python train_GeoMVP_5fold.py --train_type "$TT" --part "$P" --device "$DEV" \
         --epochs "$EP" --check_step "$CS" --early_stop_count 1000 \
         --num_workers "$NW" --batch_size "$BS"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "!!! ΑΠΕΤΥΧΕ ${TT} part ${P} (κωδικός $rc) -- συνεχίζω με το επόμενο"
  fi
done

echo
echo "=========================================================="
echo "  [$(ts)] Εξαγωγή προβλέψεων"
echo "=========================================================="
mkdir -p preds
for r in "${RUNS[@]}" "db 0 - -"; do
  read -r TT P _ _ <<< "$r"
  CK="./TB_5_fold/best_model_${TT}_${P}_layernorm/${CKPT_NAME}"
  if [ ! -f "$CK" ]; then
    echo "παράλειψη dump ${TT} part ${P}: δεν υπάρχει checkpoint"
    continue
  fi
  echo "--- dump ${TT} part ${P} ---"
  python dump_higeo_preds.py --train_type "$TT" --part "$P" --device "$DEV" \
         --batch_size "$BS" --out preds/ || echo "!!! dump απέτυχε: ${TT} ${P}"
done

echo
echo "=========================================================="
python summarize_higeo.py --dir preds/
echo
printf "Συνολικός χρόνος: %d λεπτά\n" $(( ($(date +%s) - t0) / 60 ))
echo "ΤΕΛΟΣ [$(date)]"
