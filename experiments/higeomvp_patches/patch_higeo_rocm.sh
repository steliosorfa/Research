#!/usr/bin/env bash
# patch_higeo_rocm.sh -- διορθώσεις συμβατότητας του Hi-GeoMVP για νέο
# torch/sklearn (ROCm 7.2, torch 2.12, python 3.11). Ιδεμποτεντικό: ξανατρέξιμο
# δεν χαλάει τίποτα. Τρέχει από τη ρίζα του repo.
set -euo pipefail
F=train_model/train_test_GeoMVP_5_fold.py
[ -f "$F" ] || { echo "ΣΦΑΛΜΑ: τρέξε το από τη ρίζα του repo Hi-GeoMVP"; exit 1; }
cp -n "$F" "$F.orig"

# 1) sklearn >= 1.6: το όρισμα squared= αφαιρέθηκε από το mean_squared_error
sed -i 's/mean_squared_error(y_true,y_pred, squared=False)/mean_squared_error(y_true, y_pred) ** 0.5/g' "$F"

# 2) torch >= 2.4: το torch.cuda.amp έχει αποσυρθεί υπέρ του torch.amp
sed -i 's/^import torch\.cuda\.amp as amp$/import torch.amp as amp/' "$F"
sed -i "s/scaler = amp\.GradScaler()/scaler = amp.GradScaler('cuda')/" "$F"
sed -i "s/with amp\.autocast():/with amp.autocast('cuda'):/" "$F"

# 3) Το repo ΔΕΝ περιέχει τις κλάσεις DRP_multi_view_ablation / _ablation_drug
#    (ο κώδικας του ablation study δεν ανέβηκε ποτέ). Χρησιμοποιούνται μόνο με
#    --use_raw_gene False. Τις αντικαθιστούμε με stub ώστε να μη σκάει το import.
sed -i 's/^from model\.drp_model\.DRP_nn import DRP_multi_view, DRP_multi_view_ablation, DRP_multi_view_ablation_drug$/from model.drp_model.DRP_nn import DRP_multi_view\ndef _missing_ablation(*a, **k):\n    raise NotImplementedError(\n        "Οι κλάσεις DRP_multi_view_ablation* ΔΕΝ υπαρχουν στο repo Hi-GeoMVP. "\n        "Τρεξε με --use_raw_gene True (default), που χρησιμοποιει DRP_multi_view.")\nDRP_multi_view_ablation = DRP_multi_view_ablation_drug = _missing_ablation/' "$F"

# 4) torch >= 2.9: το όρισμα verbose= αφαιρέθηκε από τους lr_scheduler
sed -i 's/, verbose=True,/,/g; s/verbose=True, //g; s/, verbose=True//g' "$F"

echo "--- έλεγχος ---"
grep -n "mean_squared_error\|import torch.amp\|GradScaler\|autocast\|_missing_ablation\|lr_scheduler\." "$F"
python -c "import ast;ast.parse(open('$F').read());print('syntax OK')"
echo
echo "Αν κάποια γραμμή δείχνει ακόμα squared=False ή torch.cuda.amp,"
echo "το sed δεν βρήκε το μοτίβο -> διόρθωσέ το με το χέρι."
