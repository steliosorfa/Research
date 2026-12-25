"""
drp.metrics — η διάσπαση του σφάλματος σε άξονα φαρμάκου / άξονα κυττάρου.

ΜΙΑ υλοποίηση, για όλα τα μοντέλα και για το val κάθε epoch. Προηγουμένως
ζούσε στο analyse_folds.py και την εισήγαγαν με sys.path hacks το
3d_kfold_v2.py και το null_baselines_v2.py.

Καθαρές συναρτήσεις: μόνο numpy/pandas, καμία I/O, άμεσα ελέγξιμες.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def decompose_mse(pred: np.ndarray, true: np.ndarray,
                  drug: np.ndarray) -> Dict[str, float]:
    """
    MSE = (μετατόπιση ανά φάρμακο)² + (σφάλμα εντός φαρμάκου)²

    Για κάθε φάρμακο d: b_d = mean(pred_d) - mean(true_d) είναι η μετατόπιση.
    Το υπόλοιπο σφάλμα, αφού αφαιρεθεί η μετατόπιση, είναι ό,τι το μοντέλο
    χάνει στην κατάταξη μέσα στο φάρμακο.

    Η ταυτότητα είναι ακριβής: mean((p-t)²) = mean(b_d²·w_d) + mean(resid²)
    όπου το άθροισμα γίνεται σταθμισμένα με το πλήθος γραμμών ανά φάρμακο.
    """
    df = pd.DataFrame({"p": pred, "t": true, "d": drug})
    g = df.groupby("d", sort=False)
    bias = (g["p"].transform("mean") - g["t"].transform("mean")).to_numpy()
    resid = (df["p"] - df["t"]).to_numpy() - bias

    mse = float(np.mean((df["p"] - df["t"]) ** 2))
    mse_bias = float(np.mean(bias ** 2))
    mse_resid = float(np.mean(resid ** 2))
    return {
        "mse": mse,
        "mse_from_drug_offset": mse_bias,
        "mse_within_drug": mse_resid,
        "frac_from_drug_offset": mse_bias / mse if mse > 0 else float("nan"),
        "identity_error": abs(mse - (mse_bias + mse_resid)),
    }


def correlation_split(pred: np.ndarray, true: np.ndarray, drug: np.ndarray,
                      min_n: int = 20) -> Dict[str, float]:
    """
    PCC εντός φαρμάκου (μέσος όρος ανά φάρμακο, μόνο φάρμακα με >= min_n
    κύτταρα) και PCC μεταξύ φαρμάκων (στους μέσους όρους ανά φάρμακο).
    """
    df = pd.DataFrame({"p": pred, "t": true, "d": drug})

    within: List[float] = []
    for _, sub in df.groupby("d", sort=False):
        if len(sub) >= min_n:
            r = _pcc(sub["p"].to_numpy(), sub["t"].to_numpy())
            if not np.isnan(r):
                within.append(r)

    m = df.groupby("d", sort=False)[["p", "t"]].mean()
    across = _pcc(m["p"].to_numpy(), m["t"].to_numpy())

    return {
        "pcc_overall": _pcc(pred, true),
        "pcc_within_drug_mean": float(np.mean(within)) if within else float("nan"),
        "pcc_within_drug_median": float(np.median(within)) if within else float("nan"),
        "n_drugs_within": len(within),
        "pcc_across_drugs": across,
        "n_drugs_total": int(df["d"].nunique()),
    }


def spread_stats(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """Συρρίκνωση: αν sd(pred) << sd(true), το μοντέλο παλινδρομεί στον μέσο."""
    sp, st = float(pred.std(ddof=1)), float(true.std(ddof=1))
    return {
        "sd_pred": sp, "sd_true": st,
        "sd_ratio": sp / st if st > 0 else float("nan"),
        "mean_pred": float(pred.mean()), "mean_true": float(true.mean()),
        "offset": float(pred.mean() - true.mean()),
    }
