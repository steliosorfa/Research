"""
Έλεγχος των αλλαγών στο models/geognn3d.py ΧΩΡΙΣ torch/rdkit.

Οι τρεις συναρτήσεις εξάγονται από το ΠΡΑΓΜΑΤΙΚΟ αρχείο με ast και
εκτελούνται με stubs, ώστε να ελέγχεται ο κώδικας που θα τρέξει, όχι ένα
αντίγραφό του. Το ast χρειάζεται επειδή το geognn3d.py εισάγει torch και
torch_geometric στο module level.

Από το refactor, οι πρωτογενείς συναρτήσεις της ανάθεσης (assign_groups,
fold_of_row, split_masks, ...) ζουν στο drp.folds, που είναι καθαρό από
torch — τις εισάγουμε κανονικά και τις περνάμε στο namespace της exec.

    python tests/test_patch.py
"""
import ast
import json
import os
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from drp.folds import (GROUP_COL, assign_groups, extra_groups,
                       file_path as _folds_file_path, fold_of_row,
                       load_assignment, split_masks)

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "models", "geognn3d.py")
WANTED = {"make_folds", "early_stop_report", "folds_file_path"}

tree = ast.parse(open(SRC, encoding="utf-8").read(), SRC)
picked = [n for n in tree.body
          if isinstance(n, ast.FunctionDef) and n.name in WANTED]
assert {n.name for n in picked} == WANTED, \
    f"δεν βρέθηκαν: {WANTED - {n.name for n in picked}}"

@dataclass
class Cfg:
    split_type: str = "blind_drug"
    n_folds: int = 10
    val_folds: int = 1
    use_folds_file: bool = True
    data_dir: str = "."


ns: Dict[str, Any] = {
    "np": np, "pd": pd, "wilcoxon": wilcoxon,
    "os": os, "json": json, "time": time,
    "Dict": Dict, "Any": Any, "Tuple": Tuple, "Optional": Optional,
    "Config": Cfg,                      # μόνο για τα annotations
    "log": lambda m: print("   [log]", m),
    # οι πρωτογενείς συναρτήσεις, από τη μία πηγή
    "GROUP_COL": GROUP_COL, "assign_groups": assign_groups,
    "extra_groups": extra_groups, "_folds_file_path": _folds_file_path,
    "fold_of_row": fold_of_row, "load_assignment": load_assignment,
    "split_masks": split_masks,
}
# Το `from __future__ import annotations` μπαίνει μπροστά ώστε οι
# υπογραφές να μην αποτιμώνται: αλλιώς κάθε νέο annotation στο πηγαίο
# αρχείο θα έσπαγε αυτό το test με NameError.
_future = ast.ImportFrom(module="__future__",
                         names=[ast.alias(name="annotations", asname=None)],
                         level=0)
_mod = ast.fix_missing_locations(
    ast.Module(body=[_future] + picked, type_ignores=[]))
exec(compile(_mod, SRC, "exec"), ns)
make_folds = ns["make_folds"]
early_stop_report = ns["early_stop_report"]
folds_file_path = ns["folds_file_path"]




def toy(n_groups=416, rows_per=660, seed=1):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), rows_per)
    # ανομοιόμορφα μεγέθη, όπως στα πραγματικά δεδομένα
    keep = rng.random(len(g)) > 0.25
    return pd.DataFrame({"canon": g[keep], "cell_row": rng.integers(0, 700, keep.sum())})


def test_val_folds_1_unchanged():
    """val_folds=1 πρέπει να δίνει ΑΚΡΙΒΩΣ το παλιό σχήμα 80/10/10."""
    p = toy()
    folds = make_folds(p, Cfg(n_folds=10, val_folds=1), seed=44)
    assert len(folds) == 10
    fr = np.array([[i["n_train"], i["n_val"], i["n_test"]] for *_, i in folds],
                  dtype=float)
    fr /= len(p)
    assert abs(fr[:, 0].mean() - 0.80) < 0.01, fr[:, 0].mean()
    assert abs(fr[:, 1].mean() - 0.10) < 0.01, fr[:, 1].mean()
    assert abs(fr[:, 2].mean() - 0.10) < 0.01, fr[:, 2].mean()
    print(f"   αναλογίες: train {fr[:,0].mean():.3f} val {fr[:,1].mean():.3f} "
          f"test {fr[:,2].mean():.3f}")


def test_val_folds_2():
    """val_folds=2 -> 70/20/10 και διπλάσια φάρμακα στο val."""
    p = toy()
    f1 = make_folds(p, Cfg(n_folds=10, val_folds=1), seed=44)
    f2 = make_folds(p, Cfg(n_folds=10, val_folds=2), seed=44)

    v1 = np.mean([i["n_val_groups"] for *_, i in f1])
    v2 = np.mean([i["n_val_groups"] for *_, i in f2])
    assert 1.8 < v2 / v1 < 2.2, (v1, v2)

    fr = np.array([[i["n_train"], i["n_val"], i["n_test"]] for *_, i in f2],
                  dtype=float) / len(p)
    assert abs(fr[:, 0].mean() - 0.70) < 0.015, fr[:, 0].mean()
    assert abs(fr[:, 1].mean() - 0.20) < 0.015, fr[:, 1].mean()
    assert abs(fr[:, 2].mean() - 0.10) < 0.015, fr[:, 2].mean()

    # το test παραμένει ίδιο ανεξάρτητα από val_folds (ίδιος seed)
    for (_, _, t1, _), (_, _, t2, _) in zip(f1, f2):
        assert np.array_equal(t1, t2)
    print(f"   φάρμακα στο val: {v1:.1f} -> {v2:.1f} | "
          f"αναλογίες {fr[:,0].mean():.3f}/{fr[:,1].mean():.3f}/{fr[:,2].mean():.3f}")


def test_disjoint_and_exhaustive():
    """Κάθε group ακριβώς μία φορά στο test, καμία επικάλυψη, για v=1..3."""
    p = toy()
    for v in (1, 2, 3):
        folds = make_folds(p, Cfg(n_folds=10, val_folds=v), seed=7)
        seen = []
        for tr, va, te, _ in folds:
            gtr, gva, gte = (set(p.canon.to_numpy()[tr]),
                             set(p.canon.to_numpy()[va]),
                             set(p.canon.to_numpy()[te]))
            assert not (gtr & gva) and not (gtr & gte) and not (gva & gte)
            assert len(tr) + len(va) + len(te) == len(p)
            seen += list(gte)
        assert len(seen) == len(set(seen)) == p.canon.nunique()
    print("   v=1,2,3: disjoint + εξαντλητικό test")


def test_guards():
    """Οι φρουροί πιάνουν τις αδύνατες ρυθμίσεις με σαφές μήνυμα."""
    p = toy(n_groups=40, rows_per=10)
    for k, v in [(2, 1), (1, 1), (3, 2), (4, 3), (10, 0)]:
        try:
            make_folds(p, Cfg(n_folds=k, val_folds=v), seed=1)
        except ValueError as e:
            print(f"   k={k} v={v}: σωστά απορρίφθηκε — {str(e).splitlines()[0]}")
        else:
            raise AssertionError(f"k={k} v={v} έπρεπε να απορριφθεί")
    # το οριακά έγκυρο πρέπει να περνά
    for k, v in [(3, 1), (4, 2), (5, 3)]:
        folds = make_folds(p, Cfg(n_folds=k, val_folds=v), seed=1)
        assert len(folds) == k
    print("   k=v+2 οριακά: περνά")


def test_seed_sensitivity():
    """Διαφορετικός seed -> διαφορετική διαμέριση· ίδιος seed -> ίδια."""
    p = toy()
    a = make_folds(p, Cfg(), seed=44)
    b = make_folds(p, Cfg(), seed=42)
    c = make_folds(p, Cfg(), seed=44)
    assert np.array_equal(a[0][2], c[0][2]), "ίδιος seed, διαφορετικό fold"
    ga, gb = set(p.canon.to_numpy()[a[0][2]]), set(p.canon.to_numpy()[b[0][2]])
    ov = len(ga & gb) / len(ga)
    assert ov < 0.25, f"επικάλυψη {ov:.2f} — ο seed δεν αλλάζει αρκετά"
    print(f"   επικάλυψη test fold 0 μεταξύ seed 44 και 42: {ov:.1%} "
          f"(τυχαίο ≈ 10%)")


def test_early_stop_report():
    """Τρία σενάρια με γνωστή απάντηση."""
    # 1) το final είναι σταθερά καλύτερο -> premature
    n = 12
    b = np.full(n, 2.60)
    f = b - 0.15
    r = early_stop_report(pd.DataFrame({"test_rmse": b, "final_rmse": f}))
    assert r["verdict"] == "premature", r
    assert r["n_final_better"] == n
    assert abs(r["mean_diff"] + 0.15) < 1e-9
    print(f"   premature: diff {r['mean_diff']:+.3f} p={r['wilcoxon_p']:.4f}")

    # 2) το best είναι καλύτερο -> helps
    r = early_stop_report(pd.DataFrame({"test_rmse": b, "final_rmse": b + 0.3}))
    assert r["verdict"] == "helps", r
    assert r["n_final_better"] == 0
    print(f"   helps     : diff {r['mean_diff']:+.3f}")

    # 3) θόρυβος -> unclear
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.2, n)
    r = early_stop_report(pd.DataFrame({"test_rmse": b,
                                        "final_rmse": b + noise}))
    assert r["verdict"] == "unclear", r
    print(f"   unclear   : diff {r['mean_diff']:+.3f}, "
          f"{r['n_final_better']}/{n} καλύτερα")

    # 4) λείπει η στήλη -> κενό, χωρίς σφάλμα
    assert early_stop_report(pd.DataFrame({"test_rmse": b})) == {}
    # 5) λίγα runs -> κενό
    assert early_stop_report(pd.DataFrame({"test_rmse": b[:2],
                                           "final_rmse": f[:2]})) == {}
    print("   κενές περιπτώσεις: OK")


def test_frozen_folds():
    """
    Το 3d_kfold_v2 ΔΙΑΒΑΖΕΙ την ανάθεση folds· δεν τη γράφει πια (αυτό το
    κάνει το make_folds.py, ώστε να υπάρχει μία πηγή). Εδώ ελέγχεται ότι:
      - με αρχείο: δίνει τα folds του αρχείου, ανεξάρτητα από το σύνολο
        groups αυτού του run
      - χωρίς αρχείο: ΣΚΑΕΙ με οδηγίες, αντί να γράψει δική του ανάθεση
    """
    cfg = Cfg()
    pairs = toy(n_groups=80, rows_per=600, seed=3)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "folds.json")

    # λείπει το αρχείο -> ΣΚΑΕΙ, δεν γράφει
    try:
        make_folds(pairs, cfg, 44, assign_path=p)
        raise AssertionError("έγραψε ανάθεση αντί να σκάσει")
    except SystemExit as e:
        assert "make_folds.py" in str(e), e
    assert not os.path.exists(p), "δεν έπρεπε να γραφτεί αρχείο"
    print("   χωρίς αρχείο -> SystemExit με οδηγίες, κανένα γράψιμο: OK")

    # γράφουμε την ανάθεση όπως το make_folds.py
    groups = pairs["canon"].to_numpy()
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(44)
    order = rng.permutation(len(uniq))
    load = np.zeros(cfg.n_folds, dtype=np.int64)
    assign = {}
    for g, c in zip(uniq[order], counts[order]):
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += c
    saved = {"group_col": "canon", "n_folds": cfg.n_folds, "seed": 44,
             "n_groups": len(assign),
             "assign": {str(g): int(f) for g, f in assign.items()}}
    json.dump(saved, open(p, "w", encoding="utf-8"))

    f1 = make_folds(pairs, cfg, 44, assign_path=p)
    f2 = make_folds(pairs, cfg, 44, assign_path=p)
    for (a, b, c, _), (x, y, z, _) in zip(f1, f2):
        assert np.array_equal(a, x) and np.array_equal(b, y) \
               and np.array_equal(c, z)
    print("   ανάγνωση αρχείου -> ταυτόσημα folds: OK")

    # ανακατεμένες γραμμές -> ίδια groups ανά test fold
    sh = pairs.sample(frac=1.0, random_state=9).reset_index(drop=True)
    f3 = make_folds(sh, cfg, 44, assign_path=p)
    for i in range(cfg.n_folds):
        assert (set(sh["canon"].to_numpy()[f3[i][2]])
                == set(pairs["canon"].to_numpy()[f1[i][2]]))
    print("   ανεξάρτητο από τη σειρά γραμμών: OK")

    # άγνωστο group -> ΣΚΑΕΙ
    neo = pd.concat([pairs, pd.DataFrame({"canon": [999999] * 300,
                                          "cell_row": range(300)})],
                    ignore_index=True)
    try:
        make_folds(neo, cfg, 44, assign_path=p)
        raise AssertionError("δέχτηκε άγνωστο group")
    except ValueError as e:
        assert "999999" in str(e), e
    print("   άγνωστο group -> ValueError: OK")

    # υποσύνολο -> τρέχει με ΤΑ ΙΔΙΑ folds (αυτό θέλει το 3D, που πετάει δομές)
    drop = pairs["canon"].unique()[7]
    sub = pairs[pairs.canon != drop].reset_index(drop=True)
    f4 = make_folds(sub, cfg, 44, assign_path=p)
    assert sum(x[3]["n_test_groups"] for x in f4) == 79
    for i in range(cfg.n_folds):
        assert (set(sub["canon"].to_numpy()[f4[i][2]])
                == set(pairs["canon"].to_numpy()[f1[i][2]]) - {drop})
    print("   υποσύνολο groups -> ΙΔΙΑ ανάθεση: OK")

    # ασυμβατότητες
    for bad in ({"n_folds": 5}, {"seed": 7}, {"group_col": "cell_row"}):
        q = os.path.join(d, "bad.json")
        json.dump({**saved, **bad}, open(q, "w", encoding="utf-8"))
        try:
            make_folds(pairs, cfg, 44, assign_path=q)
            raise AssertionError(f"δέχτηκε ασύμβατο αρχείο: {bad}")
        except ValueError:
            pass
    print("   ασύμβατο αρχείο -> ValueError: OK")

    # --no-folds-file: τοπική ανάθεση, χωρίς αρχείο
    a0 = set(pairs["canon"].to_numpy()[make_folds(pairs, cfg, 44)[0][2]])
    b0 = set(sub["canon"].to_numpy()[make_folds(sub, cfg, 44)[0][2]])
    assert a0 - {drop} != b0
    print(f"   --no-folds-file: τοπική ανάθεση, −1 δομή -> fold 0 κοινά "
          f"{len(a0 & b0)}/{len(a0)} groups (γι' αυτό υπάρχει το αρχείο): OK")

    cfg2 = Cfg(data_dir="/tmp/ds")
    assert folds_file_path(cfg2, 44).endswith("folds_blind_drug_s44_k10.json")
    assert folds_file_path(Cfg(use_folds_file=False), 44) is None
    print("   μονοπάτι + --no-folds-file: OK")


if __name__ == "__main__":
    for fn in [test_val_folds_1_unchanged, test_val_folds_2,
               test_disjoint_and_exhaustive, test_guards,
               test_seed_sensitivity, test_frozen_folds,
               test_early_stop_report]:
        print(f"\n── {fn.__name__}")
        fn()
    print("\nΟΛΑ ΠΕΡΑΣΑΝ")
