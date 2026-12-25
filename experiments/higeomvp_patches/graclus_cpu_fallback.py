"""
graclus_cpu_fallback.py -- εφεδρικό graclus χωρίς torch-cluster.

ΧΡΗΣΗ: μόνο αν το `pip install torch-cluster` δεν χτίζεται στο ROCm περιβάλλον.
Μπαίνει στη ρίζα του repo Hi-GeoMVP και εισάγεται ΠΡΙΝ από το train/dump:

    # στην αρχή του train_GeoMVP_5fold.py, πριν το "from torch_geometric.nn import graclus"
    import graclus_cpu_fallback   # noqa: F401  (κάνει monkeypatch αν λείπει το torch-cluster)

Τι κάνει: greedy heavy-edge matching σε σταθερή σειρά κόμβων, που είναι ο
πυρήνας του graclus για γράφο χωρίς βάρη ακμών (το Hi-GeoMVP δεν περνά βάρη).
Είναι ΝΤΕΤΕΡΜΙΝΙΣΤΙΚΟ: ίδιος γράφος -> ίδια clusters, κάθε φορά. Αυτό είναι
απαραίτητο, γιατί τα clusters καθορίζουν πόσοι κόμβοι μένουν μετά το max_pool
και άρα τα σχήματα των επόμενων Linear· αν αλλάξουν μεταξύ εκπαίδευσης και
εξαγωγής, το state_dict δεν φορτώνει.

ΠΡΟΣΟΧΗ: δεν είναι bit-identical με το torch-cluster. Αν εκπαιδεύσεις με αυτό,
ΠΡΕΠΕΙ να κάνεις και την εξαγωγή με το ίδιο (ή, καλύτερα, να δώσεις στο
dump_higeo_preds.py το --cluster_pth που έσωσε η εκπαίδευση).
"""
import numpy as np


def greedy_match(row, col, num_nodes):
    """Greedy matching σε σταθερή σειρά. Επιστρέφει cluster ids (np.int64).

    row, col: οι δύο γραμμές του edge_index (κάθε ακμή και στις δύο κατευθύνσεις
    ή όχι -- δεν έχει σημασία, χτίζουμε συμμετρικές γειτονιές).
    """
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)

    # συμμετρικές γειτονιές, ταξινομημένες -> ντετερμινιστική σειρά
    r = np.concatenate([row, col])
    c = np.concatenate([col, row])
    keep = r != c                      # πέτα self-loops
    r, c = r[keep], c[keep]
    order = np.lexsort((c, r))
    r, c = r[order], c[order]
    # CSR-style δείκτες
    indptr = np.searchsorted(r, np.arange(num_nodes + 1))

    cluster = np.full(num_nodes, -1, dtype=np.int64)
    for u in range(num_nodes):
        if cluster[u] != -1:
            continue
        mate = -1
        for k in range(indptr[u], indptr[u + 1]):
            v = c[k]
            if cluster[v] == -1 and v != u:
                mate = v
                break
        cluster[u] = u
        if mate != -1:
            cluster[mate] = u
    return cluster


def graclus(edge_index, weight=None, num_nodes=None):
    """Υπογραφή συμβατή με torch_geometric.nn.graclus."""
    import torch
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1 if edge_index.numel() else 0
    ei = edge_index.detach().cpu().numpy()
    cl = greedy_match(ei[0], ei[1], int(num_nodes))
    return torch.from_numpy(cl).to(edge_index.device)


def _patch():
    """Κάνει patch ΜΟΝΟ αν το graclus του PyG δεν δουλεύει πραγματικά.

    Λειτουργικός έλεγχος, όχι έλεγχος εξαρτήσεων: ανάλογα με την έκδοση το PyG
    στηρίζεται σε torch-cluster (<=2.4) ή σε pyg-lib (>=2.5), και κανένα από τα
    δύο δεν προμηθεύει ROCm wheels αξιόπιστα. Δοκιμάζουμε μια πραγματική κλήση
    σε γράφο 4 κόμβων και κρατάμε το δικό μας αν σκάσει.
    """
    import torch
    import torch_geometric.nn as pyg_nn
    probe = torch.tensor([[0, 1, 2], [1, 2, 3]])
    try:
        out = pyg_nn.graclus(edge_index=probe, num_nodes=4)
        if out is not None and len(out) == 4:
            return False                      # το κανονικό graclus δουλεύει
        reason = "επέστρεψε απρόσμενο σχήμα"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"

    pyg_nn.graclus = graclus
    try:
        import torch_geometric.nn.pool as pyg_pool
        pyg_pool.graclus = graclus
    except Exception:
        pass
    print(f"[graclus_cpu_fallback] το graclus του PyG δεν δουλεύει ({reason})")
    print("[graclus_cpu_fallback] -> εφεδρικό graclus ΕΝΕΡΓΟ (CPU, ντετερμινιστικό)")
    return True


def _selftest():
    # 1) μονοπάτι 0-1-2-3: αναμένουμε 2 clusters, {0,1} και {2,3}
    row = np.array([0, 1, 2]); col = np.array([1, 2, 3])
    cl = greedy_match(row, col, 4)
    ok = len(set(cl.tolist())) == 2 and cl[0] == cl[1] and cl[2] == cl[3]
    print(f"μονοπάτι 4 κόμβων -> {cl.tolist()}  (αναμ. 2 clusters)  {'OK' if ok else 'FAIL'}")

    # 2) απομονωμένος κόμβος μένει μόνος του
    cl = greedy_match(np.array([0]), np.array([1]), 3)
    ok2 = cl[0] == cl[1] and cl[2] != cl[0]
    print(f"με απομονωμένο    -> {cl.tolist()}  {'OK' if ok2 else 'FAIL'}")

    # 3) ντετερμινισμός σε τυχαίο γράφο + κάθε κόμβος σε ακριβώς ένα cluster,
    #    και κανένα cluster με >2 κόμβους (matching)
    rng = np.random.default_rng(0)
    n = 500
    e = rng.integers(0, n, size=(2, 3000))
    a = greedy_match(e[0], e[1], n)
    b = greedy_match(e[0], e[1], n)
    det = np.array_equal(a, b)
    sizes = np.bincount(np.unique(a, return_inverse=True)[1])
    ok3 = det and a.min() >= 0 and sizes.max() <= 2
    print(f"τυχαίος γράφος     -> ντετερμινιστικό={det}, clusters={len(sizes)}, "
          f"max μέγεθος={sizes.max()}  {'OK' if ok3 else 'FAIL'}")

    # 4) μεγάλος γράφος: χρόνος
    import time
    n = 8046
    e = rng.integers(0, n, size=(2, 60000))
    t0 = time.time()
    greedy_match(e[0], e[1], n)
    print(f"8046 κόμβοι/60k ακμές -> {time.time()-t0:.2f}s")

    print("\nSELFTEST:", "OK" if (ok and ok2 and ok3) else "FAILED")
    return 0 if (ok and ok2 and ok3) else 1


if __name__ == '__main__':
    import sys
    sys.exit(_selftest())
else:
    try:
        _patch()
    except Exception as exc:          # το PyG μπορεί να μην έχει φορτωθεί ακόμα
        print(f"[graclus_cpu_fallback] το patch δεν εφαρμόστηκε: {exc}")
