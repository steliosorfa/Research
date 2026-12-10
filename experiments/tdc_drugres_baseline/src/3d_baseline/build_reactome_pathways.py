"""
build_reactome_pathways.py
--------------------------
Φτιάχνει όλα όσα χρειάζεται ο cell encoder από το Reactome:

  1. Γονίδια ανά pathway  (ReactomePathways.gmt, ανθρώπινα, R-HSA-*)
  2. Ιεραρχία             (ReactomePathwaysRelation.txt) -> top-level κατηγορία + βάθος
  3. Φιλτράρισμα          15–300 γονίδια που υπάρχουν στο GDSC, αφαίρεση σχεδόν-διπλών (Jaccard > 0.8)
  4. Κείμενο              Content Service: /ContentService/data/query/<stId> -> summation[].text
  5. (--embed)            text embeddings, στην ΙΔΙΑ σειρά με το mask

Χρήση (από το root του project):
    python src/3d_baseline/build_reactome_pathways.py
    python src/3d_baseline/build_reactome_pathways.py --embed
    python src/3d_baseline/build_reactome_pathways.py --embed --model pritamdeka/S-PubMedBert-MS-MARCO

Έξοδοι στο --out_dir (default: cache/reactome/):
    reactome_filtered.symbols.gmt   ίδια μορφή με το Hallmark GMT -> δουλεύει με το create_pathway_mask() ως έχει
    reactome_pathways.json          stId, όνομα, κατηγορία, βάθος, γονίδια, κείμενο
    reactome_pathways.csv           σύνοψη για έλεγχο με το μάτι
    reactome_text_emb.pt            {"pathway_ids","pathway_names","texts","emb","model"}   (με --embed)
    raw/                            cache των αρχείων και των JSON του Content Service
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DOWNLOAD_BASE = "https://reactome.org/download/current/"
CONTENT_URL   = "https://reactome.org/ContentService/data/query/{stid}"
UA            = {"User-Agent": "drp-thesis-script/1.0", "Accept": "application/json"}


# ----------------------------------------------------------------------
# Βοηθητικά: κατέβασμα με cache
# ----------------------------------------------------------------------
def http_get(url: str, retries: int = 3, sleep_s: float = 0.3) -> bytes:
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(sleep_s * 2 * attempt)
    raise RuntimeError(f"GET {url} failed after {retries} tries: {last}")


def ensure_file(path: str, url: str, unzip_member: str | None = None) -> str:
    """Αν δεν υπάρχει τοπικά, το κατεβάζει (και το αποσυμπιέζει αν είναι zip)."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print(f"  κατεβάζω {url}")
    data = http_get(url)
    if unzip_member:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith(unzip_member))
            data = z.read(name)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ----------------------------------------------------------------------
# 1. GMT του Reactome:  όνομα \t R-HSA-xxxx \t gene1 \t gene2 ...
# ----------------------------------------------------------------------
def read_reactome_gmt(path: str) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3:
                continue
            name, stid = row[0].strip(), row[1].strip()
            if not stid.startswith("R-HSA-"):
                continue
            out[stid] = {"name": name, "genes": {g.strip() for g in row[2:] if g.strip()}}
    return out


# ----------------------------------------------------------------------
# 2. Ιεραρχία
# ----------------------------------------------------------------------
def read_hierarchy(names_path: str, rel_path: str):
    names = {}
    with open(names_path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3 and row[2] == "Homo sapiens":
                names[row[0]] = row[1]

    parents = defaultdict(list)
    with open(rel_path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 2 and row[0].startswith("R-HSA-") and row[1].startswith("R-HSA-"):
                parents[row[1]].append(row[0])

    cache = {}

    def roots_and_depth(stid, seen=()):
        """top-level πρόγονοι + ελάχιστο βάθος από την κορυφή (top-level = 0)."""
        if stid in cache:
            return cache[stid]
        ps = [p for p in parents.get(stid, []) if p not in seen]
        if not ps:
            res = ({stid}, 0)
        else:
            tops, depth = set(), 10**9
            for p in ps:
                t, d = roots_and_depth(p, seen + (stid,))
                tops |= t
                depth = min(depth, d + 1)
            res = (tops, depth)
        cache[stid] = res
        return res

    anc_cache = {}

    def ancestors(stid, seen=()):
        """όλοι οι πρόγονοι (μαζί με το ίδιο το pathway)."""
        if stid in anc_cache:
            return anc_cache[stid]
        out = {stid}
        for p in parents.get(stid, []):
            if p not in seen:
                out |= ancestors(p, seen + (stid,))
        anc_cache[stid] = out
        return out

    return names, roots_and_depth, ancestors


def exclude_branches(pw: dict, names: dict, ancestors, patterns: list[str]) -> dict:
    """Βγάζει κάθε pathway που το ίδιο ή κάποιος πρόγονός του ταιριάζει σε ένα pattern (case-insensitive)."""
    if not patterns:
        return pw
    pats = [p.lower() for p in patterns]
    keep, dropped = {}, defaultdict(int)
    for stid, d in pw.items():
        labels = [names.get(a, "") for a in ancestors(stid)] + [d["name"]]
        hit = next((p for p in pats for l in labels if p in l.lower()), None)
        if hit:
            dropped[hit] += 1
        else:
            keep[stid] = d
    for p, n in dropped.items():
        print(f"  εξαιρέθηκαν {n:>4} pathways για '{p}'")
    return keep


# ----------------------------------------------------------------------
# 3. Φιλτράρισμα: μέγεθος στο GDSC + αφαίρεση σχεδόν-διπλών
# ----------------------------------------------------------------------
def filter_pathways(pw: dict, gdsc_genes: set, min_g: int, max_g: int, jaccard: float,
                    child_cover: float | None = None, ancestors=None):
    cand = []
    for stid, d in pw.items():
        g = d["genes"] & gdsc_genes
        if min_g <= len(g) <= max_g:
            cand.append((stid, g))
    print(f"  μετά το φίλτρο μεγέθους ({min_g}–{max_g} γονίδια στο GDSC): {len(cand)}")

    # μικρότερα (πιο ειδικά) πρώτα -> αυτά κρατάμε όταν δύο σχεδόν ταυτίζονται
    cand.sort(key=lambda t: (len(t[1]), t[0]))
    genes = sorted(set().union(*[g for _, g in cand])) if cand else []
    col = {g: j for j, g in enumerate(genes)}
    M = np.zeros((len(cand), len(genes)), dtype=np.float32)
    for i, (_, g) in enumerate(cand):
        M[i, [col[x] for x in g]] = 1.0
    sizes = M.sum(1)
    inter = M @ M.T
    union = sizes[:, None] + sizes[None, :] - inter
    J = inter / np.maximum(union, 1)

    keep = []
    for i in range(len(cand)):
        if all(J[i, k] <= jaccard for k in keep):
            keep.append(i)
    print(f"  μετά την αφαίρεση σχεδόν-διπλών (Jaccard > {jaccard}): {len(keep)}")

    # Γονέας που καλύπτεται από τα παιδιά του: αν τα ήδη κρατημένα απόγονά του
    # καλύπτουν >= child_cover των γονιδίων του, είναι πλεονασμός -> έξω.
    if child_cover is not None and ancestors is not None:
        kept2 = []
        for i in keep:                       # αύξουσα σειρά μεγέθους: τα παιδιά έρχονται πρώτα
            stid_i, g_i = cand[i]
            desc = [cand[k][1] for k in kept2 if stid_i in ancestors(cand[k][0]) and cand[k][0] != stid_i]
            covered = len(g_i & set().union(*desc)) / len(g_i) if desc else 0.0
            if covered < child_cover:
                kept2.append(i)
        print(f"  μετά την αφαίρεση γονέων που καλύπτονται από παιδιά (>= {child_cover:.0%}): {len(kept2)}")
        keep = kept2
    return [(cand[i][0], cand[i][1]) for i in keep]


# ----------------------------------------------------------------------
# 4. Κείμενο από το Content Service
# ----------------------------------------------------------------------
TAG_RE  = re.compile(r"<[^>]+>")
CITE_RE = re.compile(r"\((?:[^()]*?(?:et al\.?|\b(?:19|20)\d{2}[a-z]?\b)[^()]*?)\)")
WS_RE   = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = html.unescape(TAG_RE.sub(" ", s or ""))
    s = CITE_RE.sub("", s)                      # (Smith et al. 2005), (reviewed in ... 2010)
    s = WS_RE.sub(" ", s).replace(" .", ".").replace(" ,", ",")
    return s.strip()


def fetch_summation(stid: str, raw_dir: str, sleep_s: float) -> tuple[str, dict]:
    path = os.path.join(raw_dir, f"{stid}.json")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    else:
        obj = json.loads(http_get(CONTENT_URL.format(stid=stid)).decode("utf-8"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        time.sleep(sleep_s)
    texts = [s.get("text", "") for s in obj.get("summation", []) or [] if isinstance(s, dict)]
    return clean_text(" ".join(texts)), obj


# ----------------------------------------------------------------------
# 5. Embeddings: χωρίζουμε σε κομμάτια που χωράνε στον encoder, μέσος όρος
# ----------------------------------------------------------------------
def chunk_text(text: str, tokenizer, max_tokens: int) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sents:
        cand = (cur + " " + s).strip()
        if cur and len(tokenizer.tokenize(cand)) > max_tokens:
            chunks.append(cur)
            cur = s
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks or [text]


def embed(texts: list[str], model_name: str, names: list[str] | None = None):
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    max_tok = int(getattr(model, "max_seq_length", 256) or 256) - 8
    out = []
    for i, t in enumerate(texts):
        prefix = f"{names[i]}: " if names else ""
        n_pre = len(model.tokenizer.tokenize(prefix)) if prefix else 0
        chunks = chunk_text(t, model.tokenizer, max_tok - n_pre)
        # κάθε κομμάτι ξεκινά με το όνομα του pathway, ώστε να μη «χάνεται» στα μεγάλα κείμενα
        chunks = [c if (j == 0 or not prefix) else prefix + c for j, c in enumerate(chunks)]
        e = model.encode(chunks, convert_to_tensor=True, normalize_embeddings=True)
        w = torch.tensor([len(model.tokenizer.tokenize(c)) for c in chunks],
                         dtype=e.dtype, device=e.device)
        v = (e * w[:, None]).sum(0) / w.sum()
        out.append(torch.nn.functional.normalize(v, dim=0).cpu())
        if (i + 1) % 50 == 0:
            print(f"    embedded {i + 1}/{len(texts)}")
    return torch.stack(out).float(), torch


def print_neighbours(names, emb, k=3, n_show=25):
    sim = emb @ emb.T
    sim.fill_diagonal_(-1)
    print(f"\nΠλησιέστεροι γείτονες (cosine), πρώτα {n_show} pathways:")
    for i in range(min(n_show, len(names))):
        top = sim[i].topk(k)
        nb = " | ".join(f"{names[j][:40]} ({s:.2f})"
                        for s, j in zip(top.values.tolist(), top.indices.tolist()))
        print(f"  {names[i][:45]:<45} -> {nb}")


# ----------------------------------------------------------------------
def load_gdsc_symbols(args) -> list[str]:
    if args.gene_symbols_file:                       # για δοκιμές χωρίς TDC
        with open(args.gene_symbols_file) as f:
            return [l.strip() for l in f if l.strip()]
    from tdc.multi_pred import DrugRes
    data = DrugRes(name="GDSC1", path=args.data_path)
    return [str(g) for g in data.get_gene_symbols()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",   default=os.path.join(ROOT, "cache", "reactome"))
    ap.add_argument("--data_path", default=os.path.join(ROOT, "src", "3d_baseline", "data"),
                    help="φάκελος TDC με τα GDSC αρχεία (για τα gene symbols)")
    ap.add_argument("--gene_symbols_file", default=None, help="(δοκιμές) txt με ένα symbol ανά γραμμή")
    ap.add_argument("--min_genes", type=int, default=15)
    ap.add_argument("--max_genes", type=int, default=300)
    ap.add_argument("--jaccard",   type=float, default=0.8)
    ap.add_argument("--sleep",     type=float, default=0.2, help="παύση ανάμεσα στα αιτήματα (s)")
    ap.add_argument("--child_cover", type=float, default=None,
                    help="βγάλε γονέα αν τα κρατημένα παιδιά του καλύπτουν >= τόσο από τα γονίδιά του (π.χ. 0.8)")
    ap.add_argument("--exclude",   nargs="*", default=[],
                    help="κλαδιά της ιεραρχίας προς εξαίρεση, με βάση το όνομα οποιουδήποτε προγόνου "
                         "(π.χ. 'Infectious disease' 'Sensory Perception')")
    ap.add_argument("--embed",     action="store_true")
    ap.add_argument("--model",     default="FremyCompany/BioLORD-2023")
    args = ap.parse_args()

    raw = os.path.join(args.out_dir, "raw")
    cs_dir = os.path.join(raw, "content_service")
    os.makedirs(cs_dir, exist_ok=True)

    # ---- 1. αρχεία Reactome ----
    print("1. Αρχεία Reactome")
    gmt_p = ensure_file(os.path.join(raw, "ReactomePathways.gmt"),
                        DOWNLOAD_BASE + "ReactomePathways.gmt.zip", unzip_member="ReactomePathways.gmt")
    nm_p  = ensure_file(os.path.join(raw, "ReactomePathways.txt"),
                        DOWNLOAD_BASE + "ReactomePathways.txt")
    rel_p = ensure_file(os.path.join(raw, "ReactomePathwaysRelation.txt"),
                        DOWNLOAD_BASE + "ReactomePathwaysRelation.txt")
    pw = read_reactome_gmt(gmt_p)
    names, roots_and_depth, ancestors = read_hierarchy(nm_p, rel_p)
    print(f"  {len(pw)} ανθρώπινα pathways στο GMT")
    pw = exclude_branches(pw, names, ancestors, args.exclude)
    if args.exclude:
        print(f"  μένουν {len(pw)} μετά τις εξαιρέσεις")

    # ---- 2–3. φιλτράρισμα ----
    print("2. GDSC gene symbols + φιλτράρισμα")
    gdsc = load_gdsc_symbols(args)
    print(f"  {len(gdsc)} gene symbols στο GDSC")
    kept = filter_pathways(pw, set(gdsc), args.min_genes, args.max_genes, args.jaccard,
                          child_cover=args.child_cover, ancestors=ancestors)

    # ---- 4. κείμενα ----
    print(f"3. Κείμενα από το Content Service ({len(kept)} pathways, με cache)")
    records, failed = [], []
    for i, (stid, genes) in enumerate(kept, 1):
        name = pw[stid]["name"]
        tops, depth = roots_and_depth(stid)
        try:
            summ, _ = fetch_summation(stid, cs_dir, args.sleep)
        except Exception as e:                       # noqa: BLE001
            print(f"  [{i}/{len(kept)}] {stid} FAILED: {e}")
            failed.append(stid)
            summ = ""
        records.append({
            "stId": stid,
            "name": name,
            "top_level": sorted(names.get(t, t) for t in tops),
            "depth": depth,
            "n_genes_gdsc": len(genes),
            "genes": sorted(genes),
            "summation": summ,
            "text": f"{name}. {summ}".strip(),
        })
        if i % 25 == 0 or i == len(kept):
            print(f"  [{i}/{len(kept)}] {name[:60]}")

    # σταθερή σειρά (κατά stId): ίδια στο GMT, στο json και στα embeddings
    records.sort(key=lambda r: r["stId"])

    # μοναδικά ονόματα για το GMT (row[0] γίνεται pathway_names στο μοντέλο)
    seen = defaultdict(int)
    for r in records:
        seen[r["name"]] += 1
    for r in records:
        r["key"] = r["name"] if seen[r["name"]] == 1 else f"{r['name']} [{r['stId']}]"

    # ---- έξοδοι ----
    gmt_out = os.path.join(args.out_dir, "reactome_filtered.symbols.gmt")
    with open(gmt_out, "w", encoding="utf-8") as f:
        for r in records:
            f.write("\t".join([r["key"], r["stId"]] + r["genes"]) + "\n")
    with open(os.path.join(args.out_dir, "reactome_pathways.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "reactome_pathways.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stId", "name", "top_level", "depth", "n_genes_gdsc", "text_words"])
        for r in records:
            w.writerow([r["stId"], r["name"], "; ".join(r["top_level"]), r["depth"],
                        r["n_genes_gdsc"], len(r["text"].split())])

    # ---- έλεγχοι ----
    no_text = [r["stId"] for r in records if not r["summation"]]
    words   = [len(r["text"].split()) for r in records]
    cover   = set().union(*[set(r["genes"]) for r in records]) if records else set()
    cats    = defaultdict(int)
    for r in records:
        for t in r["top_level"]:
            cats[t] += 1
    print("\nΣύνοψη")
    print(f"  pathways: {len(records)} | χωρίς summation: {len(no_text)} | failed: {len(failed)}")
    print(f"  κάλυψη γονιδίων GDSC: {len(cover)} / {len(gdsc)}  ({100 * len(cover) / max(len(gdsc), 1):.1f}%)")
    if words:
        print(f"  μήκος κειμένου (λέξεις): min={min(words)}  median={int(np.median(words))}  max={max(words)}")
    print("  top-level κατηγορίες:")
    for c, n in sorted(cats.items(), key=lambda t: -t[1])[:15]:
        print(f"    {n:>4}  {c}")
    if records:
        print(f"\nΠαράδειγμα:\n  {records[0]['key']}\n  {records[0]['text'][:400]}...")

    if args.embed:
        print(f"\n4. Embeddings με {args.model}")
        texts = [r["text"] for r in records]
        emb, torch = embed(texts, args.model, names=[r["name"] for r in records])
        torch.save({"pathway_ids": [r["stId"] for r in records],
                    "pathway_names": [r["key"] for r in records],
                    "texts": texts, "emb": emb, "model": args.model},
                   os.path.join(args.out_dir, "reactome_text_emb.pt"))
        print(f"  emb: {tuple(emb.shape)}")
        print_neighbours([r["key"] for r in records], emb)

    print(f"\nΑρχεία στο: {os.path.abspath(args.out_dir)}")
    print(f"Στο μοντέλο: GMT_PATH = '{gmt_out}'")


if __name__ == "__main__":
    main()