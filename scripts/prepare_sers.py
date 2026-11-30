"""
Prepare Raman4Clinics SERS interlaboratory dataset (Zenodo 3572359, ILSdata.csv)
with strict split by independent European laboratory (labcode).
"""
import csv, json, hashlib, collections, os
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
CSV_PATH = str(get_raw_dir() / "ILSdata.csv")
OUT_DIR = str(get_data_dir() / "sers")
os.makedirs(OUT_DIR, exist_ok=True)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    src_sha = sha256_file(CSV_PATH)
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        hdr = next(r)
        wn = np.array([float(c) for c in hdr[9:]], dtype=np.float32)
        rows = list(r)

    labs = []
    methods = []
    substrates = []
    lasers = []
    samples = []
    types = []
    concs = []
    batches = []
    X_list = []

    for row in rows:
        try:
            c = float(row[6])
            spec = np.array([float(v) for v in row[9:]], dtype=np.float64)
            if not (np.isfinite(c) and np.all(np.isfinite(spec))):
                continue
        except Exception:
            continue
        labs.append(row[0])
        substrates.append(row[1])
        lasers.append(row[2])
        methods.append(row[3])
        samples.append(row[4])
        types.append(row[5])
        concs.append(c)
        batches.append(row[7])
        X_list.append(spec)

    X = np.stack(X_list, axis=0).astype(np.float32)
    labs = np.array(labs)
    methods = np.array(methods)
    concs = np.array(concs, dtype=np.float64)
    types = np.array(types)

    # Check lab x method structure
    lm = np.array([f"{l}__{m}" for l, m in zip(labs, methods)])
    print("SERS valid rows:", len(concs), "n_wavenumbers:", len(wn))
    print("Unique labs:", len(set(labs)), "Unique lab__method:", len(set(lm)))
    print("Conc summary (pos):", int((concs > 0).sum()), "min pos:", float(concs[concs > 0].min()), "max:", float(concs.max()))
    for l in sorted(set(labs)):
        m = labs == l
        print(f"  {l}: n={m.sum()}, methods={sorted(set(methods[m]))}, pos={(concs[m]>0).sum()}")

    # Deterministic 60/40 split by labcode (independent laboratories!)
    all_labs = sorted(set(labs))
    lab_cnt = collections.Counter(labs)
    labs_sorted = sorted(all_labs, key=lambda l: (lab_cnt[l], hashlib.sha256(f"SERS_V1|{l}".encode()).hexdigest()))
    dev_labs, con_labs = set(), set()
    for start in range(0, len(labs_sorted), 5):
        blk = labs_sorted[start:start+5]
        blk_h = sorted(blk, key=lambda l: hashlib.sha256(f"SERS_ASSIGN_V1|{l}".encode()).hexdigest())
        n_dev = (len(blk) * 3 + 2) // 5
        dev_labs.update(blk_h[:n_dev])
        con_labs.update(blk_h[n_dev:])

    split = np.array(["DEV" if l in dev_labs else "CONFIRM" for l in labs])
    np.savez_compressed(
        os.path.join(OUT_DIR, "sers_full.npz"),
        X=X, wavenumbers=wn, labcode=labs, method=methods, lab_method=lm,
        substrate=np.array(substrates), laser=np.array(lasers),
        sample=np.array(samples), sample_type=types, conc=concs,
        batch=np.array(batches), split=split,
    )
    manifest = {
        "source_csv": CSV_PATH,
        "source_sha256": src_sha,
        "n_rows": int(len(concs)),
        "n_wavenumbers": int(len(wn)),
        "dev_labs": sorted(dev_labs),
        "confirm_labs": sorted(con_labs),
        "n_dev_rows": int((split == "DEV").sum()),
        "n_confirm_rows": int((split == "CONFIRM").sum()),
        "n_dev_lab_methods": len(set(lm[split == "DEV"])),
        "n_confirm_lab_methods": len(set(lm[split == "CONFIRM"])),
    }
    mp = os.path.join(OUT_DIR, "split_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("SERS manifest:", json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
