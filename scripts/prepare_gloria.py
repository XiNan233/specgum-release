"""
Prepare GLORIA full hyperspectral benchmark with strict deduplication
and deterministic SHA-256 locked DEV / BLIND_CONFIRMATION splits by Dataset_ID.

Strictly NO model fitting and NO inspection of confirmation target errors here.
"""
import csv, io, json, hashlib, zipfile, collections, os
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
ZIP_PATH = str(get_raw_dir() / "GLORIA-2022.zip")
OUT_DIR = str(get_data_dir() / "gloria")
os.makedirs(OUT_DIR, exist_ok=True)

WL_START, WL_END = 400, 750
WLS = list(range(WL_START, WL_END + 1))  # 351 wavelengths

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    zip_sha = sha256_file(ZIP_PATH)
    z = zipfile.ZipFile(ZIP_PATH)

    # 1. Read QC flags
    qc = {}
    with z.open("GLORIA_2022/GLORIA_qc_flags.csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            qc[row["GLORIA_ID"]] = {
                "Flagged": row.get("Flagged", ""),
                "Suspect": row.get("Suspect", ""),
                "QWIP_fail": row.get("QWIP_fail", ""),
                "Baseline_shift": row.get("Baseline_shift", ""),
                "Oxygen_signal": row.get("Oxygen_signal", ""),
            }

    # 2. Read Rrs 400-750 nm
    spectra = {}
    spec_hashes = {}
    with z.open("GLORIA_2022/GLORIA_Rrs.csv") as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        hdr = next(r)
        idxs = [hdr.index(f"Rrs_{w}") for w in WLS]
        for row in r:
            gid = row[0]
            vals = [row[i] for i in idxs]
            if any(v in ("", "NA", "NaN", "nan") for v in vals):
                continue
            arr = np.array([float(v) for v in vals], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                continue
            # Require physically plausible positive mean reflectance
            if np.max(arr) <= 0:
                continue
            spectra[gid] = arr
            # Exact spectral fingerprint (rounded to 1e-8 to catch identical optical records)
            spec_hashes[gid] = hashlib.sha256(np.round(arr, 8).tobytes()).hexdigest()

    # 3. Read metadata and targets
    meta_rows = []
    with z.open("GLORIA_2022/GLORIA_meta_and_lab.csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            gid = row["GLORIA_ID"]
            if gid not in spectra:
                continue
            meta_rows.append(row)

    # Deduplicate identical spectra (keep first occurrence by GLORIA_ID sorted order)
    meta_rows.sort(key=lambda x: x["GLORIA_ID"])
    seen_spec = {}
    dedup_rows = []
    dup_count = 0
    for row in meta_rows:
        gid = row["GLORIA_ID"]
        sh = spec_hashes[gid]
        if sh in seen_spec:
            dup_count += 1
            continue
        seen_spec[sh] = gid
        dedup_rows.append(row)

    print(f"GLORIA complete 400-750nm spectra: {len(meta_rows)}, exact duplicates removed: {dup_count}, retained: {len(dedup_rows)}")

    # 4. Deterministic split of Dataset_IDs into 60% DEV / 40% BLIND_CONFIRMATION
    # Sort Dataset_IDs by SHA-256("GLORIA_SPLIT_V1|" + Dataset_ID) for unbiased stratification across sizes
    all_ds = sorted({r["Dataset_ID"] for r in dedup_rows})
    # Stratify by dataset size quartile so DEV and CONFIRM have comparable group-size distributions
    ds_counts = collections.Counter(r["Dataset_ID"] for r in dedup_rows)
    ds_sorted_by_size = sorted(all_ds, key=lambda d: (ds_counts[d], hashlib.sha256(f"GLORIA_V1|{d}".encode()).hexdigest()))
    # Within each block of 5 consecutive size-ordered datasets, assign 3 to DEV and 2 to CONFIRM using deterministic hash
    dev_ds, confirm_ds = set(), set()
    for start in range(0, len(ds_sorted_by_size), 5):
        block = ds_sorted_by_size[start:start+5]
        block_hashed = sorted(block, key=lambda d: hashlib.sha256(f"GLORIA_ASSIGN_V1|{d}".encode()).hexdigest())
        n_dev = (len(block) * 3 + 2) // 5  # 3 of 5
        for d in block_hashed[:n_dev]:
            dev_ds.add(d)
        for d in block_hashed[n_dev:]:
            confirm_ds.add(d)

    # 5. Save arrays and split manifest
    gids = [r["GLORIA_ID"] for r in dedup_rows]
    X = np.stack([spectra[g] for g in gids], axis=0).astype(np.float32)
    ds_arr = np.array([r["Dataset_ID"] for r in dedup_rows])
    inst_arr = np.array([r["Instrument_model"] or "UNKNOWN" for r in dedup_rows])
    split_arr = np.array(["DEV" if r["Dataset_ID"] in dev_ds else "CONFIRM" for r in dedup_rows])

    targets = {}
    for tname in ["Chla", "TSS", "aCDOM440", "Secchi_depth"]:
        vals = np.full(len(dedup_rows), np.nan, dtype=np.float64)
        for i, r in enumerate(dedup_rows):
            v = r.get(tname, "")
            if v not in ("", "NA", "NaN", "nan"):
                try:
                    fv = float(v)
                    if np.isfinite(fv) and fv > 0:
                        vals[i] = fv
                except Exception:
                    pass
        targets[tname] = vals

    qc_flagged = np.array([1 if qc.get(g, {}).get("Flagged") == "1" else 0 for g in gids], dtype=np.int8)
    qc_qwip = np.array([1 if qc.get(g, {}).get("QWIP_fail") == "1" else 0 for g in gids], dtype=np.int8)
    qc_suspect = np.array([1 if qc.get(g, {}).get("Suspect") == "1" else 0 for g in gids], dtype=np.int8)

    np.savez_compressed(
        os.path.join(OUT_DIR, "gloria_full.npz"),
        X=X,
        wavelengths=np.array(WLS, dtype=np.int32),
        gloria_id=np.array(gids),
        dataset_id=ds_arr,
        instrument_model=inst_arr,
        split=split_arr,
        qc_flagged=qc_flagged,
        qc_qwip=qc_qwip,
        qc_suspect=qc_suspect,
        **{f"y_{k}": v for k, v in targets.items()},
    )

    summary = {
        "source_zip": ZIP_PATH,
        "source_zip_sha256": zip_sha,
        "n_retained": len(dedup_rows),
        "n_duplicates_removed": dup_count,
        "wavelengths": [WL_START, WL_END, len(WLS)],
        "dev_datasets": sorted(dev_ds),
        "confirm_datasets": sorted(confirm_ds),
        "n_dev_datasets": len(dev_ds),
        "n_confirm_datasets": len(confirm_ds),
        "targets": {},
    }
    for tname, vals in targets.items():
        m_dev = (split_arr == "DEV") & np.isfinite(vals)
        m_con = (split_arr == "CONFIRM") & np.isfinite(vals)
        dev_groups = sorted(set(ds_arr[m_dev]))
        con_groups = sorted(set(ds_arr[m_con]))
        dev_insts = sorted(set(inst_arr[m_dev]))
        con_insts = sorted(set(inst_arr[m_con]))
        unseen_insts = sorted(set(con_insts) - set(dev_insts))
        summary["targets"][tname] = {
            "n_dev": int(m_dev.sum()),
            "n_confirm": int(m_con.sum()),
            "n_dev_datasets": len(dev_groups),
            "n_confirm_datasets": len(con_groups),
            "n_dev_datasets_ge10": sum(1 for d in dev_groups if ((ds_arr == d) & m_dev).sum() >= 10),
            "n_confirm_datasets_ge10": sum(1 for d in con_groups if ((ds_arr == d) & m_con).sum() >= 10),
            "n_dev_instruments": len(dev_insts),
            "n_confirm_instruments": len(con_insts),
            "unseen_instruments_in_confirm": unseen_insts,
        }

    manifest_path = os.path.join(OUT_DIR, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Manifest SHA256:", sha256_file(manifest_path))
    print(json.dumps(summary["targets"], indent=2))

if __name__ == "__main__":
    main()
