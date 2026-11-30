"""
Prepare OSSL v1.2 Vis-NIR multi-spectrometer soil spectroscopy benchmark
(450-2450 nm at 10 nm grid -> 201 clean channels, covering Metrohm NIRS XDS,
ASD Labspec 2500, and ASD FieldSpec Pro FR across global geographic clusters).

Creates a deterministic, SHA-256 locked split with BOTH:
  - Cross-Region/Instrument group IDs (5-deg lat/lon tile x spectrometer model, ~60+ independent regions)
  - Pure Cross-Spectrometer metadata (3 distinct spectrometer models)
"""
import gzip, csv, json, hashlib, collections, os
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
CACHE_DIR = str(get_raw_dir())
OUT_DIR = str(get_data_dir() / "ossl_visnir")
os.makedirs(OUT_DIR, exist_ok=True)

WLS = list(range(450, 2451, 10))  # 201 wavelengths (450..2450 nm, 10 nm step)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    site_path = os.path.join(CACHE_DIR, "ossl_soilsite_L0_v1.2.csv.gz")
    lab_path = os.path.join(CACHE_DIR, "ossl_soillab_L1_v1.2.csv.gz")
    vis_path = os.path.join(CACHE_DIR, "ossl_visnir_L0_v1.2.csv.gz")

    # 1. Load site coords (point or county fallback) & country/project
    site = {}
    with gzip.open(site_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            uid = r["id.layer_uuid_txt"]
            lat, lon = np.nan, np.nan
            for lk, lonk in [
                ("latitude.point_wgs84_dd", "longitude.point_wgs84_dd"),
                ("latitude.county_wgs84_dd", "longitude.county_wgs84_dd"),
            ]:
                try:
                    la = float(r.get(lk, ""))
                    lo = float(r.get(lonk, ""))
                    if np.isfinite(la) and np.isfinite(lo):
                        lat, lon = la, lo
                        break
                except Exception:
                    pass
            site[uid] = (lat, lon, r.get("location.country_iso.3166_txt", ""), r.get("id.project_ascii_txt", ""))

    # 2. Load harmonized L1 lab properties
    lab = {}
    with gzip.open(lab_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            uid = r["id.layer_uuid_txt"]
            def fval(k):
                v = r.get(k, "")
                if v in ("", "NA", "NaN"): return np.nan
                try: return float(v)
                except: return np.nan
            lab[uid] = (
                fval("oc_usda.c729_w.pct"),
                fval("clay.tot_usda.a334_w.pct"),
                fval("ph.h2o_usda.a268_index"),
            )

    # 3. Read Vis-NIR spectra (450..2450 nm at 10 nm step)
    # To keep benchmark fast and balanced across all 3 spectrometer families,
    # retain ALL ICRAF.ISRIC (~4,073), deterministic hash subsample up to 6,000 KSSL and 6,000 LUCAS
    # (total ~16,000 real spectra across all 3 spectrometer models & ~60+ spatial-instrument groups!)
    rows_buf = []
    with gzip.open(vis_path, "rt", encoding="utf-8") as f:
        r = csv.reader(f)
        hdr = next(r)
        i_ds = hdr.index("dataset.code_ascii_txt")
        i_id = hdr.index("id.layer_uuid_txt")
        i_mod = hdr.index("scan.visnir.model.name_utf8_txt")
        wl_idxs = [hdr.index(f"scan_visnir.{w}_ref") for w in WLS]

        for row in r:
            ds = row[i_ds]
            mod = row[i_mod]
            if not mod:
                continue
            uid = row[i_id]
            if uid not in lab:
                continue
            oc, clay, ph = lab[uid]
            if not (np.isfinite(oc) or np.isfinite(clay) or np.isfinite(ph)):
                continue
            vals = [row[i] for i in wl_idxs]
            if any(v in ("", "NA", "NaN") for v in vals):
                continue
            # Deterministic hash priority for balanced retention
            h_uid = hashlib.sha256(f"OSSL_SAMPLE_V1|{uid}".encode()).hexdigest()
            lat, lon, ctry, proj = site.get(uid, (np.nan, np.nan, "", ""))
            if np.isfinite(lat) and np.isfinite(lon):
                tile = f"{int(np.floor(lat/5.0))*5}_{int(np.floor(lon/5.0))*5}"
            else:
                tile = f"NOCOORD_{ctry or proj[:12] or 'UNK'}"
            grp = f"{ds}|{mod[:12]}|{tile}"
            rows_buf.append((ds, mod, grp, h_uid, uid, oc, clay, ph, vals))

    # Balance across the 3 datasets cleanly (deterministic hash order)
    by_ds = collections.defaultdict(list)
    for item in rows_buf:
        by_ds[item[0]].append(item)

    selected = []
    CAP = {"LUCAS.SSL": 6000, "KSSL.SSL": 6000, "ICRAF.ISRIC": 5000, "LUCAS.WOODWELL.SSL": 600}
    for ds, items in sorted(by_ds.items()):
        items.sort(key=lambda x: x[3])
        selected.extend(items[:CAP.get(ds, 5000)])

    # Merge tiny groups (< 25 samples) into a per-dataset OTHER bucket? Better: keep groups >= 30 as explicit groups,
    # filter out tiny stray singletons so every physical group has n >= 30!
    grp_cnt = collections.Counter(x[2] for x in selected)
    selected = [x for x in selected if grp_cnt[x[2]] >= 30]

    # Deterministic 60/40 split by geographic-instrument group (within each dataset so BOTH DEV and CONFIRM span all 3 spectrometers!)
    all_grps = sorted({x[2] for x in selected})
    dev_grps, con_grps = set(), set()
    by_ds_grps = collections.defaultdict(list)
    for g in all_grps:
        by_ds_grps[g.split("|")[0]].append(g)
    for ds, gs in sorted(by_ds_grps.items()):
        gs_s = sorted(gs, key=lambda g: (grp_cnt[g], hashlib.sha256(f"OSSL_G1|{g}".encode()).hexdigest()))
        for start in range(0, len(gs_s), 5):
            blk = gs_s[start:start+5]
            blk_h = sorted(blk, key=lambda g: hashlib.sha256(f"OSSL_GASSIGN|{g}".encode()).hexdigest())
            n_dev = (len(blk) * 3 + 2) // 5
            dev_grps.update(blk_h[:n_dev])
            con_grps.update(blk_h[n_dev:])

    X = np.array([[float(v) for v in x[8]] for x in selected], dtype=np.float32)
    ds_arr = np.array([x[0] for x in selected])
    mod_arr = np.array([x[1] for x in selected])
    grp_arr = np.array([x[2] for x in selected])
    uid_arr = np.array([x[4] for x in selected])
    y_oc = np.array([x[5] for x in selected], dtype=np.float64)
    y_clay = np.array([x[6] for x in selected], dtype=np.float64)
    y_ph = np.array([x[7] for x in selected], dtype=np.float64)
    split = np.array(["DEV" if x[2] in dev_grps else "CONFIRM" for x in selected])

    np.savez_compressed(
        os.path.join(OUT_DIR, "ossl_visnir.npz"),
        X=X, wavelengths=np.array(WLS, dtype=np.int32),
        uid=uid_arr, dataset=ds_arr, spectrometer=mod_arr,
        group_id=grp_arr, split=split,
        y_oc=y_oc, y_clay=y_clay, y_ph=y_ph,
    )
    summary = {
        "source_visnir_sha256": sha256_file(vis_path),
        "source_lab_sha256": sha256_file(lab_path),
        "n_rows": int(len(selected)),
        "n_wavelengths": len(WLS),
        "n_dev_groups": len(dev_grps),
        "n_confirm_groups": len(con_grps),
        "by_spectrometer": dict(collections.Counter(mod_arr)),
        "by_dataset_split": {
            f"{ds}|{sp}": int(((ds_arr == ds) & (split == sp)).sum())
            for ds in sorted(set(ds_arr)) for sp in ("DEV", "CONFIRM")
        },
        "targets": {
            k: {
                "n_dev": int(((split == "DEV") & np.isfinite(arr) & (arr > 0)).sum()),
                "n_confirm": int(((split == "CONFIRM") & np.isfinite(arr) & (arr > 0)).sum()),
            }
            for k, arr in [("oc", y_oc), ("clay", y_clay), ("ph", y_ph)]
        },
    }
    mp = os.path.join(OUT_DIR, "split_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
