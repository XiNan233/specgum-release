"""
Curate two classic, 100% UNCONFOUNDED matched-sample pure-hardware multi-spectrometer NIR benchmarks:
  1. IDRC 2002 Pharmaceutical Tablet Shootout (Eigenvector Archive):
     - 655 pharmaceutical tablets measured on 2 distinct NIR spectrometers (600-1898 nm, 2 nm, 650 ch)
     - Official split preserved verbatim: DEV = calibrate(155) + validate(40) = 195 tablets;
       BLIND CONFIRM = test(460) tablets.
     - Targets: weight, hardness, active ingredient assay.
  2. Cargill Corn NIR (Eigenvector Archive):
     - 80 identical corn samples measured on 3 distinct NIR spectrometers (m5, mp5, mp6; 1100-2498 nm, 2 nm, 700 ch)
     - Targets: moisture, oil, protein, starch.
"""
import os, io, json, hashlib, zipfile
import numpy as np
from scipy.io import loadmat

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
CACHE_DIR = str(get_raw_dir())
DATA_DIR = str(get_data_dir())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mat_from_zip(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        for fn in zf.namelist():
            if fn.endswith(".mat") and not fn.startswith("__MACOSX") and "/._" not in fn:
                return loadmat(io.BytesIO(zf.read(fn)), squeeze_me=False, struct_as_record=False)
    raise FileNotFoundError(f"No .mat in {zip_path}")


def prepare_tablet():
    zp = os.path.join(CACHE_DIR, "nir_shootout_2002.mat.zip")
    mat = load_mat_from_zip(zp)
    wl = mat["calibrate_1"].flat[0].axisscale[1, 0].ravel().astype(np.float64)

    X1_dev = np.vstack([mat["calibrate_1"].flat[0].data, mat["validate_1"].flat[0].data]).astype(np.float64)
    X2_dev = np.vstack([mat["calibrate_2"].flat[0].data, mat["validate_2"].flat[0].data]).astype(np.float64)
    Y_dev = np.vstack([mat["calibrate_Y"].flat[0].data, mat["validate_Y"].flat[0].data]).astype(np.float64)

    X1_con = mat["test_1"].flat[0].data.astype(np.float64)
    X2_con = mat["test_2"].flat[0].data.astype(np.float64)
    Y_con = mat["test_Y"].flat[0].data.astype(np.float64)

    out_dir = os.path.join(DATA_DIR, "nir_tablet")
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "tablet_shootout.npz"),
        wavelengths=wl,
        X1_dev=X1_dev, X2_dev=X2_dev, Y_dev=Y_dev,
        X1_con=X1_con, X2_con=X2_con, Y_con=Y_con,
        target_names=np.array(["weight", "hardness", "assay"]),
    )
    manifest = {
        "source_zip": zp,
        "source_sha256": sha256_file(zp),
        "n_dev_tablets": int(len(Y_dev)),
        "n_confirm_tablets": int(len(Y_con)),
        "n_wavelengths": int(len(wl)),
        "wl_range_nm": [float(wl[0]), float(wl[-1])],
        "spectrometers": ["Instrument_1", "Instrument_2"],
        "dev_target_stats": {
            nm: {"mean": float(Y_dev[:, i].mean()), "std": float(Y_dev[:, i].std()),
                 "min": float(Y_dev[:, i].min()), "max": float(Y_dev[:, i].max())}
            for i, nm in enumerate(["weight", "hardness", "assay"])
        },
        "dev_spec_diff_rmse": float(np.sqrt(np.mean((X1_dev - X2_dev) ** 2))),
    }
    with open(os.path.join(out_dir, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[TABLET]", json.dumps(manifest, indent=2))


def prepare_corn():
    zp = os.path.join(CACHE_DIR, "corn.mat.zip")
    mat = load_mat_from_zip(zp)
    m5 = mat["m5spec"].flat[0].data.astype(np.float64)
    mp5 = mat["mp5spec"].flat[0].data.astype(np.float64)
    mp6 = mat["mp6spec"].flat[0].data.astype(np.float64)
    Y = mat["propvals"].flat[0].data.astype(np.float64)
    wl = np.arange(1100, 2500, 2, dtype=np.float64)

    # Deterministic 60/40 sample split (48 DEV / 32 CONFIRM)
    rng = np.random.RandomState(2026)
    perm = rng.permutation(len(Y))
    idx_dev = np.sort(perm[:48])
    idx_con = np.sort(perm[48:])

    out_dir = os.path.join(DATA_DIR, "nir_corn")
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "corn_nir.npz"),
        wavelengths=wl,
        m5=m5, mp5=mp5, mp6=mp6, Y=Y,
        idx_dev=idx_dev, idx_con=idx_con,
        target_names=np.array(["moisture", "oil", "protein", "starch"]),
    )
    manifest = {
        "source_zip": zp,
        "source_sha256": sha256_file(zp),
        "n_total_samples": int(len(Y)),
        "n_dev_samples": int(len(idx_dev)),
        "n_confirm_samples": int(len(idx_con)),
        "n_wavelengths": int(len(wl)),
        "wl_range_nm": [float(wl[0]), float(wl[-1])],
        "spectrometers": ["m5", "mp5", "mp6"],
        "dev_target_stats": {
            nm: {"mean": float(Y[idx_dev, i].mean()), "std": float(Y[idx_dev, i].std())}
            for i, nm in enumerate(["moisture", "oil", "protein", "starch"])
        },
        "dev_spec_diff_rmse": {
            "m5_mp5": float(np.sqrt(np.mean((m5[idx_dev] - mp5[idx_dev]) ** 2))),
            "m5_mp6": float(np.sqrt(np.mean((m5[idx_dev] - mp6[idx_dev]) ** 2))),
            "mp5_mp6": float(np.sqrt(np.mean((mp5[idx_dev] - mp6[idx_dev]) ** 2))),
        },
    }
    with open(os.path.join(out_dir, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[CORN]", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare_tablet()
    prepare_corn()
