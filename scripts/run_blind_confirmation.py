"""
Two-stage SHA-256-sealed blind confirmation pipeline for SpecGUM and
exact O(N log N) left-continuous split-group IE-CRC across 10 spectroscopic tasks
and four model families (CV-PLS, CV-Ridge, XGBoost, Deep ResMLP).

Usage:
  python scripts/run_blind_confirmation.py --stage predict
  python scripts/run_blind_confirmation.py --stage score
"""
import argparse, os, json, time, hashlib
import numpy as np
from scipy.signal import savgol_filter
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
from specgum.core import (
    preprocess_raw_modality, feat_band_clean, feat_mag_clean, make_group_folds,
    PLS1Clean, select_pls_ncomp_cv, compute_pls_knn_clean,
    RidgeClean, select_ridge_alpha_cv,
    fit_xgb_hist, pred_xgb, fit_predict_deep,
    compute_specgum, calibrate_crc_exact_left_continuous,
    selective_metrics, uncertainty_calibration_metrics,
    paired_group_inference, bh_fdr_adjust,
)

DATA_DIR = str(get_data_dir())
OUT_DIR = str(get_results_dir())
os.makedirs(OUT_DIR, exist_ok=True)
ALPHAS = (0.10, 0.15, 0.20, 0.25)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_features(X_clean, views, step, sg_win, modality):
    if modality == "gloria":
        Xf = feat_band_clean(X_clean, step=step, sg_win=sg_win, include_amp_stats=True)
        Xsh = feat_band_clean(X_clean, step=step, sg_win=sg_win, include_amp_stats=False)
        Xmg = feat_mag_clean(X_clean, step=max(2, step * 2), modality=modality)
        Xvs = [feat_band_clean(X_clean[:, sl], step=step, sg_win=sg_win, include_amp_stats=True) for sl in views]
    else:
        mu = np.mean(X_clean, axis=1, keepdims=True)
        sd = np.std(X_clean, axis=1, keepdims=True) + 1e-8
        snv_g = (X_clean - mu) / sd
        sg1_g = savgol_filter(snv_g, window_length=sg_win, polyorder=2, deriv=1, axis=1)
        sg1_g = sg1_g / (np.std(sg1_g, axis=1, keepdims=True) + 1e-8)
        Xf = np.hstack([snv_g[:, ::step], sg1_g[:, ::step]]).astype(np.float64)
        Xsh = snv_g[:, ::step].astype(np.float64)
        Xmg = feat_mag_clean(X_clean, step=max(2, step * 2), modality=modality)
        Xvs = [np.hstack([snv_g[:, sl][:, ::step], sg1_g[:, sl][:, ::step]]).astype(np.float64) for sl in views]
    return Xf, Xsh, Xmg, Xvs


def estimate_band_weights_inner(Xvs_tr, y_tr, g_tr, deep_epochs=40):
    V = len(Xvs_tr)
    N = len(y_tr)
    folds = make_group_folds(g_tr, K=min(4, max(2, len(set(g_tr)))))
    uniq_f = sorted(set(folds))
    vy = float(np.var(y_tr)) + 1e-12

    r2_p, r2_r, r2_x, r2_d = np.zeros(V), np.zeros(V), np.zeros(V), np.zeros(V)
    for vi in range(V):
        Xv = Xvs_tr[vi]
        pp, pr, px, pd = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        a_v = select_pls_ncomp_cv(Xv, y_tr, g_tr, candidates=(2, 3, 4, 6, 8, 10))
        al_v = select_ridge_alpha_cv(Xv, y_tr, g_tr)
        for f in uniq_f:
            te = (folds == f); tr = ~te
            pp[te] = PLS1Clean(a_v).fit(Xv[tr], y_tr[tr]).predict_and_diagnostics(Xv[te])["yhat"]
            pr[te] = RidgeClean(al_v, compute_uq=False).fit(Xv[tr], y_tr[tr]).predict(Xv[te])
            px[te] = pred_xgb(fit_xgb_hist(Xv[tr], y_tr[tr], seed=500 + vi, n_rounds=120), Xv[te])
            pd[te] = fit_predict_deep(Xv[tr], y_tr[tr], Xv[te], seed=800 + vi, epochs=deep_epochs, heteroscedastic=False)
        r2_p[vi] = 1.0 - float(np.mean((pp - y_tr) ** 2)) / vy
        r2_r[vi] = 1.0 - float(np.mean((pr - y_tr) ** 2)) / vy
        r2_x[vi] = 1.0 - float(np.mean((px - y_tr) ** 2)) / vy
        r2_d[vi] = 1.0 - float(np.mean((pd - y_tr) ** 2)) / vy

    def to_w(r2):
        w = np.maximum(0.05, r2) ** 2
        return w / w.sum()

    return (
        {"pls": to_w(r2_p), "ridge": to_w(r2_r), "xgb": to_w(r2_x), "deep": to_w(r2_d)},
        {
            "r2_pls": np.round(r2_p, 4).tolist(), "r2_ridge": np.round(r2_r, 4).tolist(),
            "r2_xgb": np.round(r2_x, 4).tolist(), "r2_deep": np.round(r2_d, 4).tolist(),
            "redundant_pls": bool(int(np.sum(r2_p >= 0.15)) >= 2),
            "redundant_ridge": bool(int(np.sum(r2_r >= 0.15)) >= 2),
            "redundant_xgb": bool(int(np.sum(r2_x >= 0.15)) >= 2),
            "redundant_deep": bool(int(np.sum(r2_d >= 0.15)) >= 2),
        },
    )


def fit_predict_all_families(Xf_tr, Xsh_tr, Xmg_tr, Xvs_tr, y_tr, g_tr,
                                Xf_te, Xsh_te, Xmg_te, Xvs_te, weights, deep_epochs=40,
                                fixed_hp=None, n_xgb_rounds=120):
    V = len(Xvs_tr)
    timings = {}

    # --- 1. Parsimonious Mean-Centered CV-PLS1 + T2_Q + kNN ---
    t0 = time.time()
    a_full_in = fixed_hp["pls_ncomp"] if fixed_hp else None
    po_f, knn, a_full = compute_pls_knn_clean(Xf_tr, y_tr, g_tr, Xf_te, n_comp=a_full_in)
    a_views = fixed_hp["pls_views"] if fixed_hp else [
        select_pls_ncomp_cv(Xvs_tr[vi], y_tr, g_tr, candidates=(2, 3, 4, 6, 8, 10)) for vi in range(V)
    ]
    vp_p = np.stack([
        PLS1Clean(a_views[vi]).fit(Xvs_tr[vi], y_tr).predict_and_diagnostics(Xvs_te[vi])["yhat"]
        for vi in range(V)
    ], axis=1)
    ysh_p = PLS1Clean(a_full).fit(Xsh_tr, y_tr).predict_and_diagnostics(Xsh_te)["yhat"]
    ymg_p = PLS1Clean(min(a_full, Xmg_tr.shape[1])).fit(Xmg_tr, y_tr).predict_and_diagnostics(Xmg_te)["yhat"]
    gp = compute_specgum(po_f["yhat"], vp_p, ysh_p, ymg_p, weights["pls"], po_f["pred_se"])
    timings["pls_sec"] = round(time.time() - t0, 3)

    # --- 2. Mean-Centered CV-Ridge (predictive SE + LOIO) ---
    t0 = time.time()
    al_f = fixed_hp["ridge_alpha"] if fixed_hp else select_ridge_alpha_cv(Xf_tr, y_tr, g_tr)
    al_views = fixed_hp["ridge_views"] if fixed_hp else [
        select_ridge_alpha_cv(Xvs_tr[vi], y_tr, g_tr) for vi in range(V)
    ]
    rg = RidgeClean(al_f, compute_uq=True, n_boot=25).fit(Xf_tr, y_tr, g_tr)
    ro = rg.predict_and_scores(Xf_te)
    vp_r = np.stack([
        RidgeClean(al_views[vi], compute_uq=False).fit(Xvs_tr[vi], y_tr).predict(Xvs_te[vi])
        for vi in range(V)
    ], axis=1)
    ysh_r = RidgeClean(al_f, compute_uq=False).fit(Xsh_tr, y_tr).predict(Xsh_te)
    ymg_r = RidgeClean(al_f, compute_uq=False).fit(Xmg_tr, y_tr).predict(Xmg_te)
    gr = compute_specgum(ro["yhat"], vp_r, ysh_r, ymg_r, weights["ridge"], ro["pred_se"])
    timings["ridge_sec"] = round(time.time() - t0, 3)

    # --- 3. XGBoost (CPU hist) ---
    t0 = time.time()
    Y_ens = np.stack([pred_xgb(fit_xgb_hist(Xf_tr, y_tr, seed=100 + s, n_rounds=n_xgb_rounds), Xf_te) for s in range(5)], axis=1)
    yh_x = np.mean(Y_ens, axis=1)
    ens_x = np.std(Y_ens, axis=1)
    q90 = pred_xgb(fit_xgb_hist(Xf_tr, y_tr, seed=301, objective="reg:quantileerror", quantile_alpha=0.90, n_rounds=n_xgb_rounds), Xf_te)
    q10 = pred_xgb(fit_xgb_hist(Xf_tr, y_tr, seed=302, objective="reg:quantileerror", quantile_alpha=0.10, n_rounds=n_xgb_rounds), Xf_te)
    qw = np.maximum(q90 - q10, 0.0)
    vp_x = np.stack([pred_xgb(fit_xgb_hist(Xvs_tr[vi], y_tr, seed=500 + vi, n_rounds=n_xgb_rounds), Xvs_te[vi]) for vi in range(V)], axis=1)
    ysh_x = pred_xgb(fit_xgb_hist(Xsh_tr, y_tr, seed=550, n_rounds=n_xgb_rounds), Xsh_te)
    ymg_x = pred_xgb(fit_xgb_hist(Xmg_tr, y_tr, seed=551, n_rounds=n_xgb_rounds), Xmg_te)
    gx = compute_specgum(yh_x, vp_x, ysh_x, ymg_x, weights["xgb"], qw / 2.5631)
    timings["xgb_sec"] = round(time.time() - t0, 3)

    # --- 4. PyTorch Heteroscedastic SpectralResMLP ---
    t0 = time.time()
    mus, sigs = [], []
    for s in range(5):
        mu_s, sig_s = fit_predict_deep(Xf_tr, y_tr, Xf_te, seed=700 + s, epochs=deep_epochs, heteroscedastic=True)
        mus.append(mu_s); sigs.append(sig_s)
    mus = np.stack(mus, axis=1); sigs = np.stack(sigs, axis=1)
    yh_d = np.mean(mus, axis=1)
    ens_d = np.std(mus, axis=1)
    nll_d = np.sqrt(np.mean(sigs ** 2, axis=1))
    tot_d = np.sqrt(ens_d ** 2 + nll_d ** 2)
    vp_d = np.stack([fit_predict_deep(Xvs_tr[vi], y_tr, Xvs_te[vi], seed=800 + vi, epochs=deep_epochs, heteroscedastic=False) for vi in range(V)], axis=1)
    ysh_d = fit_predict_deep(Xsh_tr, y_tr, Xsh_te, seed=850, epochs=deep_epochs, heteroscedastic=False)
    ymg_d = fit_predict_deep(Xmg_tr, y_tr, Xmg_te, seed=851, epochs=deep_epochs, heteroscedastic=False)
    gd = compute_specgum(yh_d, vp_d, ysh_d, ymg_d, weights["deep"], tot_d)
    timings["deep_sec"] = round(time.time() - t0, 3)

    out = {
        "T2_Q": po_f["t2q"], "kNN": knn,
        "pls_yhat": po_f["yhat"], "pls_ybar": gp["y_bar_w"], "pls_ymed": gp["y_med_w"], "pls_pred_se": po_f["pred_se"],
        "pls_u_vw": gp["u_vw"], "pls_u_coup": gp["u_coup"], "pls_u_band": gp["u_band"],
        "pls_u_rep": gp["u_rep"], "pls_u_phys": gp["u_phys"], "pls_u_no_rep": gp["u_no_rep"], "pls_u_specgum": gp["u_specgum"],

        "ridge_yhat": ro["yhat"], "ridge_ybar": gr["y_bar_w"], "ridge_ymed": gr["y_med_w"],
        "ridge_leverage": ro["leverage"], "ridge_boot": ro["boot_std"],
        "ridge_pred_se": ro["pred_se"], "ridge_loio": ro["loio_std"],
        "ridge_u_vw": gr["u_vw"], "ridge_u_coup": gr["u_coup"], "ridge_u_band": gr["u_band"],
        "ridge_u_rep": gr["u_rep"], "ridge_u_phys": gr["u_phys"], "ridge_u_no_rep": gr["u_no_rep"], "ridge_u_specgum": gr["u_specgum"],

        "xgb_yhat": yh_x, "xgb_ybar": gx["y_bar_w"], "xgb_ymed": gx["y_med_w"],
        "xgb_ens": ens_x, "xgb_qwidth": qw / 2.5631,
        "xgb_u_vw": gx["u_vw"], "xgb_u_coup": gx["u_coup"], "xgb_u_band": gx["u_band"],
        "xgb_u_rep": gx["u_rep"], "xgb_u_phys": gx["u_phys"], "xgb_u_no_rep": gx["u_no_rep"], "xgb_u_specgum": gx["u_specgum"],

        "deep_yhat": yh_d, "deep_ybar": gd["y_bar_w"], "deep_ymed": gd["y_med_w"],
        "deep_ens": ens_d, "deep_nll": nll_d, "deep_total_uq": tot_d,
        "deep_u_vw": gd["u_vw"], "deep_u_coup": gd["u_coup"], "deep_u_band": gd["u_band"],
        "deep_u_rep": gd["u_rep"], "deep_u_phys": gd["u_phys"], "deep_u_no_rep": gd["u_no_rep"], "deep_u_specgum": gd["u_specgum"],
    }
    return out, {"pls_ncomp": a_full, "pls_views": a_views, "ridge_alpha": al_f, "ridge_views": al_views, "timings": timings}


def load_tasks(include_confirm_y=False):
    tasks = []
    # --- 1-3. GLORIA (400-750 nm, 351 ch; strictly disjoint bands; step=2, sg_win=11) ---
    dg = np.load(os.path.join(DATA_DIR, "gloria", "gloria_full.npz"), allow_pickle=True)
    g_views = [slice(0, 100), slice(100, 200), slice(200, 280), slice(280, 351)]
    for target, ie_ok in [("Chla", True), ("TSS", True), ("aCDOM440", False)]:
        yr = dg[f"y_{target}"]
        valid = np.isfinite(yr) & (yr > 0)
        m_dev = (dg["split"] == "DEV") & valid
        m_con = (dg["split"] == "CONFIRM") & valid
        tasks.append({
            "name": f"GLORIA_{target}", "modality": "gloria", "mode": "multigroup", "ie_eligible": ie_ok,
            "X_dev": preprocess_raw_modality(dg["X"][m_dev], "gloria"),
            "y_dev": np.log10(yr[m_dev].astype(np.float64)),
            "g_dev": dg["dataset_id"][m_dev],
            "X_con": preprocess_raw_modality(dg["X"][m_con], "gloria"),
            "y_con": np.log10(yr[m_con].astype(np.float64)) if include_confirm_y else None,
            "g_con": dg["dataset_id"][m_con],
            "qc_con": dg["qc_flagged"][m_con].astype(np.float64),
            "views": g_views, "tol": 0.30, "step": 2, "sg_win": 11,
        })

    # --- 4. SERS Adenine (CLEAN 400-1648 cm^-1 active window, V=3 disjoint adenine bands;
    #        chemically silent 1651-1999 cm^-1 excluded from modeling & kept as blank/SNR QC!) ---
    ds = np.load(os.path.join(DATA_DIR, "sers", "sers_full.npz"), allow_pickle=True)
    s_views = [slice(0, 150), slice(150, 283), slice(283, 417)]
    valid = ds["conc"] > 0
    m_dev = (ds["split"] == "DEV") & valid
    m_con = (ds["split"] == "CONFIRM") & valid
    X_sers_dev_full = preprocess_raw_modality(ds["X"][m_dev], "sers")
    X_sers_con_full = preprocess_raw_modality(ds["X"][m_con], "sers")
    tasks.append({
        "name": "SERS_Conc_CrossLab", "modality": "sers", "mode": "multigroup", "ie_eligible": True,
        "X_dev": X_sers_dev_full[:, :417],
        "y_dev": np.log10(ds["conc"][m_dev].astype(np.float64)),
        "g_dev": ds["labcode"][m_dev],
        "X_con": X_sers_con_full[:, :417],
        "y_con": np.log10(ds["conc"][m_con].astype(np.float64)) if include_confirm_y else None,
        "g_con": ds["labcode"][m_con],
        "laser_con": ds["laser"][m_con],
        "silent_rms_con": np.std(X_sers_con_full[:, 417:], axis=1),
        "qc_con": None,
        "views": s_views, "tol": 0.25, "step": 2, "sg_win": 7,
    })

    # --- 5-8. OSSL Vis-NIR (450-2450 nm, 201 ch; log10(1/R); step=1, sg_win=7) ---
    do = np.load(os.path.join(DATA_DIR, "ossl_visnir", "ossl_visnir.npz"), allow_pickle=True)
    o_views = [slice(0, 35), slice(35, 90), slice(90, 145), slice(145, 201)]
    X_o_abs = preprocess_raw_modality(do["X"], "ossl")

    v_oc = np.isfinite(do["y_oc"]) & (do["y_oc"] > 0)
    m_dev = (do["split"] == "DEV") & v_oc
    m_con = (do["split"] == "CONFIRM") & v_oc
    tasks.append({
        "name": "OSSL_OC_CrossRegion", "modality": "ossl", "mode": "multigroup", "ie_eligible": True,
        "X_dev": X_o_abs[m_dev], "y_dev": np.log10(do["y_oc"][m_dev].astype(np.float64)), "g_dev": do["group_id"][m_dev],
        "X_con": X_o_abs[m_con], "y_con": np.log10(do["y_oc"][m_con].astype(np.float64)) if include_confirm_y else None,
        "g_con": do["group_id"][m_con], "qc_con": None,
        "views": o_views, "tol": 0.25, "step": 1, "sg_win": 7,
    })

    v_cl = np.isfinite(do["y_clay"]) & (do["y_clay"] >= 0) & (do["y_clay"] <= 100)
    m_dev_c = (do["split"] == "DEV") & v_cl
    m_con_c = (do["split"] == "CONFIRM") & v_cl
    tasks.append({
        "name": "OSSL_Clay_CrossRegion", "modality": "ossl", "mode": "multigroup", "ie_eligible": True,
        "X_dev": X_o_abs[m_dev_c], "y_dev": do["y_clay"][m_dev_c].astype(np.float64), "g_dev": do["group_id"][m_dev_c],
        "X_con": X_o_abs[m_con_c], "y_con": do["y_clay"][m_con_c].astype(np.float64) if include_confirm_y else None,
        "g_con": do["group_id"][m_con_c], "qc_con": None,
        "views": o_views, "tol": 8.0, "step": 1, "sg_win": 7,
    })

    tasks.append({
        "name": "OSSL_OC_CrossLibrarySpec", "modality": "ossl", "mode": "cross_library_spec", "ie_eligible": False,
        "X_dev": X_o_abs[m_dev], "y_dev": np.log10(do["y_oc"][m_dev].astype(np.float64)),
        "g_dev": do["group_id"][m_dev], "s_dev": do["spectrometer"][m_dev],
        "X_con": X_o_abs[m_con], "y_con": np.log10(do["y_oc"][m_con].astype(np.float64)) if include_confirm_y else None,
        "g_con": do["group_id"][m_con], "s_con": do["spectrometer"][m_con], "qc_con": None,
        "views": o_views, "tol": 0.25, "step": 1, "sg_win": 7,
    })

    v_ph = np.isfinite(do["y_ph"]) & (do["y_ph"] > 2.0) & (do["y_ph"] < 11.0)
    pop_ph = (do["spectrometer"] != "ASD Labspec 2500")
    m_dev_p = (do["split"] == "DEV") & v_ph & pop_ph
    m_con_p = (do["split"] == "CONFIRM") & v_ph & pop_ph
    tasks.append({
        "name": "OSSL_pH_CrossLibrarySpec", "modality": "ossl", "mode": "cross_library_spec", "ie_eligible": False,
        "X_dev": X_o_abs[m_dev_p], "y_dev": do["y_ph"][m_dev_p].astype(np.float64),
        "g_dev": do["group_id"][m_dev_p], "s_dev": do["spectrometer"][m_dev_p],
        "X_con": X_o_abs[m_con_p], "y_con": do["y_ph"][m_con_p].astype(np.float64) if include_confirm_y else None,
        "g_con": do["group_id"][m_con_p], "s_con": do["spectrometer"][m_con_p], "qc_con": None,
        "views": o_views, "tol": 0.50, "step": 1, "sg_win": 7,
    })

    # --- 9. IDRC 2002 Pharmaceutical Tablet Shootout (100% UNCONFOUNDED PURE HARDWARE) ---
    dt = np.load(os.path.join(DATA_DIR, "nir_tablet", "tablet_shootout.npz"), allow_pickle=True)
    t_views = [slice(0, 162), slice(162, 325), slice(325, 487), slice(487, 650)]
    tasks.append({
        "name": "IDRC_Tablet_Assay_PureHardware", "modality": "nir_tablet", "mode": "pure_hardware_pairs", "ie_eligible": False,
        "pairs": [
            ("Inst1_to_Inst2", dt["X1_dev"], dt["Y_dev"][:, 2], dt["X2_con"], dt["Y_con"][:, 2] if include_confirm_y else None),
            ("Inst2_to_Inst1", dt["X2_dev"], dt["Y_dev"][:, 2], dt["X1_con"], dt["Y_con"][:, 2] if include_confirm_y else None),
        ],
        "views": t_views, "tol": 5.0, "step": 2, "sg_win": 9,
    })

    # --- 10. Cargill Corn NIR (100% UNCONFOUNDED PURE HARDWARE across 3 spectrometers) ---
    dc = np.load(os.path.join(DATA_DIR, "nir_corn", "corn_nir.npz"), allow_pickle=True)
    c_views = [slice(0, 175), slice(175, 350), slice(350, 525), slice(525, 700)]
    id_d, id_c = dc["idx_dev"], dc["idx_con"]
    specs_c = {"m5": dc["m5"], "mp5": dc["mp5"], "mp6": dc["mp6"]}
    corn_pairs = []
    for s_src in ["m5", "mp5", "mp6"]:
        for s_tgt in ["m5", "mp5", "mp6"]:
            if s_src == s_tgt:
                continue
            corn_pairs.append((
                f"{s_src}_to_{s_tgt}",
                specs_c[s_src][id_d], dc["Y"][id_d, 0],
                specs_c[s_tgt][id_c], dc["Y"][id_c, 0] if include_confirm_y else None,
            ))
    tasks.append({
        "name": "Corn_Moisture_PureHardware", "modality": "nir_corn", "mode": "pure_hardware_pairs", "ie_eligible": False,
        "pairs": corn_pairs,
        "views": c_views, "tol": 0.25, "step": 2, "sg_win": 9,
    })
    return tasks


def stage_predict():
    t_all = time.time()
    tasks = load_tasks(include_confirm_y=False)
    save_arrays = {}
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tasks": {}}

    SCORE_KEYS = {
        "pls": ["T2_Q", "kNN", "pls_pred_se", "pls_u_phys", "pls_u_no_rep", "pls_u_specgum"],
        "ridge": ["T2_Q", "kNN", "ridge_pred_se", "ridge_loio", "ridge_u_phys", "ridge_u_no_rep", "ridge_u_specgum"],
        "xgb": ["T2_Q", "kNN", "xgb_ens", "xgb_qwidth", "xgb_u_phys", "xgb_u_no_rep", "xgb_u_specgum"],
        "deep": ["T2_Q", "kNN", "deep_ens", "deep_nll", "deep_total_uq", "deep_u_phys", "deep_u_no_rep", "deep_u_specgum"],
    }

    for tk in tasks:
        t0 = time.time()
        name = tk["name"]
        mode = tk["mode"]
        print(f"\n[STAGE 1 - SEALED PREDICT] {name} (mode={mode})", flush=True)

        if mode == "multigroup":
            X_dev, y_dev, g_dev = tk["X_dev"], tk["y_dev"], tk["g_dev"]
            X_con, g_con = tk["X_con"], tk["g_con"]
            Xf_dev, Xsh_dev, Xmg_dev, Xvs_dev = build_features(X_dev, tk["views"], tk["step"], tk["sg_win"], tk["modality"])
            Xf_con, Xsh_con, Xmg_con, Xvs_con = build_features(X_con, tk["views"], tk["step"], tk["sg_win"], tk["modality"])

            weights, wmeta = estimate_band_weights_inner(Xvs_dev, y_dev, g_dev, deep_epochs=40)
            pred_con, fit_info = fit_predict_all_families(
                Xf_dev, Xsh_dev, Xmg_dev, Xvs_dev, y_dev, g_dev,
                Xf_con, Xsh_con, Xmg_con, Xvs_con, weights, deep_epochs=40,
            )

            crc_cv = {}
            crc_split = {}
            split_cal_groups = []
            if tk["ie_eligible"]:
                # (a) Matched-epoch 4-fold DEV OOG CV CRC
                folds = make_group_folds(g_dev, K=4)
                oof = None
                for f in sorted(set(folds)):
                    te = (folds == f); tr = ~te
                    d_f, _ = fit_predict_all_families(
                        Xf_dev[tr], Xsh_dev[tr], Xmg_dev[tr], [xv[tr] for xv in Xvs_dev], y_dev[tr], g_dev[tr],
                        Xf_dev[te], Xsh_dev[te], Xmg_dev[te], [xv[te] for xv in Xvs_dev], weights,
                        deep_epochs=40, fixed_hp=fit_info,
                    )
                    if oof is None:
                        oof = {k: np.zeros(len(y_dev), dtype=np.float64) for k in d_f}
                    for k, v in d_f.items():
                        oof[k][te] = v
                for fam, sks in SCORE_KEYS.items():
                    oot_dev = (np.abs(oof[f"{fam}_yhat"] - y_dev) > tk["tol"]).astype(np.float64)
                    crc_cv[fam] = {sk: calibrate_crc_exact_left_continuous(oof[sk], oot_dev, g_dev) for sk in sks}

                # (b) UNIFORMLY RANDOM Pre-Registered Split-Group IE-CRC (exact Theorem 1 on |g| >= 5!)
                uniq_g_ge5 = [g for g in sorted(set(g_dev)) if int(np.sum(g_dev == g)) >= 5]
                rng_sp = np.random.RandomState(2026)
                perm_g = list(rng_sp.permutation(uniq_g_ge5))
                n_cal_g = max(4, int(round(0.35 * len(perm_g))))
                cal_gs = set(perm_g[:n_cal_g])
                split_cal_groups = sorted([str(x) for x in cal_gs])
                m_cal = np.array([g in cal_gs for g in g_dev])
                m_tr = ~m_cal
                n_cal = int(m_cal.sum())
                w_sp, _ = estimate_band_weights_inner([xv[m_tr] for xv in Xvs_dev], y_dev[m_tr], g_dev[m_tr], deep_epochs=40)
                pred_both, _ = fit_predict_all_families(
                    Xf_dev[m_tr], Xsh_dev[m_tr], Xmg_dev[m_tr], [xv[m_tr] for xv in Xvs_dev], y_dev[m_tr], g_dev[m_tr],
                    np.vstack([Xf_dev[m_cal], Xf_con]), np.vstack([Xsh_dev[m_cal], Xsh_con]),
                    np.vstack([Xmg_dev[m_cal], Xmg_con]), [np.vstack([xv[m_cal], xc]) for xv, xc in zip(Xvs_dev, Xvs_con)],
                    w_sp, deep_epochs=40,
                )
                for fam, sks in SCORE_KEYS.items():
                    oot_cal = (np.abs(pred_both[f"{fam}_yhat"][:n_cal] - y_dev[m_cal]) > tk["tol"]).astype(np.float64)
                    crc_split[fam] = {sk: calibrate_crc_exact_left_continuous(pred_both[sk][:n_cal], oot_cal, g_dev[m_cal]) for sk in sks}
                for k, v in pred_both.items():
                    save_arrays[f"{name}__SPLIT__{k}"] = v[n_cal:].astype(np.float64)

            for k, v in pred_con.items():
                save_arrays[f"{name}__{k}"] = v.astype(np.float64)
            manifest["tasks"][name] = {
                "mode": mode, "ie_eligible": tk["ie_eligible"],
                "n_dev": int(len(y_dev)), "n_dev_groups": int(len(set(g_dev))),
                "n_dev_groups_ge5": int(sum(int(np.sum(g_dev == g)) >= 5 for g in set(g_dev))),
                "n_con": int(len(X_con)), "n_con_groups": int(len(set(g_con))),
                "n_views": int(len(tk["views"])),
                "tol": tk["tol"], "fit_info": fit_info, **wmeta,
                "split_cal_groups": split_cal_groups,
                "crc_cv": crc_cv, "crc_split": crc_split,
            }

        elif mode == "cross_library_spec":
            X_dev, y_dev, g_dev, s_dev = tk["X_dev"], tk["y_dev"], tk["g_dev"], tk["s_dev"]
            X_con, g_con, s_con = tk["X_con"], tk["g_con"], tk["s_con"]
            Xf_dev, Xsh_dev, Xmg_dev, Xvs_dev = build_features(X_dev, tk["views"], tk["step"], tk["sg_win"], tk["modality"])
            Xf_con, Xsh_con, Xmg_con, Xvs_con = build_features(X_con, tk["views"], tk["step"], tk["sg_win"], tk["modality"])

            uniq_s = sorted(set(s_con))
            pred_con = None
            per_spec_meta = {}
            for sp in uniq_s:
                tr_d = (s_dev != sp)
                te_c = (s_con == sp)
                w_sp, wmeta_sp = estimate_band_weights_inner(
                    [xv[tr_d] for xv in Xvs_dev], y_dev[tr_d], g_dev[tr_d], deep_epochs=40
                )
                d_c, fit_sp = fit_predict_all_families(
                    Xf_dev[tr_d], Xsh_dev[tr_d], Xmg_dev[tr_d], [xv[tr_d] for xv in Xvs_dev], y_dev[tr_d], g_dev[tr_d],
                    Xf_con[te_c], Xsh_con[te_c], Xmg_con[te_c], [xv[te_c] for xv in Xvs_con], w_sp, deep_epochs=40,
                )
                if pred_con is None:
                    pred_con = {k: np.zeros(len(X_con), dtype=np.float64) for k in d_c}
                for k, v in d_c.items():
                    pred_con[k][te_c] = v
                per_spec_meta[sp] = {"n_src_dev": int(tr_d.sum()), "n_tgt_con": int(te_c.sum()), "fit_info": fit_sp, **wmeta_sp}

            for k, v in pred_con.items():
                save_arrays[f"{name}__{k}"] = v.astype(np.float64)
            manifest["tasks"][name] = {
                "mode": mode, "ie_eligible": False,
                "n_dev": int(len(y_dev)), "n_con": int(len(X_con)), "n_con_groups": int(len(set(g_con))),
                "tol": tk["tol"], "spectrometers": uniq_s, "per_spec_meta": per_spec_meta,
                "redundant_xgb": all(per_spec_meta[sp]["redundant_xgb"] for sp in uniq_s),
                "redundant_deep": all(per_spec_meta[sp]["redundant_deep"] for sp in uniq_s),
            }

        elif mode == "pure_hardware_pairs":
            pair_meta = {}
            for pname, X_tr_raw, y_tr, X_te_raw, _ in tk["pairs"]:
                Xf_tr, Xsh_tr, Xmg_tr, Xvs_tr = build_features(X_tr_raw, tk["views"], tk["step"], tk["sg_win"], tk["modality"])
                Xf_te, Xsh_te, Xmg_te, Xvs_te = build_features(X_te_raw, tk["views"], tk["step"], tk["sg_win"], tk["modality"])
                g_src = np.arange(len(y_tr)) % 8
                w_p, wmeta_p = estimate_band_weights_inner(Xvs_tr, y_tr, g_src, deep_epochs=40)
                d_c, fit_p = fit_predict_all_families(
                    Xf_tr, Xsh_tr, Xmg_tr, Xvs_tr, y_tr, g_src,
                    Xf_te, Xsh_te, Xmg_te, Xvs_te, w_p, deep_epochs=40,
                )
                for k, v in d_c.items():
                    save_arrays[f"{name}__{pname}__{k}"] = v.astype(np.float64)
                pair_meta[pname] = {"n_src_dev": int(len(y_tr)), "n_tgt_con": int(len(X_te_raw)), "fit_info": fit_p, **wmeta_p}
            manifest["tasks"][name] = {
                "mode": mode, "ie_eligible": False, "tol": tk["tol"],
                "pairs": [p[0] for p in tk["pairs"]], "pair_meta": pair_meta,
                "redundant_xgb": all(pair_meta[p]["redundant_xgb"] for p in pair_meta),
                "redundant_deep": all(pair_meta[p]["redundant_deep"] for p in pair_meta),
            }

        print(f"  -> Done {name} in {time.time() - t0:.1f}s", flush=True)

    sealed_path = os.path.join(OUT_DIR, "sealed_predictions.npz")
    np.savez_compressed(sealed_path, **save_arrays)
    sealed_sha = sha256_file(sealed_path)
    manifest["sealed_predictions_sha256"] = sealed_sha
    manifest["total_predict_sec"] = round(time.time() - t_all, 2)
    man_path = os.path.join(OUT_DIR, "pre_unblind_manifest.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[STAGE 1 COMPLETE] sealed={sealed_sha[:16]}... ({manifest['total_predict_sec']}s)")


def eval_family_block(name, fam, sealed, prefix, y_con, g_con, tol, qc_con=None, silent_rms_con=None):
    yhat = sealed[f"{prefix}{fam}_yhat"]
    ybar = sealed[f"{prefix}{fam}_ybar"]
    ymed = sealed[f"{prefix}{fam}_ymed"]
    err = np.abs(yhat - y_con)
    oot = (err > tol).astype(np.float64)
    err_b = np.abs(ybar - y_con)
    oot_b = (err_b > tol).astype(np.float64)
    err_m = np.abs(ymed - y_con)
    oot_m = (err_m > tol).astype(np.float64)

    cand_map = {
        "pls": ["T2_Q", "kNN", "pls_pred_se", "pls_u_vw", "pls_u_coup", "pls_u_band", "pls_u_rep", "pls_u_phys", "pls_u_no_rep", "pls_u_specgum"],
        "ridge": ["T2_Q", "kNN", "ridge_leverage", "ridge_boot", "ridge_pred_se", "ridge_loio", "ridge_u_vw", "ridge_u_coup", "ridge_u_band", "ridge_u_rep", "ridge_u_phys", "ridge_u_no_rep", "ridge_u_specgum"],
        "xgb": ["T2_Q", "kNN", "xgb_ens", "xgb_qwidth", "xgb_u_vw", "xgb_u_coup", "xgb_u_band", "xgb_u_rep", "xgb_u_phys", "xgb_u_no_rep", "xgb_u_specgum"],
        "deep": ["T2_Q", "kNN", "deep_ens", "deep_nll", "deep_total_uq", "deep_u_vw", "deep_u_coup", "deep_u_band", "deep_u_rep", "deep_u_phys", "deep_u_no_rep", "deep_u_specgum"],
    }[fam]
    primary_ml = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]

    ranking = {}
    if qc_con is not None:
        ranking["Domain_QC_Flag"] = selective_metrics(err, oot, qc_con, g_con)
    if silent_rms_con is not None:
        ranking["Silent_Blank_RMS"] = selective_metrics(err, oot, silent_rms_con, g_con)
    for sk in cand_map:
        ranking[sk] = selective_metrics(err, oot, sealed[f"{prefix}{sk}"], g_con)
    ranking["ORACLE"] = selective_metrics(err, oot, err, g_con)

    lc_mean_u_vw = selective_metrics(err_b, oot_b, sealed[f"{prefix}{fam}_u_vw"], g_con)
    lc_med_u_vw = selective_metrics(err_m, oot_m, sealed[f"{prefix}{fam}_u_vw"], g_con)

    u_stat = sealed[f"{prefix}{primary_ml}"]
    calib = {
        "u_stat": uncertainty_calibration_metrics(err, u_stat, u_ref=u_stat),
        "u_phys": uncertainty_calibration_metrics(err, sealed[f"{prefix}{fam}_u_phys"], u_ref=u_stat),
        "u_no_rep": uncertainty_calibration_metrics(err, sealed[f"{prefix}{fam}_u_no_rep"], u_ref=u_stat),
        "u_specgum": uncertainty_calibration_metrics(err, sealed[f"{prefix}{fam}_u_specgum"], u_ref=u_stat),
    }

    sg_k = f"{fam}_u_specgum"
    p_t2q = paired_group_inference(oot, sealed[f"{prefix}{sg_k}"], sealed[f"{prefix}T2_Q"], g_con)
    p_ml = paired_group_inference(oot, sealed[f"{prefix}{sg_k}"], sealed[f"{prefix}{primary_ml}"], g_con)

    return {
        "full_mae": round(float(np.mean(err)), 4),
        "full_bias": round(float(np.mean(yhat - y_con)), 4),
        "full_oot": round(float(np.mean(oot)), 4),
        "localcons_mean_mae": round(float(np.mean(err_b)), 4),
        "localcons_mean_oot": round(float(np.mean(oot_b)), 4),
        "localcons_med_mae": round(float(np.mean(err_m)), 4),
        "localcons_med_oot": round(float(np.mean(oot_m)), 4),
        "localcons_mean_u_vw_ranking": lc_mean_u_vw,
        "localcons_med_u_vw_ranking": lc_med_u_vw,
        "calibration": calib,
        "ranking": ranking,
        "paired_vs_t2q": p_t2q,
        "paired_vs_primary_ml": p_ml,
    }


def eval_crc_left_continuous(oot, score, groups, th_dict):
    """Exact left-continuous delivery rule I[s(x) < lambda] + conditional risk L/C + feasibility."""
    uniq_g = [g for g in sorted(set(groups)) if int(np.sum(groups == g)) >= 5]
    out = {"M_cal_groups": th_dict["M_cal_groups"], "min_alpha_ie": th_dict["min_alpha_ie"], "alphas": {}}
    for a in ALPHAS:
        ak = f"{a:.2f}"
        l_iid, l_ie = th_dict["iid"][ak], th_dict["ie"][ak]
        feas = th_dict["feasible_ie"][ak]
        li_g, le_g, ci_g, ce_g = [], [], [], []
        for g in uniq_g:
            mg = (groups == g)
            s_i = (score[mg] < l_iid)
            s_e = (score[mg] < l_ie)
            li_g.append(float(np.mean(s_i * oot[mg])))
            le_g.append(float(np.mean(s_e * oot[mg])))
            ci_g.append(float(np.mean(s_i)))
            ce_g.append(float(np.mean(s_e)))
        mi, me = float(np.mean(li_g)), float(np.mean(le_g))
        ci, ce = float(np.mean(ci_g)), float(np.mean(ce_g))
        out["alphas"][ak] = {
            "feasible_ie": bool(feas),
            "iid_loss": round(mi, 4), "iid_viol": bool(mi > a), "iid_cov": round(ci, 4),
            "ie_loss": round(me, 4), "ie_viol": bool(me > a), "ie_cov": round(ce, 4),
            "ie_cond_risk": round(me / ce, 4) if ce > 1e-8 else None,
        }
    return out


def coverage_at_target_group_loss(oot, score, groups, target_loss):
    """Find max CONFIRM group-mean coverage achievable by `score` with group-mean loss <= target_loss."""
    uniq_g = [g for g in sorted(set(groups)) if int(np.sum(groups == g)) >= 5]
    M = len(uniq_g)
    g_sizes = {g: int(np.sum(groups == g)) for g in uniq_g}
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    o_sorted = oot[order]
    g_sorted = groups[order]
    w_loss = np.array([o_sorted[i] / (M * g_sizes[g_sorted[i]]) if g_sorted[i] in g_sizes else 0.0 for i in range(len(score))])
    w_cov = np.array([1.0 / (M * g_sizes[g_sorted[i]]) if g_sorted[i] in g_sizes else 0.0 for i in range(len(score))])
    uniq_s, first_idx = np.unique(s_sorted, return_index=True)
    idx_eval = np.append(first_idx, len(score))
    cs_l = np.concatenate([[0.0], np.cumsum(w_loss)])[idx_eval]
    cs_c = np.concatenate([[0.0], np.cumsum(w_cov)])[idx_eval]
    ok = np.where(cs_l <= target_loss + 1e-12)[0]
    return round(float(cs_c[ok[-1]]), 4) if len(ok) > 0 else 0.0


def stage_score():
    man_path = os.path.join(OUT_DIR, "pre_unblind_manifest.json")
    sealed_path = os.path.join(OUT_DIR, "sealed_predictions.npz")
    manifest = json.load(open(man_path))
    actual_sha = sha256_file(sealed_path)
    assert actual_sha == manifest["sealed_predictions_sha256"], "SHA-256 MISMATCH!"
    print(f"[STAGE 2] Verified sealed_predictions.npz SHA-256: {actual_sha}")

    sealed = np.load(sealed_path, allow_pickle=True)
    tasks = load_tasks(include_confirm_y=True)
    results = {
        "verified_sealed_sha256": actual_sha,
        "manifest_sha256": sha256_file(man_path),
        "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": {},
    }

    for tk in tasks:
        name = tk["name"]
        mode = tk["mode"]
        mt = manifest["tasks"][name]

        if mode == "multigroup":
            y_con, g_con, tol = tk["y_con"], tk["g_con"], tk["tol"]
            t_res = {"mode": mode, "n_con": int(len(y_con)), "n_con_groups": int(len(set(g_con))),
                     "tol": tol, "ie_eligible": tk["ie_eligible"], "families": {}}
            for fam in ["pls", "ridge", "xgb", "deep"]:
                f_res = eval_family_block(
                    name, fam, sealed, f"{name}__", y_con, g_con, tol,
                    qc_con=tk.get("qc_con"), silent_rms_con=tk.get("silent_rms_con"),
                )
                if tk["ie_eligible"]:
                    oot_full = (np.abs(sealed[f"{name}__{fam}_yhat"] - y_con) > tol).astype(np.float64)
                    f_res["crc_cv_eval"] = {
                        sk: eval_crc_left_continuous(oot_full, sealed[f"{name}__{sk}"], g_con, mt["crc_cv"][fam][sk])
                        for sk in mt["crc_cv"][fam]
                    }
                    oot_sp = (np.abs(sealed[f"{name}__SPLIT__{fam}_yhat"] - y_con) > tol).astype(np.float64)
                    sp_eval = {
                        sk: eval_crc_left_continuous(oot_sp, sealed[f"{name}__SPLIT__{sk}"], g_con, mt["crc_split"][fam][sk])
                        for sk in mt["crc_split"][fam]
                    }
                    # Add equal-realized-risk coverage comparison vs SpecGUM!
                    sg_sk = f"{fam}_u_specgum"
                    ml_sk = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                    for ak in [f"{a:.2f}" for a in ALPHAS]:
                        sg_loss = sp_eval[sg_sk]["alphas"][ak]["ie_loss"]
                        sp_eval[ml_sk]["alphas"][ak]["cov_at_sg_loss"] = coverage_at_target_group_loss(
                            oot_sp, sealed[f"{name}__SPLIT__{ml_sk}"], g_con, sg_loss
                        )
                        sp_eval["T2_Q"]["alphas"][ak]["cov_at_sg_loss"] = coverage_at_target_group_loss(
                            oot_sp, sealed[f"{name}__SPLIT__T2_Q"], g_con, sg_loss
                        )
                    f_res["crc_split_eval"] = sp_eval
                t_res["families"][fam] = f_res

            # Laser-wavelength stratification on SERS (532 nm vs 785 nm)
            if "laser_con" in tk:
                laser_con = tk["laser_con"]
                t_res["per_laser"] = {}
                for laz in sorted(set(laser_con)):
                    ml = (laser_con == laz)
                    l_dict = {"n_con": int(ml.sum()), "n_labs": int(len(set(g_con[ml]))), "families": {}}
                    for fam in ["pls", "ridge", "xgb", "deep"]:
                        yh = sealed[f"{name}__{fam}_yhat"][ml]
                        ym = sealed[f"{name}__{fam}_ymed"][ml]
                        err = np.abs(yh - y_con[ml]); oot = (err > tol).astype(np.float64)
                        ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                        u_st = sealed[f"{name}__{ml_k}"][ml]
                        u_sg = sealed[f"{name}__{fam}_u_specgum"][ml]
                        l_dict["families"][fam] = {
                            "full_mae": round(float(np.mean(err)), 4),
                            "full_oot": round(float(np.mean(oot)), 4),
                            "localcons_med_mae": round(float(np.mean(np.abs(ym - y_con[ml]))), 4),
                            "T2_Q": selective_metrics(err, oot, sealed[f"{name}__T2_Q"][ml], g_con[ml]),
                            "primary_ml": selective_metrics(err, oot, u_st, g_con[ml]),
                            "u_specgum": selective_metrics(err, oot, u_sg, g_con[ml]),
                            "calib_stat": uncertainty_calibration_metrics(err, u_st, u_ref=u_st),
                            "calib_specgum": uncertainty_calibration_metrics(err, u_sg, u_ref=u_st),
                        }
                    t_res["per_laser"][str(laz)] = l_dict
            results["tasks"][name] = t_res

        elif mode == "cross_library_spec":
            y_con, g_con, s_con, tol = tk["y_con"], tk["g_con"], tk["s_con"], tk["tol"]
            t_res = {"mode": mode, "n_con": int(len(y_con)), "n_con_groups": int(len(set(g_con))),
                     "tol": tol, "families": {}, "per_spectrometer": {}, "within_vs_between_attribution": {}}
            for fam in ["pls", "ridge", "xgb", "deep"]:
                t_res["families"][fam] = eval_family_block(name, fam, sealed, f"{name}__", y_con, g_con, tol)

            for sp in sorted(set(s_con)):
                ms = (s_con == sp)
                sp_dict = {"n_con": int(ms.sum()), "n_groups": int(len(set(g_con[ms]))), "families": {}}
                for fam in ["pls", "ridge", "xgb", "deep"]:
                    yhat = sealed[f"{name}__{fam}_yhat"][ms]
                    ybar = sealed[f"{name}__{fam}_ybar"][ms]
                    ymed = sealed[f"{name}__{fam}_ymed"][ms]
                    err = np.abs(yhat - y_con[ms]); oot = (err > tol).astype(np.float64)
                    ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                    u_st = sealed[f"{name}__{ml_k}"][ms]
                    u_sg = sealed[f"{name}__{fam}_u_specgum"][ms]
                    sp_dict["families"][fam] = {
                        "full_mae": round(float(np.mean(err)), 4), "full_oot": round(float(np.mean(oot)), 4),
                        "localcons_mean_mae": round(float(np.mean(np.abs(ybar - y_con[ms]))), 4),
                        "localcons_med_mae": round(float(np.mean(np.abs(ymed - y_con[ms]))), 4),
                        "T2_Q": selective_metrics(err, oot, sealed[f"{name}__T2_Q"][ms], g_con[ms]),
                        "primary_ml": selective_metrics(err, oot, u_st, g_con[ms]),
                        "u_phys": selective_metrics(err, oot, sealed[f"{name}__{fam}_u_phys"][ms], g_con[ms]),
                        "u_specgum": selective_metrics(err, oot, u_sg, g_con[ms]),
                        "calib_stat": uncertainty_calibration_metrics(err, u_st, u_ref=u_st),
                        "calib_specgum": uncertainty_calibration_metrics(err, u_sg, u_ref=u_st),
                    }
                    if fam == "deep":
                        sp_dict["families"][fam]["deep_ens"] = selective_metrics(err, oot, sealed[f"{name}__deep_ens"][ms], g_con[ms])
                t_res["per_spectrometer"][sp] = sp_dict

            # Exact within-spectrometer vs between-spectrometer pooled AURC attribution
            for fam in ["pls", "ridge", "xgb", "deep"]:
                ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                pooled_d = t_res["families"][fam]["ranking"][f"{fam}_u_specgum"]["aurc_oot"] - t_res["families"][fam]["ranking"][ml_k]["aurc_oot"]
                w_ds = []
                n_ws = []
                for sp, sd in t_res["per_spectrometer"].items():
                    d_sp = sd["families"][fam]["u_specgum"]["aurc_oot"] - sd["families"][fam]["primary_ml"]["aurc_oot"]
                    w_ds.append(d_sp)
                    n_ws.append(sd["n_con"])
                within_unw = float(np.mean(w_ds))
                within_nwt = float(np.average(w_ds, weights=n_ws))
                t_res["within_vs_between_attribution"][fam] = {
                    "pooled_daurc": round(pooled_d, 4),
                    "within_spec_unweighted_daurc": round(within_unw, 4),
                    "within_spec_nweighted_daurc": round(within_nwt, 4),
                    "between_spec_triage_component": round(pooled_d - within_nwt, 4),
                }
            results["tasks"][name] = t_res

        elif mode == "pure_hardware_pairs":
            tol = tk["tol"]
            t_res = {"mode": mode, "tol": tol, "per_pair": {}, "pooled_families": {}}
            for pname, _, _, _, y_con in tk["pairs"]:
                g_dummy = np.arange(len(y_con)) % 10
                p_dict = {"n_con": int(len(y_con)), "families": {}}
                for fam in ["pls", "ridge", "xgb", "deep"]:
                    p_dict["families"][fam] = eval_family_block(name, fam, sealed, f"{name}__{pname}__", y_con, g_dummy, tol)
                t_res["per_pair"][pname] = p_dict

            pnames = [p[0] for p in tk["pairs"]]
            for fam in ["pls", "ridge", "xgb", "deep"]:
                ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                agg = {
                    "mean_full_mae": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["full_mae"] for p in pnames])), 4),
                    "mean_full_oot": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["full_oot"] for p in pnames])), 4),
                    "mean_localcons_mean_mae": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["localcons_mean_mae"] for p in pnames])), 4),
                    "mean_localcons_mean_oot": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["localcons_mean_oot"] for p in pnames])), 4),
                    "mean_localcons_med_mae": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["localcons_med_mae"] for p in pnames])), 4),
                    "mean_localcons_med_oot": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["localcons_med_oot"] for p in pnames])), 4),
                }
                for sk, lbl in [("T2_Q", "T2_Q"), ("kNN", "kNN"), (ml_k, "primary_ml"),
                                (f"{fam}_u_band", "u_band"), (f"{fam}_u_rep", "u_rep"),
                                (f"{fam}_u_phys", "u_phys"), (f"{fam}_u_no_rep", "u_no_rep"),
                                (f"{fam}_u_specgum", "u_specgum")]:
                    agg[lbl] = {
                        "mean_aurc": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"][sk]["aurc_oot"] for p in pnames])), 4),
                        "mean_oot50": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"][sk]["oot50"] for p in pnames])), 4),
                        "mean_rho": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"][sk]["spearman"] for p in pnames])), 4),
                    }
                if fam == "deep":
                    agg["deep_ens"] = {
                        "mean_aurc": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"]["deep_ens"]["aurc_oot"] for p in pnames])), 4),
                        "mean_oot50": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"]["deep_ens"]["oot50"] for p in pnames])), 4),
                        "mean_rho": round(float(np.mean([t_res["per_pair"][p]["families"][fam]["ranking"]["deep_ens"]["spearman"] for p in pnames])), 4),
                    }
                # Mean calibration / proper scoring rules across directed pairs!
                for ck in ["u_stat", "u_phys", "u_no_rep", "u_specgum"]:
                    agg[f"mean_calib_{ck}"] = {
                        mkey: round(float(np.mean([t_res["per_pair"][p]["families"][fam]["calibration"][ck][mkey] for p in pnames])), 4)
                        for mkey in ["picp_1sig", "picp_2sig", "med_z", "rms_z_uncapped", "gaussian_nll", "winkler_95", "width_ratio_vs_stat"]
                    }
                t_res["pooled_families"][fam] = agg
            results["tasks"][name] = t_res

    # Benjamini-Hochberg FDR q-values across the 8 multi-group + cross-library tasks per family
    mg_tasks = [t for t, d in results["tasks"].items() if d["mode"] in ("multigroup", "cross_library_spec")]
    for fam in ["pls", "ridge", "xgb", "deep"]:
        for key in ["paired_vs_t2q", "paired_vs_primary_ml"]:
            ps = [results["tasks"][t]["families"][fam][key]["wilcoxon_p_two_sided"] for t in mg_tasks]
            qs = bh_fdr_adjust(ps)
            for t, qv in zip(mg_tasks, qs):
                results["tasks"][t]["families"][fam][key]["bh_fdr_q"] = qv

    out_path = os.path.join(OUT_DIR, "confirmation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[STAGE 2 COMPLETE] Saved {out_path} (SHA-256={sha256_file(out_path)[:16]}...)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["predict", "score"], required=True)
    args = ap.parse_args()
    if args.stage == "predict":
        stage_predict()
    else:
        stage_score()
