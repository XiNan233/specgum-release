"""
Development-set design, compute, and EMSC preprocessing ablations
evaluated strictly on the OSSL organic carbon 3-way cross-library DEV split.
"""
import os, json, time
import numpy as np
from scipy.signal import savgol_filter
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
from specgum.core import (
    preprocess_raw_modality, emsc_transform, feat_band_clean, feat_mag_clean,
    fit_predict_deep, compute_specgum, selective_metrics,
    uncertainty_calibration_metrics,
)

DATA_DIR = str(get_data_dir())
RESULTS_DIR = str(get_results_dir())
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_dev_ossl_loso_ablation():
    do = np.load(os.path.join(DATA_DIR, "ossl_visnir", "ossl_visnir.npz"), allow_pickle=True)
    m_dev = (do["split"] == "DEV") & np.isfinite(do["y_oc"]) & (do["y_oc"] > 0)
    X_abs = preprocess_raw_modality(do["X"][m_dev], "ossl")
    y = np.log10(do["y_oc"][m_dev].astype(np.float64))
    g = do["group_id"][m_dev]
    s = do["spectrometer"][m_dev]
    tol = 0.25
    uniq_s = sorted(set(s))
    N, P = X_abs.shape

    def make_global_snv_sg1(X_a):
        mu = np.mean(X_a, axis=1, keepdims=True)
        sd = np.std(X_a, axis=1, keepdims=True) + 1e-8
        snv_g = (X_a - mu) / sd
        sg1_g = savgol_filter(snv_g, window_length=7, polyorder=2, deriv=1, axis=1)
        sg1_g = sg1_g / (np.std(sg1_g, axis=1, keepdims=True) + 1e-8)
        return snv_g, sg1_g

    def make_emsc_features(X_tr_a, X_te_a):
        """Clean EMSC(deg=2) without redundant SNV: EMSC-corrected absorbance + its SG1."""
        E_tr, E_te = emsc_transform(X_tr_a, X_te_a, deg=2)
        sg_tr = savgol_filter(E_tr, window_length=7, polyorder=2, deriv=1, axis=1)
        sg_te = savgol_filter(E_te, window_length=7, polyorder=2, deriv=1, axis=1)
        sg_tr = sg_tr / (np.std(sg_tr, axis=1, keepdims=True) + 1e-8)
        sg_te = sg_te / (np.std(sg_te, axis=1, keepdims=True) + 1e-8)
        return E_tr, sg_tr, E_te, sg_te

    def eval_config(part_indices, label, norm_mode="global_snv", n_ens=5, compute_specgum=True):
        t0 = time.time()
        yh_all = np.zeros(N); tot_all = np.zeros(N); ens_all = np.zeros(N)
        up_all = np.zeros(N); sg_all = np.zeros(N); yb_all = np.zeros(N); ym_all = np.zeros(N)
        V = len(part_indices)

        for sp in uniq_s:
            te = (s == sp); tr = ~te
            Xtr_a, Xte_a = X_abs[tr], X_abs[te]
            if norm_mode == "emsc_only":
                E_tr, sg_tr, E_te, sg_te = make_emsc_features(Xtr_a, Xte_a)
                Xf_tr = np.hstack([E_tr, sg_tr]).astype(np.float64)
                Xf_te = np.hstack([E_te, sg_te]).astype(np.float64)
                Xsh_tr, Xsh_te = E_tr.astype(np.float64), E_te.astype(np.float64)
                Xvs_tr = [np.hstack([E_tr[:, idx], sg_tr[:, idx]]).astype(np.float64) for idx in part_indices]
                Xvs_te = [np.hstack([E_te[:, idx], sg_te[:, idx]]).astype(np.float64) for idx in part_indices]
            else:
                snv_tr, sg1_tr = make_global_snv_sg1(Xtr_a)
                snv_te, sg1_te = make_global_snv_sg1(Xte_a)
                Xf_tr = np.hstack([snv_tr, sg1_tr]).astype(np.float64)
                Xf_te = np.hstack([snv_te, sg1_te]).astype(np.float64)
                Xsh_tr, Xsh_te = snv_tr.astype(np.float64), snv_te.astype(np.float64)
                if norm_mode == "global_snv":
                    Xvs_tr = [np.hstack([snv_tr[:, idx], sg1_tr[:, idx]]).astype(np.float64) for idx in part_indices]
                    Xvs_te = [np.hstack([snv_te[:, idx], sg1_te[:, idx]]).astype(np.float64) for idx in part_indices]
                elif norm_mode == "local_snv":
                    Xvs_tr = [feat_band_clean(Xtr_a[:, idx], step=1, sg_win=7, include_amp_stats=False) for idx in part_indices]
                    Xvs_te = [feat_band_clean(Xte_a[:, idx], step=1, sg_win=7, include_amp_stats=False) for idx in part_indices]
                else:
                    raise ValueError(norm_mode)

            mus, sigs = [], []
            for sd in range(n_ens):
                mu_s, sig_s = fit_predict_deep(Xf_tr, y[tr], Xf_te, seed=100 + sd, epochs=40, heteroscedastic=True)
                mus.append(mu_s); sigs.append(sig_s)
            mus = np.stack(mus, axis=1); sigs = np.stack(sigs, axis=1)
            yh = np.mean(mus, axis=1)
            ens = np.std(mus, axis=1)
            nll = np.sqrt(np.mean(sigs ** 2, axis=1))
            tot = np.sqrt(ens ** 2 + nll ** 2)
            yh_all[te] = yh; ens_all[te] = ens; tot_all[te] = tot

            if compute_specgum:
                s_tr = s[tr]; y_tr = y[tr]
                u_str = sorted(set(s_tr))
                r2_v = np.zeros(V)
                vy = float(np.var(y_tr)) + 1e-12
                for vi in range(V):
                    p_in = np.zeros(len(y_tr))
                    for sp_in in u_str:
                        te_i = (s_tr == sp_in); tr_i = ~te_i
                        p_in[te_i] = fit_predict_deep(Xvs_tr[vi][tr_i], y_tr[tr_i], Xvs_tr[vi][te_i], seed=200 + vi, epochs=40, heteroscedastic=False)
                    r2_v[vi] = 1.0 - float(np.mean((p_in - y_tr) ** 2)) / vy
                w_v = (np.maximum(0.05, r2_v) ** 2)
                w_v /= w_v.sum()

                vp = np.stack([fit_predict_deep(Xvs_tr[vi], y_tr, Xvs_te[vi], seed=300 + vi, epochs=40, heteroscedastic=False) for vi in range(V)], axis=1)
                Xmg_tr = feat_mag_clean(Xtr_a, step=2, modality="ossl")
                Xmg_te = feat_mag_clean(Xte_a, step=2, modality="ossl")
                ysh = fit_predict_deep(Xsh_tr, y_tr, Xsh_te, seed=350, epochs=40, heteroscedastic=False)
                ymg = fit_predict_deep(Xmg_tr, y_tr, Xmg_te, seed=351, epochs=40, heteroscedastic=False)
                gd = compute_specgum(yh, vp, ysh, ymg, w_v, tot)
                up_all[te] = gd["u_phys"]; sg_all[te] = gd["u_specgum"]
                yb_all[te] = gd["y_bar_w"]; ym_all[te] = gd["y_med_w"]

        err = np.abs(yh_all - y); oot = (err > tol).astype(np.float64)
        res = {
            "label": label,
            "norm_mode": norm_mode,
            "runtime_sec": round(time.time() - t0, 2),
            "full_mae": round(float(np.mean(err)), 4),
            "full_oot": round(float(np.mean(oot)), 4),
            "deep_ens": selective_metrics(err, oot, ens_all, g),
            "deep_total_uq": selective_metrics(err, oot, tot_all, g),
            "calib_tot_uq": uncertainty_calibration_metrics(err, tot_all),
        }
        if compute_specgum:
            res["localcons_mean_mae"] = round(float(np.mean(np.abs(yb_all - y))), 4)
            res["localcons_med_mae"] = round(float(np.mean(np.abs(ym_all - y))), 4)
            res["u_phys"] = selective_metrics(err, oot, up_all, g)
            res["u_specgum"] = selective_metrics(err, oot, sg_all, g)
            res["calib_specgum"] = uncertainty_calibration_metrics(err, sg_all, u_ref=tot_all)
        msg = (f"  [{label:30s}] t={res['runtime_sec']:5.1f}s | Full={res['full_mae']:.4f} | "
               f"Ens={res['deep_ens']['aurc_oot']:.4f} | TotUQ={res['deep_total_uq']['aurc_oot']:.4f} "
               f"(NLL={res['calib_tot_uq']['gaussian_nll']:.2f}, PICP2={res['calib_tot_uq']['picp_2sig']:.3f})")
        if compute_specgum:
            msg += (f" | LC_m={res['localcons_mean_mae']:.4f} LC_med={res['localcons_med_mae']:.4f} | "
                    f"SG={res['u_specgum']['aurc_oot']:.4f} (NLL={res['calib_specgum']['gaussian_nll']:.2f}, "
                    f"Wink={res['calib_specgum']['winkler_95']:.2f}, PICP2={res['calib_specgum']['picp_2sig']:.3f})")
        print(msg, flush=True)
        return res

    print("=== DEV-ONLY ABLATION SUITE (OSSL OC DEV 3-Way LOSO, N=8812, Harmonized) ===", flush=True)
    b4_phys = [np.arange(0, 35), np.arange(35, 90), np.arange(90, 145), np.arange(145, 201)]
    b4_shift_p20 = [np.arange(0, 37), np.arange(37, 92), np.arange(92, 147), np.arange(147, 201)]
    b4_shift_m20 = [np.arange(0, 33), np.arange(33, 88), np.arange(88, 143), np.arange(143, 201)]
    rng = np.random.RandomState(77)
    perm = rng.permutation(P)
    b4_rand = [np.sort(perm[i::4]) for i in range(4)]
    b2 = [np.arange(0, 90), np.arange(90, 201)]
    b3 = [np.arange(0, 65), np.arange(65, 135), np.arange(135, 201)]
    b6 = [np.arange(0, 35), np.arange(35, 68), np.arange(68, 101), np.arange(101, 134), np.arange(134, 168), np.arange(168, 201)]

    results = {}
    results["V4_physical_globalSNV"] = eval_config(b4_phys, "V=4 Physical (Global SNV+SG1)", norm_mode="global_snv")
    results["V4_physical_localSNV"] = eval_config(b4_phys, "V=4 Physical (Local SNV+SG1)", norm_mode="local_snv")
    results["V4_random_channels"] = eval_config(b4_rand, "V=4 Random Channel Bagging", norm_mode="global_snv")
    results["V4_shift_plus20nm"] = eval_config(b4_shift_p20, "V=4 Boundary +20nm", norm_mode="global_snv")
    results["V4_shift_minus20nm"] = eval_config(b4_shift_m20, "V=4 Boundary -20nm", norm_mode="global_snv")
    results["V2_physical"] = eval_config(b2, "V=2 Physical Bands", norm_mode="global_snv")
    results["V3_physical"] = eval_config(b3, "V=3 Physical Bands", norm_mode="global_snv")
    results["V6_physical"] = eval_config(b6, "V=6 Physical Bands", norm_mode="global_snv")
    results["EqualCompute_11Mem_DeepEns"] = eval_config(b4_phys, "11-Member Deep Ensemble", norm_mode="global_snv", n_ens=11, compute_specgum=False)
    results["V4_EMSC_only"] = eval_config(b4_phys, "V=4 Physical + EMSC(deg=2)", norm_mode="emsc_only")

    out_path = os.path.join(RESULTS_DIR, "dev_ablations.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved DEV-only ablation results to {out_path}")


if __name__ == "__main__":
    run_dev_ossl_loso_ablation()
