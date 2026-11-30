"""
Compute 68-feasible-cell vs. 12-infeasible-cell IE-CRC/IID-CRC violation counts,
40-cell PCA k-NN summaries, and 2,000-draw group-cluster bootstrap 95% CIs on
Delta-NLL and Delta-Winkler95 directly from sealed_predictions.npz.
"""
import os, json
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blind_confirmation import load_tasks

DATA_DIR = str(get_data_dir())
OUT_DIR = str(get_results_dir())
res = json.load(open(os.path.join(OUT_DIR, "confirmation_results.json")))
sealed = np.load(os.path.join(OUT_DIR, "sealed_predictions.npz"), allow_pickle=True)
tasks = load_tasks(include_confirm_y=True)
tasks_map = {t["name"]: t for t in tasks}

FAMS = ["pls", "ridge", "xgb", "deep"]
ML_KEY = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}
ALPHAS = ["0.10", "0.15", "0.20", "0.25"]

# 1. Exact 68-feasible-cell vs 12-infeasible-cell IE-CRC & IID-CRC violation breakdown
ie_tasks = [t for t, d in res["tasks"].items() if d.get("ie_eligible")]
print("=== 1. EXACT 68 FEASIBLE CELLS vs 12 INFEASIBLE CELLS ===")
grand = {k: {"feas_ie": 0, "feas_iid": 0, "infeas_ie": 0, "infeas_iid": 0} for k in ["T2Q", "ML", "SG"]}
for f in FAMS:
    sk_map = {"T2Q": "T2_Q", "ML": ML_KEY[f], "SG": f"{f}_u_specgum"}
    fam_c = {k: {"feas_ie": 0, "feas_iid": 0, "infeas_ie": 0, "infeas_iid": 0} for k in ["T2Q", "ML", "SG"]}
    print(f"\n  Family={f.upper()}")
    for a in ALPHAS:
        ft = [t for t in ie_tasks if res["tasks"][t]["families"][f]["crc_split_eval"][sk_map["SG"]]["alphas"][a]["feasible_ie"]]
        ift = [t for t in ie_tasks if t not in ft]
        row_s = f"    alpha={a} (feas={len(ft)}/5): "
        for lbl, sk in sk_map.items():
            f_ie = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_viol"] for t in ft)
            f_iid = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["iid_viol"] for t in ft)
            if_ie = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_viol"] for t in ift)
            if_iid = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["iid_viol"] for t in ift)
            fam_c[lbl]["feas_ie"] += f_ie; fam_c[lbl]["feas_iid"] += f_iid
            fam_c[lbl]["infeas_ie"] += if_ie; fam_c[lbl]["infeas_iid"] += if_iid
            grand[lbl]["feas_ie"] += f_ie; grand[lbl]["feas_iid"] += f_iid
            grand[lbl]["infeas_ie"] += if_ie; grand[lbl]["infeas_iid"] += if_iid
            row_s += f"{lbl}[feas:{f_ie}/{len(ft)} vs IID {f_iid}/{len(ft)}] "
        print(row_s)
    print(f"    TOTAL FEAS / 17: T2Q={fam_c['T2Q']['feas_ie']}(IID {fam_c['T2Q']['feas_iid']}) | "
          f"ML={fam_c['ML']['feas_ie']}(IID {fam_c['ML']['feas_iid']}) | "
          f"SG={fam_c['SG']['feas_ie']}(IID {fam_c['SG']['feas_iid']}) | "
          f"INFEAS(3) IID viol SG={fam_c['SG']['infeas_iid']}")
print("\n  GRAND TOTAL ACROSS ALL 4 FAMILIES (68 feasible cells, 12 infeasible abstention cells):")
for lbl, d in grand.items():
    print(f"    {lbl:3s}: FEAS IE={d['feas_ie']}/68 vs IID={d['feas_iid']}/68 | INFEAS IE={d['infeas_ie']}/12 vs IID={d['infeas_iid']}/12")

# 2. Exact 40-cell PCA k-NN summary
print("\n=== 2. EXACT 40-CELL PCA k-NN SUMMARY ===")
HW = {"OSSL_OC_CrossLibrarySpec", "OSSL_pH_CrossLibrarySpec", "IDRC_Tablet_Assay_PureHardware", "Corn_Moisture_PureHardware"}
knn_w, knn_hw = 0, 0
for t, td in res["tasks"].items():
    for f in FAMS:
        if td["mode"] == "pure_hardware_pairs":
            ak = td["pooled_families"][f]["kNN"]["mean_aurc"]
            asg = td["pooled_families"][f]["u_specgum"]["mean_aurc"]
        else:
            ak = td["families"][f]["ranking"]["kNN"]["aurc_oot"]
            asg = td["families"][f]["ranking"][f"{f}_u_specgum"]["aurc_oot"]
        if asg < ak:
            knn_w += 1
            if t in HW: knn_hw += 1
print(f"  SpecGUM beats PCA k-NN on AURC: {knn_w}/40 ({100*knn_w/40:.1f}%) | HW/CrossLib: {knn_hw}/16 ({100*knn_hw/16:.1f}%)")

# 3. 2,000-draw group-cluster bootstrap 95% CIs on Delta-NLL and Delta-Winkler95 (SpecGUM - u_stat; negative favors SpecGUM!)
print("\n=== 3. CLUSTER-BOOTSTRAP 95% CIs ON DELTA-NLL AND DELTA-WINKLER95 ===")
nll_cis = {}
for t, td in res["tasks"].items():
    if td["mode"] == "pure_hardware_pairs": continue
    tk = tasks_map[t]
    y_con, g_con = tk["y_con"], tk["g_con"]
    uniq_g = [g for g in sorted(set(g_con)) if int(np.sum(g_con == g)) >= 5]
    nll_cis[t] = {}
    for f in FAMS:
        yh = sealed[f"{t}__{f}_yhat"]
        err = np.abs(yh - y_con)
        u_st = np.maximum(sealed[f"{t}__{ML_KEY[f]}"], 1e-6)
        u_sg = np.maximum(sealed[f"{t}__{f}_u_specgum"], 1e-6)
        nll_d_i = (0.5 * np.log(2 * np.pi * u_sg**2) + 0.5 * (err / u_sg)**2) - (0.5 * np.log(2 * np.pi * u_st**2) + 0.5 * (err / u_st)**2)
        w_sg = 3.92 * u_sg + 40.0 * np.maximum(err - 1.96 * u_sg, 0.0)
        w_st = 3.92 * u_st + 40.0 * np.maximum(err - 1.96 * u_st, 0.0)
        wk_d_i = w_sg - w_st
        g_blocks = [(nll_d_i[g_con == g], wk_d_i[g_con == g]) for g in uniq_g]
        rng = np.random.RandomState(2026)
        M = len(g_blocks)
        bn, bw = np.empty(2000), np.empty(2000)
        for b in range(2000):
            pick = rng.randint(0, M, size=M)
            bn[b] = float(np.mean(np.concatenate([g_blocks[i][0] for i in pick])))
            bw[b] = float(np.mean(np.concatenate([g_blocks[i][1] for i in pick])))
        ci_n = [round(float(np.percentile(bn, 2.5)), 3), round(float(np.percentile(bn, 97.5)), 3)]
        ci_w = [round(float(np.percentile(bw, 2.5)), 3), round(float(np.percentile(bw, 97.5)), 3)]
        nll_cis[t][f] = {"dnll_ci95": ci_n, "dwink_ci95": ci_w}
        if f in ("deep", "xgb") or t == "OSSL_OC_CrossLibrarySpec":
            print(f"  {t:26s} {f:5s} | dNLL CI95={ci_n} | dWink CI95={ci_w}")

with open(os.path.join(OUT_DIR, "proper_scoring_cis.json"), "w") as fp:
    json.dump(nll_cis, fp, indent=2)

# 4. Inspect real spectra for Fig. 1 (IDRC Tablet Inst1 vs Inst2 & OSSL Metrohm vs ASD)
print("\n=== 4. REAL SPECTRA SELECTION FOR NEW FIG. 1 ===")
dt = np.load(os.path.join(DATA_DIR, "nir_tablet", "tablet_shootout.npz"), allow_pickle=True)
X1_c, X2_c, y_c = dt["X1_con"], dt["X2_con"], dt["Y_con"][:, 2]
# Pick tablet with largest Inst2 Band 4 saturation & big Full Deep error vs accurate LocalCons_Med!
yh_d = sealed["IDRC_Tablet_Assay_PureHardware__Inst1_to_Inst2__deep_yhat"]
ym_d = sealed["IDRC_Tablet_Assay_PureHardware__Inst1_to_Inst2__deep_ymed"]
err_f = np.abs(yh_d - y_c); err_m = np.abs(ym_d - y_c)
b4_max = np.max(X2_c[:, 487:], axis=1)
score_idrc = (err_f - err_m) * (b4_max > 4.0)
i_best = int(np.argmax(score_idrc))
print(f"  IDRC Tablet idx={i_best}: true={y_c[i_best]:.1f} mg | Deep Full={yh_d[i_best]:.1f} (err={err_f[i_best]:.1f}) | "
      f"LC_med={ym_d[i_best]:.1f} (err={err_m[i_best]:.1f}) | Band4 Amax={b4_max[i_best]:.2f} | "
      f"u_stat={sealed['IDRC_Tablet_Assay_PureHardware__Inst1_to_Inst2__deep_total_uq'][i_best]:.1f} | "
      f"u_SG={sealed['IDRC_Tablet_Assay_PureHardware__Inst1_to_Inst2__deep_u_specgum'][i_best]:.1f}")
print(f"  IDRC wavelengths keys: {dt.files}")

# OSSL Metrohm vs ASD sample with dramatic Full Deep collapse vs accurate LC_med!
do = np.load(os.path.join(DATA_DIR, "ossl_visnir", "ossl_visnir.npz"), allow_pickle=True)
m_con = (do["split"] == "CONFIRM") & np.isfinite(do["y_oc"]) & (do["y_oc"] > 0)
s_con = do["spectrometer"][m_con]
y_oc = np.log10(do["y_oc"][m_con].astype(np.float64))
X_oc = np.log10(1.0 / np.clip(do["X"][m_con].astype(np.float64), 1e-4, 10.0))
yh_o = sealed["OSSL_OC_CrossLibrarySpec__deep_yhat"]
ym_o = sealed["OSSL_OC_CrossLibrarySpec__deep_ymed"]
ust_o = sealed["OSSL_OC_CrossLibrarySpec__deep_total_uq"]
usg_o = sealed["OSSL_OC_CrossLibrarySpec__deep_u_specgum"]
ucp_o = sealed["OSSL_OC_CrossLibrarySpec__deep_u_coup"]
uvw_o = sealed["OSSL_OC_CrossLibrarySpec__deep_u_vw"]
met_idx = np.where(s_con == "Metrohm NIRS XDS RapidContent Analyzer")[0]
# Find a clean representative Metrohm topsoil where Full collapses (>0.6 dex) while LC_med is spot-on (<0.1 dex)
cand_m = [i for i in met_idx if abs(yh_o[i] - y_oc[i]) > 0.65 and abs(ym_o[i] - y_oc[i]) < 0.08 and ust_o[i] < 0.25]
if cand_m:
    j = cand_m[0]
    print(f"  OSSL Metrohm idx={j}: true={y_oc[j]:.2f} | Deep Full={yh_o[j]:.2f} (err={abs(yh_o[j]-y_oc[j]):.2f}) | "
          f"LC_med={ym_o[j]:.2f} (err={abs(ym_o[j]-y_oc[j]):.2f}) | u_stat={ust_o[j]:.2f} | u_SG={usg_o[j]:.2f} | "
          f"u_coup={ucp_o[j]:.2f} | u_vw={uvw_o[j]:.2f}")
print(f"  OSSL mean absorbance shapes: Metrohm={np.mean(X_oc[s_con=='Metrohm NIRS XDS RapidContent Analyzer'], axis=0)[[0,50,100,150,200]].round(2)}, "
      f"ASD={np.mean(X_oc[s_con=='ASD Labspec 2500'], axis=0)[[0,50,100,150,200]].round(2)}")
