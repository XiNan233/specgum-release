"""Print publication summary tables and aggregate statistics from confirmation_results.json."""
import os, json
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
OUT_DIR = str(get_results_dir())
res = json.load(open(os.path.join(OUT_DIR, "confirmation_results.json")))
man = json.load(open(os.path.join(OUT_DIR, "pre_unblind_manifest.json")))

FAMS = ["pls", "ridge", "xgb", "deep"]
ML_KEY = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}

print("=== 1. PRE-UNBLINDING REDUNDANCY GATE (10/10) ===")
for t, mt in man["tasks"].items():
    if mt["mode"] == "multigroup":
        g = "/".join("T" if mt[f"redundant_{f}"] else "F" for f in FAMS)
        print(f"  {t:32s} Gate={g} | r2_deep={mt['r2_deep']} | r2_pls={mt['r2_pls']}")
    elif mt["mode"] == "cross_library_spec":
        g = "/".join("T" if all(mt["per_spec_meta"][sp][f"redundant_{f}"] for sp in mt["spectrometers"]) else "F" for f in FAMS)
        print(f"  {t:32s} Gate={g}")
    else:
        g = "/".join("T" if all(mt["pair_meta"][p][f"redundant_{f}"] for p in mt["pairs"]) else "F" for f in FAMS)
        print(f"  {t:32s} Gate={g} | pair0_pls_ncomp={mt['pair_meta'][mt['pairs'][0]]['fit_info']['pls_ncomp']}")

print("\n=== 2. GLOBAL 40-CELL SCORECARD (Proper Scoring Rules, Ranking, LocalCons) ===")
nll_wins, wink_wins, aurc_ml_wins, aurc_t2q_wins, lc_mean_wins, lc_med_wins = 0, 0, 0, 0, 0, 0
hw_aurc_ml, hw_aurc_t2q, hw_lc_med, hw_nll, hw_wink = 0, 0, 0, 0, 0
nll_losses = []
wink_losses = []
norep_wins = 0
deep_ens_wins = 0
ridge_loio_wins = 0

HW_TASKS = {"OSSL_OC_CrossLibrarySpec", "OSSL_pH_CrossLibrarySpec", "IDRC_Tablet_Assay_PureHardware", "Corn_Moisture_PureHardware"}

for t, td in res["tasks"].items():
    for f in FAMS:
        if td["mode"] == "pure_hardware_pairs":
            pf = td["pooled_families"][f]
            c_st = pf["mean_calib_u_stat"]
            c_sg = pf["mean_calib_u_specgum"]
            a_ml = pf["primary_ml"]["mean_aurc"]
            a_t2q = pf["T2_Q"]["mean_aurc"]
            a_sg = pf["u_specgum"]["mean_aurc"]
            a_nr = pf["u_no_rep"]["mean_aurc"]
            m_full = pf["mean_full_mae"]
            m_lcm = pf["mean_localcons_mean_mae"]
            m_lcmed = pf["mean_localcons_med_mae"]
            if f == "deep" and a_sg < pf["deep_ens"]["mean_aurc"]:
                deep_ens_wins += 1
        else:
            fr = td["families"][f]
            c_st = fr["calibration"]["u_stat"]
            c_sg = fr["calibration"]["u_specgum"]
            a_ml = fr["ranking"][ML_KEY[f]]["aurc_oot"]
            a_t2q = fr["ranking"]["T2_Q"]["aurc_oot"]
            a_sg = fr["ranking"][f"{f}_u_specgum"]["aurc_oot"]
            a_nr = fr["ranking"][f"{f}_u_no_rep"]["aurc_oot"]
            m_full = fr["full_mae"]
            m_lcm = fr["localcons_mean_mae"]
            m_lcmed = fr["localcons_med_mae"]
            if f == "deep" and a_sg < fr["ranking"]["deep_ens"]["aurc_oot"]:
                deep_ens_wins += 1
            if f == "ridge" and fr["ranking"]["ridge_loio"]["aurc_oot"] < a_sg:
                ridge_loio_wins += 1

        if c_sg["gaussian_nll"] < c_st["gaussian_nll"]:
            nll_wins += 1
            if t in HW_TASKS: hw_nll += 1
        else:
            nll_losses.append((t, f, c_st["gaussian_nll"], c_sg["gaussian_nll"]))
        if c_sg["winkler_95"] < c_st["winkler_95"]:
            wink_wins += 1
            if t in HW_TASKS: hw_wink += 1
        else:
            wink_losses.append((t, f, c_st["winkler_95"], c_sg["winkler_95"]))
        if a_sg < a_ml:
            aurc_ml_wins += 1
            if t in HW_TASKS: hw_aurc_ml += 1
        if a_sg < a_t2q:
            aurc_t2q_wins += 1
            if t in HW_TASKS: hw_aurc_t2q += 1
        if m_lcm < m_full: lc_mean_wins += 1
        if m_lcmed < m_full:
            lc_med_wins += 1
            if t in HW_TASKS: hw_lc_med += 1
        if a_nr < a_sg: norep_wins += 1

print(f"  Gaussian NLL wins (SpecGUM < u_stat):   {nll_wins}/40 ({100*nll_wins/40:.1f}%) | HW/CrossLib: {hw_nll}/16")
print(f"  95% Winkler wins (SpecGUM < u_stat):    {wink_wins}/40 ({100*wink_wins/40:.1f}%) | HW/CrossLib: {hw_wink}/16")
print(f"  AURC wins vs Primary ML:                {aurc_ml_wins}/40 ({100*aurc_ml_wins/40:.1f}%) | HW/CrossLib: {hw_aurc_ml}/16")
print(f"  AURC wins vs T2+Q:                      {aurc_t2q_wins}/40 ({100*aurc_t2q_wins/40:.1f}%) | HW/CrossLib: {hw_aurc_t2q}/16")
print(f"  Deep AURC wins vs Deep_Ens:             {deep_ens_wins}/10")
print(f"  LocalCons_Mean < Full MAE:              {lc_mean_wins}/40 | LocalCons_Med < Full MAE: {lc_med_wins}/40 (HW: {hw_lc_med}/16)")
print(f"  u_no_rep beats full SpecGUM:            {norep_wins}/40 | Ridge_LOIO beats SpecGUM (8 MG/CL): {ridge_loio_wins}/8")
print(f"  NLL losses: {nll_losses}")
print(f"  Winkler losses: {wink_losses}")

print("\n=== 3. PURE-HARDWARE NIR BENCHMARKS (IDRC TABLET & CARGILL CORN) ===")
for t in ["IDRC_Tablet_Assay_PureHardware", "Corn_Moisture_PureHardware"]:
    print(f"\n  [{t}]")
    for f in FAMS:
        pf = res["tasks"][t]["pooled_families"][f]
        cs, cg = pf["mean_calib_u_stat"], pf["mean_calib_u_specgum"]
        d_m = 100 * (pf["mean_localcons_mean_mae"] - pf["mean_full_mae"]) / pf["mean_full_mae"]
        d_med = 100 * (pf["mean_localcons_med_mae"] - pf["mean_full_mae"]) / pf["mean_full_mae"]
        de = f" DEns={pf['deep_ens']['mean_aurc']:.4f}" if f == "deep" else ""
        print(f"    {f:5s} | MAE Full={pf['mean_full_mae']:.3f} LCm={pf['mean_localcons_mean_mae']:.3f}({d_m:+.1f}%) LCmed={pf['mean_localcons_med_mae']:.3f}({d_med:+.1f}%) | "
              f"T2Q={pf['T2_Q']['mean_aurc']:.4f} ML={pf['primary_ml']['mean_aurc']:.4f}{de} u_nr={pf['u_no_rep']['mean_aurc']:.4f} SG={pf['u_specgum']['mean_aurc']:.4f}(r={pf['u_specgum']['mean_rho']:+.2f}) | "
              f"NLL {cs['gaussian_nll']:.2f}->{cg['gaussian_nll']:.2f} Wink {cs['winkler_95']:.2f}->{cg['winkler_95']:.2f} PICP2 {cs['picp_2sig']*100:.1f}->{cg['picp_2sig']*100:.1f} WR={cg['width_ratio_vs_stat']:.2f}x")
    if t == "IDRC_Tablet_Assay_PureHardware":
        for p, pd in res["tasks"][t]["per_pair"].items():
            fp = pd["families"]["pls"]
            print(f"      IDRC pair {p} PLS: Full={fp['full_mae']:.2f} (bias={fp['full_bias']:+.2f}) LCm={fp['localcons_mean_mae']:.2f} LCmed={fp['localcons_med_mae']:.2f} | SG_rho={fp['ranking']['pls_u_specgum']['spearman']:+.2f} T2Q_rho={fp['ranking']['T2_Q']['spearman']:+.2f}")

print("\n=== 4. ALL 8 MULTI-GROUP & CROSS-LIBRARY TASKS (ALL 4 FAMILIES!) ===")
for t, td in res["tasks"].items():
    if td["mode"] == "pure_hardware_pairs": continue
    print(f"\n  [{t}] (N={td['n_con']}, G={td['n_con_groups']})")
    for f in FAMS:
        fr = td["families"][f]
        rk = fr["ranking"]
        cs, cg = fr["calibration"]["u_stat"], fr["calibration"]["u_specgum"]
        extra = f" DEns={rk['deep_ens']['aurc_oot']:.4f}" if f == "deep" else (f" LOIO={rk['ridge_loio']['aurc_oot']:.4f}" if f == "ridge" else "")
        pt, pm = fr["paired_vs_t2q"], fr["paired_vs_primary_ml"]
        print(f"    {f:5s} | MAE {fr['full_mae']:.3f}/LCm={fr['localcons_mean_mae']:.3f}/LCmed={fr['localcons_med_mae']:.3f} | "
              f"T2Q={rk['T2_Q']['aurc_oot']:.4f} kNN={rk['kNN']['aurc_oot']:.4f} ML={rk[ML_KEY[f]]['aurc_oot']:.4f}{extra} nr={rk[f'{f}_u_no_rep']['aurc_oot']:.4f} SG={rk[f'{f}_u_specgum']['aurc_oot']:.4f}(r={rk[f'{f}_u_specgum']['spearman']:+.2f}) | "
              f"pT2Q={pt['wilcoxon_p_two_sided']:.4g}(q={pt['bh_fdr_q']:.3g}) pML={pm['wilcoxon_p_two_sided']:.4g}(CI={pm['global_daurc_ci95']}) | "
              f"NLL {cs['gaussian_nll']:.2f}->{cg['gaussian_nll']:.2f} Wink {cs['winkler_95']:.2f}->{cg['winkler_95']:.2f} PICP2 {cs['picp_2sig']*100:.1f}->{cg['picp_2sig']*100:.1f} rmsZ {cs['rms_z_uncapped']:.2f}->{cg['rms_z_uncapped']:.2f} WR={cg['width_ratio_vs_stat']:.2f}x")

print("\n=== 5. OSSL_OC_CrossLibrarySpec PER-SPECTROMETER & WITHIN-vs-BETWEEN ATTRIBUTION ===")
oc = res["tasks"]["OSSL_OC_CrossLibrarySpec"]
for f in FAMS:
    print(f"  Attribution [{f:5s}]: {oc['within_vs_between_attribution'][f]}")
for sp, sd in oc["per_spectrometer"].items():
    print(f"  Spec={sp} (N={sd['n_con']}):")
    for f in ["xgb", "deep", "pls", "ridge"]:
        sf = sd["families"][f]
        print(f"    {f:5s} | MAE {sf['full_mae']:.3f}->LCm={sf['localcons_mean_mae']:.3f}/LCmed={sf['localcons_med_mae']:.3f} | T2Q={sf['T2_Q']['aurc_oot']:.4f} ML={sf['primary_ml']['aurc_oot']:.4f} SG={sf['u_specgum']['aurc_oot']:.4f} | NLL {sf['calib_stat']['gaussian_nll']:.2f}->{sf['calib_specgum']['gaussian_nll']:.2f} PICP2 {sf['calib_stat']['picp_2sig']*100:.1f}->{sf['calib_specgum']['picp_2sig']*100:.1f}")

print("\n=== 6. SERS LASER-WAVELENGTH STRATIFICATION (532 nm vs 785 nm) ===")
for laz, ld in res["tasks"]["SERS_Conc_CrossLab"]["per_laser"].items():
    print(f"  Laser={laz} nm (N={ld['n_con']}, labs={ld['n_labs']}):")
    for f in FAMS:
        lf = ld["families"][f]
        print(f"    {f:5s} | MAE={lf['full_mae']:.3f} LCmed={lf['localcons_med_mae']:.3f} | T2Q={lf['T2_Q']['aurc_oot']:.4f} ML={lf['primary_ml']['aurc_oot']:.4f} SG={lf['u_specgum']['aurc_oot']:.4f} | NLL {lf['calib_stat']['gaussian_nll']:.2f}->{lf['calib_specgum']['gaussian_nll']:.2f} PICP2 {lf['calib_stat']['picp_2sig']*100:.1f}->{lf['calib_specgum']['picp_2sig']*100:.1f}")

print("\n=== 7. EXACT SPLIT-GROUP LEFT-CONTINUOUS IE-CRC (FEASIBLE vs ALL, PER-TASK, CONDITIONAL RISK) ===")
ie_tasks = [t for t, d in res["tasks"].items() if d.get("ie_eligible")]
for f in FAMS:
    print(f"\n  Family={f.upper()}")
    ml_k = ML_KEY[f]; sg_k = f"{f}_u_specgum"
    tot_ie_v = {k: 0 for k in ["T2_Q", ml_k, sg_k]}
    tot_iid_v = {k: 0 for k in ["T2_Q", ml_k, sg_k]}
    for a in ["0.10", "0.15", "0.20", "0.25"]:
        feas_t = [t for t in ie_tasks if res["tasks"][t]["families"][f]["crc_split_eval"][sg_k]["alphas"][a]["feasible_ie"]]
        line = f"    alpha={a} (feas={len(feas_t)}/5): "
        for sk, lbl in [("T2_Q", "T2Q"), (ml_k, "ML"), (sg_k, "SG")]:
            all_l = [res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_loss"] for t in ie_tasks]
            all_c = [res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_cov"] for t in ie_tasks]
            f_l = [res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_loss"] for t in feas_t]
            f_c = [res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_cov"] for t in feas_t]
            vi = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["ie_viol"] for t in ie_tasks)
            vd = sum(res["tasks"][t]["families"][f]["crc_split_eval"][sk]["alphas"][a]["iid_viol"] for t in ie_tasks)
            tot_ie_v[sk] += vi; tot_iid_v[sk] += vd
            line += f"{lbl}[allL={np.mean(all_l):.4f} fL={np.mean(f_l):.4f} v={vi}/{vd} allC={100*np.mean(all_c):.1f}% fC={100*np.mean(f_c):.1f}%] "
        print(line)
    print(f"    TOTAL VIOL / 20: T2Q={tot_ie_v['T2_Q']}(IID {tot_iid_v['T2_Q']}) | ML={tot_ie_v[ml_k]}(IID {tot_iid_v[ml_k]}) | SG={tot_ie_v[sg_k]}(IID {tot_iid_v[sg_k]})")

print("\n  Per-task Deep Split-Group IE-CRC breakdown (alpha=0.15, 0.20, 0.25):")
for t in ie_tasks:
    sp = res["tasks"][t]["families"]["deep"]["crc_split_eval"]
    mcal = sp["deep_u_specgum"]["M_cal_groups"]
    print(f"    {t:24s} (M_cal={mcal}, min_a={sp['deep_u_specgum']['min_alpha_ie']:.3f}):")
    for a in ["0.10", "0.15", "0.20", "0.25"]:
        d_sg = sp["deep_u_specgum"]["alphas"][a]
        d_ml = sp["deep_total_uq"]["alphas"][a]
        d_t2 = sp["T2_Q"]["alphas"][a]
        print(f"      a={a} feas={str(d_sg['feasible_ie']):5s} | SG: L={d_sg['ie_loss']:.4f} C={100*d_sg['ie_cov']:5.1f}% L/C={d_sg['ie_cond_risk']} | "
              f"ML: L={d_ml['ie_loss']:.4f} C={100*d_ml['ie_cov']:5.1f}% (ML@SG_L={100*d_ml['cov_at_sg_loss']:5.1f}%) | "
              f"T2Q: L={d_t2['ie_loss']:.4f} C={100*d_t2['ie_cov']:5.1f}% (T2Q@SG_L={100*d_t2['cov_at_sg_loss']:5.1f}%)")
