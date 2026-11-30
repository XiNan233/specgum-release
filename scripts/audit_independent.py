"""
Independent verification script that checks SHA-256 sealing integrity and
recomputes all 1,888 primary metrics directly from sealed_predictions.npz
and curated benchmark .npz archives.
"""
import os, json
import numpy as np
from scipy.stats import spearmanr
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blind_confirmation import load_tasks, sha256_file, OUT_DIR, ALPHAS


def rc_metrics(err, oot, score):
    grid = np.linspace(0.10, 1.0, 91)
    N = len(oot)
    idx = np.argsort(score, kind="mergesort")
    o = oot[idx]
    rc = np.array([float(np.mean(o[:max(1, int(np.floor(c * N)))])) for c in grid])
    aurc = float(np.trapezoid(rc, grid) / 0.90)
    o50 = float(np.mean(o[:max(1, int(0.50 * N))]))
    rho = float(spearmanr(score, err).statistic)
    if not np.isfinite(rho):
        rho = 0.0
    return aurc, o50, rho


def calib_metrics(err, u):
    us = np.maximum(u, 1e-6)
    z = err / us
    p1 = float(np.mean(err <= us))
    p2 = float(np.mean(err <= 2.0 * us))
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * (us ** 2)) + 0.5 * (z ** 2)))
    hw = 1.96 * us
    wink = float(np.mean(2.0 * hw + 40.0 * np.maximum(err - hw, 0.0)))
    return p1, p2, nll, wink


def main():
    man_path = os.path.join(OUT_DIR, "pre_unblind_manifest.json")
    sealed_path = os.path.join(OUT_DIR, "sealed_predictions.npz")
    res_path = os.path.join(OUT_DIR, "confirmation_results.json")

    manifest = json.load(open(man_path))
    res = json.load(open(res_path))
    assert sha256_file(sealed_path) == manifest["sealed_predictions_sha256"] == res["verified_sealed_sha256"]
    assert sha256_file(man_path) == res["manifest_sha256"]

    sealed = np.load(sealed_path, allow_pickle=True)
    tasks = load_tasks(include_confirm_y=True)

    checks = 0
    max_diff = 0.0

    def chk(val, ref, label, tol=1.5e-4):
        nonlocal checks, max_diff
        d = abs(val - ref)
        max_diff = max(max_diff, d)
        assert d <= tol, f"Audit mismatch {label}: got {val:.6f} vs {ref:.6f} (diff={d:.6f})"
        checks += 1

    for tk in tasks:
        name = tk["name"]
        mode = tk["mode"]
        if mode in ("multigroup", "cross_library_spec"):
            y_con, g_con, tol = tk["y_con"], tk["g_con"], tk["tol"]
            for fam in ["pls", "ridge", "xgb", "deep"]:
                fr = res["tasks"][name]["families"][fam]
                yh = sealed[f"{name}__{fam}_yhat"]
                yb = sealed[f"{name}__{fam}_ybar"]
                ym = sealed[f"{name}__{fam}_ymed"]
                err = np.abs(yh - y_con); oot = (err > tol).astype(np.float64)
                chk(float(np.mean(err)), fr["full_mae"], f"{name}/{fam}/full_mae")
                chk(float(np.mean(oot)), fr["full_oot"], f"{name}/{fam}/full_oot")
                chk(float(np.mean(np.abs(yb - y_con))), fr["localcons_mean_mae"], f"{name}/{fam}/lc_mean_mae")
                chk(float(np.mean(np.abs(ym - y_con))), fr["localcons_med_mae"], f"{name}/{fam}/lc_med_mae")

                ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                for sk in ["T2_Q", "kNN", ml_k, f"{fam}_u_phys", f"{fam}_u_no_rep", f"{fam}_u_specgum"]:
                    a, o50, rho = rc_metrics(err, oot, sealed[f"{name}__{sk}"])
                    chk(a, fr["ranking"][sk]["aurc_oot"], f"{name}/{fam}/{sk}/aurc")
                    chk(o50, fr["ranking"][sk]["oot50"], f"{name}/{fam}/{sk}/oot50")
                    chk(rho, fr["ranking"][sk]["spearman"], f"{name}/{fam}/{sk}/rho")

                for ck, sk_u in [("u_stat", ml_k), ("u_specgum", f"{fam}_u_specgum")]:
                    p1, p2, nll, wink = calib_metrics(err, sealed[f"{name}__{sk_u}"])
                    chk(p1, fr["calibration"][ck]["picp_1sig"], f"{name}/{fam}/{ck}/picp1")
                    chk(p2, fr["calibration"][ck]["picp_2sig"], f"{name}/{fam}/{ck}/picp2")
                    chk(nll, fr["calibration"][ck]["gaussian_nll"], f"{name}/{fam}/{ck}/nll", tol=5e-4)
                    chk(wink, fr["calibration"][ck]["winkler_95"], f"{name}/{fam}/{ck}/winkler", tol=5e-4)

                if mode == "multigroup" and tk["ie_eligible"]:
                    uniq_g = [g for g in sorted(set(g_con)) if int(np.sum(g_con == g)) >= 5]
                    oot_sp = (np.abs(sealed[f"{name}__SPLIT__{fam}_yhat"] - y_con) > tol).astype(np.float64)
                    for sk in ["T2_Q", ml_k, f"{fam}_u_specgum"]:
                        sc_sp = sealed[f"{name}__SPLIT__{sk}"]
                        th_sp = manifest["tasks"][name]["crc_split"][fam][sk]
                        for a_val in ALPHAS:
                            ak = f"{a_val:.2f}"
                            le = float(np.mean([np.mean((sc_sp[g_con == g] < th_sp["ie"][ak]) * oot_sp[g_con == g]) for g in uniq_g]))
                            ce = float(np.mean([np.mean(sc_sp[g_con == g] < th_sp["ie"][ak]) for g in uniq_g]))
                            chk(le, fr["crc_split_eval"][sk]["alphas"][ak]["ie_loss"], f"{name}/{fam}/{sk}/{ak}/split_ie_loss")
                            chk(ce, fr["crc_split_eval"][sk]["alphas"][ak]["ie_cov"], f"{name}/{fam}/{sk}/{ak}/split_ie_cov")
        else:
            tol = tk["tol"]
            for pname, _, _, _, y_con in tk["pairs"]:
                for fam in ["pls", "ridge", "xgb", "deep"]:
                    fr = res["tasks"][name]["per_pair"][pname]["families"][fam]
                    yh = sealed[f"{name}__{pname}__{fam}_yhat"]
                    yb = sealed[f"{name}__{pname}__{fam}_ybar"]
                    ym = sealed[f"{name}__{pname}__{fam}_ymed"]
                    err = np.abs(yh - y_con); oot = (err > tol).astype(np.float64)
                    chk(float(np.mean(err)), fr["full_mae"], f"{name}/{pname}/{fam}/full_mae")
                    chk(float(np.mean(np.abs(yb - y_con))), fr["localcons_mean_mae"], f"{name}/{pname}/{fam}/lc_mean_mae")
                    chk(float(np.mean(np.abs(ym - y_con))), fr["localcons_med_mae"], f"{name}/{pname}/{fam}/lc_med_mae")
                    ml_k = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}[fam]
                    for sk in ["T2_Q", ml_k, f"{fam}_u_phys", f"{fam}_u_specgum"]:
                        a, o50, rho = rc_metrics(err, oot, sealed[f"{name}__{pname}__{sk}"])
                        chk(a, fr["ranking"][sk]["aurc_oot"], f"{name}/{pname}/{fam}/{sk}/aurc")
                        chk(o50, fr["ranking"][sk]["oot50"], f"{name}/{pname}/{fam}/{sk}/oot50")
                    p1, p2, nll, wink = calib_metrics(err, sealed[f"{name}__{pname}__{fam}_u_specgum"])
                    chk(p2, fr["calibration"]["u_specgum"]["picp_2sig"], f"{name}/{pname}/{fam}/picp2")
                    chk(nll, fr["calibration"]["u_specgum"]["gaussian_nll"], f"{name}/{pname}/{fam}/nll", tol=5e-4)
                    chk(wink, fr["calibration"]["u_specgum"]["winkler_95"], f"{name}/{pname}/{fam}/winkler", tol=5e-4)

    receipt = {
        "status": "PASS",
        "total_independent_checks": checks,
        "max_rounding_diff": round(max_diff, 7),
        "sealed_predictions_sha256": sha256_file(sealed_path),
        "pre_unblind_manifest_sha256": sha256_file(man_path),
        "confirmation_results_sha256": sha256_file(res_path),
    }
    rec_path = os.path.join(OUT_DIR, "independent_audit.json")
    with open(rec_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
