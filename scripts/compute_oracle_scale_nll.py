"""
Post-unblinding exploratory analysis (no retraining, sealed predictions untouched):
Test-set oracle single-scale recalibration of u_stat vs. SpecGUM.

For each of the 40 task x family cells, both u_stat and u_SpecGUM are given their
NLL-optimal single global scale factor s* = RMS(z) fitted ON THE TEST SET ITSELF
(an optimistic upper bound for any 1-parameter variance recalibration). Comparing the
oracle-scaled NLLs isolates the heteroscedastic (per-sample shape) information content
of each uncertainty score from pure global under-/over-dispersion.
Pure-hardware tasks are scaled per directed pair and averaged across pairs (as in Table 2).
"""
import os, sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from specgum.paths import get_results_dir
from run_blind_confirmation import load_tasks

OUT_DIR = str(get_results_dir())
sealed = np.load(os.path.join(OUT_DIR, "sealed_predictions.npz"), allow_pickle=True)
res = json.load(open(os.path.join(OUT_DIR, "confirmation_results.json")))
ML = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}
FAMS = ["pls", "ridge", "xgb", "deep"]


def nll(e, u):
    u = np.maximum(u, 1e-6)
    return float(np.mean(0.5 * np.log(2 * np.pi * u ** 2) + 0.5 * (e / u) ** 2))


def nll_oracle(e, u):
    u = np.maximum(u, 1e-6)
    s = float(np.sqrt(np.mean((e / u) ** 2)))
    return nll(e, s * u), s


def cell(prefix, fam, y):
    e = np.abs(sealed[f"{prefix}{fam}_yhat"] - y)
    us, ug = sealed[f"{prefix}{ML[fam]}"], sealed[f"{prefix}{fam}_u_specgum"]
    n_s, n_g = nll(e, us), nll(e, ug)
    o_s, s_s = nll_oracle(e, us)
    o_g, s_g = nll_oracle(e, ug)
    return n_s, n_g, o_s, o_g, s_s, s_g


tasks = {tk["name"]: tk for tk in load_tasks(include_confirm_y=True)}
rows = []
for name, tk in tasks.items():
    mode = res["tasks"][name]["mode"]
    for fam in FAMS:
        if mode == "pure_hardware_pairs":
            vals = np.array([cell(f"{name}__{p[0]}__", fam, p[4]) for p in tk["pairs"]])
            v = vals.mean(axis=0)
            ref_s = res["tasks"][name]["pooled_families"][fam]["mean_calib_u_stat"]["gaussian_nll"]
            ref_g = res["tasks"][name]["pooled_families"][fam]["mean_calib_u_specgum"]["gaussian_nll"]
        else:
            v = cell(f"{name}__", fam, tk["y_con"])
            cb = res["tasks"][name]["families"][fam]["calibration"]
            ref_s, ref_g = cb["u_stat"]["gaussian_nll"], cb["u_specgum"]["gaussian_nll"]
        rows.append(dict(task=name, fam=fam, nll_stat=v[0], nll_sg=v[1], orc_stat=v[2], orc_sg=v[3],
                         s_stat=v[4], s_sg=v[5], chk=max(abs(v[0] - ref_s), abs(v[1] - ref_g))))

ctrl = lambda r: "aCDOM" in r["task"]
hw = lambda r: r["task"] in ("IDRC_Tablet_Assay_PureHardware", "Corn_Moisture_PureHardware",
                             "OSSL_OC_CrossLibrarySpec", "OSSL_pH_CrossLibrarySpec")
win = lambda r: r["orc_sg"] < r["orc_stat"]
print(f"max |NLL - JSON| = {max(r['chk'] for r in rows):.5f}")
print(f"Oracle-scaled SpecGUM NLL < oracle-scaled u_stat NLL: all {sum(map(win, rows))}/40, "
      f"non-control {sum(win(r) for r in rows if not ctrl(r))}/36, hw+xlib {sum(win(r) for r in rows if hw(r))}/16")
nonlin = [r for r in rows if r["fam"] in ("xgb", "deep")]
print(f"nonlinear: {sum(map(win, nonlin))}/20 ; linear: {sum(win(r) for r in rows if r['fam'] in ('pls','ridge'))}/20")
d = np.array([r["orc_stat"] - r["orc_sg"] for r in rows if not ctrl(r)])
print(f"non-control median oracle NLL gain = {np.median(d):.3f} nats; range [{d.min():.3f}, {d.max():.3f}]")
print(f"native u_stat oracle scale s* range: [{min(r['s_stat'] for r in rows):.2f}, {max(r['s_stat'] for r in rows):.2f}]")
for r in rows:
    print(f"{r['task']:<32}{r['fam']:<6} nat {r['nll_stat']:7.3f}->{r['nll_sg']:7.3f} | oracle {r['orc_stat']:7.3f} vs {r['orc_sg']:7.3f} "
          f"{'SG' if win(r) else 'stat'}  s*={r['s_stat']:.2f}/{r['s_sg']:.2f}")
json.dump(rows, open(os.path.join(OUT_DIR, "oracle_scale_nll.json"), "w"), indent=1)
