"""
Generate Figures 1-6 (7.22 in print width) and the 5:2 Graphical Abstract
(3000 x 1200 px, 300 DPI) in unified Times New Roman + STIX typography.
"""
import os, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from specgum.paths import get_data_dir, get_figures_dir, get_raw_dir, get_results_dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blind_confirmation import load_tasks

DATA_DIR = str(get_data_dir())
OUT_DIR = str(get_results_dir())
FIG_DIR = str(get_figures_dir())
os.makedirs(FIG_DIR, exist_ok=True)

PRINT_W = 7.22  # Exact Elsevier 5p twocolumn \textwidth in inches (522 pt)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.9,
    "legend.fontsize": 7.1,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.linewidth": 0.70,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#1E293B",
    "axes.titlecolor": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.alpha": 0.80,
    "grid.linewidth": 0.48,
    "grid.linestyle": "-",
    "lines.linewidth": 1.50,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Restrained, high-contrast, colorblind-safe publication palette
C = {
    "navy": "#1E3F66",        # Source spectrum / primary dark ink accent
    "ml": "#2B5B84",          # Deep UQ / XGB / primary baseline
    "specgum": "#54357A",     # SpecGUM flagship (royal indigo-plum)
    "specgum_lt": "#856AA8",  # Muted plum (sensitivity variants)
    "u_phys": "#1B7A6E",      # Forest teal (physical consensus / u_phys / Deep in Fig 5)
    "T2_Q": "#B83E2B",        # Muted terracotta crimson (unseen spectrum / T^2+Q / violations)
    "kNN": "#C8892B",         # Warm ochre gold (PCA k-NN / non-robust weighted mean)
    "deep_ens": "#5D9EC5",    # Dusty cerulean (epistemic deep ensemble)
    "pls": "#5A6772",         # Cool charcoal slate (CV-PLS)
    "ridge": "#8E583A",       # Warm umber (CV-Ridge)
    "xgb": "#2B5B84",         # Prussian blue (XGBoost)
    "deep": "#1B7A6E",        # Forest teal (Deep ResMLP in Fig 5, distinct from SpecGUM plum)
    "oracle": "#334155",      # Charcoal slate (Oracle / True reference)
    "ink": "#0F172A",         # Primary dark text
    "muted": "#475569",       # Secondary slate text
    "rule": "#CBD5E1",        # Hairline rule/border
    "tint_a": "#F8FAFC",      # Ultra-soft cool tint
    "tint_b": "#FFFFFF",      # Pure white
    "tint_warn": "#FDF3F0",   # Delicate blush saturation tint
    "neg_bg": "#FDF2F2",      # Delicate negative-gain zone tint
}


def panel_title(ax, letter, text, pad=6):
    """Left-aligned publication panel title: bold letter + clean text."""
    ax.set_title(f"$\\mathbf{{{letter}}}$   {text}", loc="left", fontsize=8.3,
                 color=C["ink"], pad=pad)


def save_fig(fig, short_name, pad=0.06, tight=True):
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"{short_name}.{ext}")
        kw = dict(dpi=300, facecolor="white")
        if tight:
            kw.update(bbox_inches="tight", pad_inches=pad)
        fig.savefig(p, **kw)
    plt.close(fig)


def rc_curve(oot, score):
    grid = np.linspace(0.10, 1.0, 91)
    idx = np.argsort(score, kind="mergesort")
    o = oot[idx]
    N = len(o)
    return grid * 100.0, np.array([float(np.mean(o[:max(1, int(np.floor(c * N)))])) * 100.0 for c in grid])


def make_fig1(sealed):
    """
    Fig. 1: Complete Swiss-editorial redesign.
      - Row 1 (A, B): Clean real spectra (no floating gray sticker boxes!)
      - Row 2 (A', B'): Compact visual ±2σ interval strips directly beneath each spectrum
        showing Full Deep missing the true line vs. SpecGUM covering & Median f̃_w recovering
      - Row 3 (C): Minimalist white architectural pipeline cards with thin top accent rules
        and a crisp bottom Two-Tier bracket (no chunky rainbow PowerPoint boxes).
    """
    dt = np.load(os.path.join(DATA_DIR, "nir_tablet", "tablet_shootout.npz"), allow_pickle=True)
    do = np.load(os.path.join(DATA_DIR, "ossl_visnir", "ossl_visnir.npz"), allow_pickle=True)

    fig = plt.figure(figsize=(PRINT_W, 5.55), dpi=300)
    # Tighten vertical gap between each spectrum and its companion interval strip
    gs_top = fig.add_gridspec(2, 2, top=0.955, bottom=0.405, height_ratios=[3.0, 1.02], hspace=0.46, wspace=0.29)
    gs_bot = fig.add_gridspec(1, 1, top=0.315, bottom=0.02)

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axA_int = fig.add_subplot(gs_top[1, 0])
    axB_int = fig.add_subplot(gs_top[1, 1])
    axC = fig.add_subplot(gs_bot[0, 0])

    # ================= PANEL A: IDRC Tablet #4 Spectrum =================
    wl_t = dt["wavelengths"].astype(np.float64)
    x1 = dt["X1_con"][4].astype(np.float64)
    x2 = dt["X2_con"][4].astype(np.float64)
    bands_t = [(600, 922, "B1"), (924, 1248, "B2"), (1250, 1572, "B3"), (1574, 1898, "B4")]
    shades_t = [C["tint_a"], C["tint_b"], C["tint_a"], C["tint_warn"]]
    axA.xaxis.grid(False)
    for (lo, hi, blbl), sh in zip(bands_t, shades_t):
        axA.axvspan(lo, hi, color=sh, zorder=0)
        if lo > 600:
            axA.axvline(lo, color=C["rule"], lw=0.65, ls=":", zorder=1)
        axA.text(0.5 * (lo + hi), 6.52, blbl, ha="center", va="top", fontsize=7.2,
                 color=C["T2_Q"] if blbl == "B4" else C["muted"], fontweight="bold")
    axA.plot(wl_t, x1, color=C["navy"], lw=1.40, label="Spectrometer 1 (source)", zorder=3)
    axA.plot(wl_t, x2, color=C["T2_Q"], lw=1.30, ls="--", label="Spectrometer 2 (unseen)", zorder=4)
    axA.annotate("Saturation / noise floor\n($A_{\\max}=5.6$, unscreened)",
                 xy=(1775, 4.35), xytext=(1865, 1.55), ha="right", va="center",
                 fontsize=6.8, color="#8F281A",
                 arrowprops=dict(arrowstyle="-|>", color="#8F281A", lw=0.80,
                                 connectionstyle="arc3,rad=-0.18", mutation_scale=7))
    axA.annotate("Vis / stray-light\nedge", xy=(658, 3.22), xytext=(635, 1.45), ha="left", va="center",
                 fontsize=6.8, color=C["muted"],
                 arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.75, mutation_scale=7))
    axA.set_xlim(600, 1898); axA.set_ylim(0.0, 6.75)
    axA.set_yticks([0, 2, 4, 6])
    axA.set_xlabel("Wavelength (nm)", labelpad=2.5)
    axA.set_ylabel("Absorbance")
    panel_title(axA, "A", "Pure-hardware shift (IDRC Tablet #4)")
    axA.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), frameon=False, fontsize=6.9, handlelength=1.5)

    # ================= PANEL A': Visual ±2σ Interval Strip (Tablet #4) =================
    axA_int.yaxis.grid(False)
    axA_int.xaxis.grid(True, color="#E2E8F0", lw=0.45)
    axA_int.spines["left"].set_visible(False)
    axA_int.tick_params(axis="y", length=0, pad=4)
    true_t = 208.9
    yhat_t, u_st_t, u_sg_t, ymed_t = 175.1, 6.04, 26.69, 199.7
    axA_int.axvline(true_t, color=C["ink"], ls="--", lw=1.0, zorder=2)
    axA_int.text(true_t + 2.5, 2.38, "True 208.9", fontsize=6.5, color=C["ink"], fontweight="bold", va="center")
    # Row 2: Full Deep (±2σ)
    axA_int.errorbar(yhat_t, 2, xerr=2 * u_st_t, fmt="o", color=C["T2_Q"], ms=4.2, lw=1.6,
                     capsize=2.4, capthick=1.1, zorder=4)
    axA_int.text(yhat_t - 2 * u_st_t - 3.0, 2, "5.6$\\sigma$ miss", ha="right", va="center",
                 fontsize=6.5, color=C["T2_Q"], fontweight="bold")
    # Row 1: SpecGUM (±2σ around f_full)
    axA_int.errorbar(yhat_t, 1, xerr=2 * u_sg_t, fmt="s", color=C["specgum"], ms=4.0, lw=1.6,
                     capsize=2.4, capthick=1.1, zorder=4)
    axA_int.text(yhat_t + 2 * u_sg_t + 3.5, 1, "$u=26.7$ mg", ha="left", va="center",
                 fontsize=6.5, color=C["specgum"], fontweight="bold")
    # Row 0: Median f̃_w
    axA_int.plot(ymed_t, 0, "D", color=C["u_phys"], ms=4.6, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    axA_int.text(ymed_t - 5.5, 0, "199.7 mg", ha="right", va="center", fontsize=6.5, color=C["u_phys"], fontweight="bold")
    axA_int.set_yticks([0, 1, 2])
    axA_int.set_yticklabels(["Median $\\tilde{f}_w$", "SpecGUM ($\\pm 2\\sigma$)", "Full Deep ($\\pm 2\\sigma$)"], fontsize=6.7)
    axA_int.set_xlim(108, 282); axA_int.set_ylim(-0.6, 2.75)
    axA_int.set_xlabel("Predicted active assay (mg)", fontsize=7.3, labelpad=2.0)

    # ================= PANEL B: OSSL Soil #3330 Spectrum =================
    m_con = (do["split"] == "CONFIRM") & np.isfinite(do["y_oc"]) & (do["y_oc"] > 0)
    s_con = do["spectrometer"][m_con]
    X_oc = np.log10(1.0 / np.clip(do["X"][m_con].astype(np.float64), 1e-4, 10.0))
    wl_o = np.linspace(450, 2450, X_oc.shape[1])
    x_met = X_oc[3330]
    x_asd = np.mean(X_oc[s_con == "ASD Labspec 2500"], axis=0)
    bands_o = [(450, 790, "B1"), (800, 1340, "B2"), (1350, 1890, "B3"), (1900, 2450, "B4")]
    shades_o = [C["tint_a"], C["tint_b"], C["tint_a"], C["tint_b"]]
    axB.xaxis.grid(False)
    for (lo, hi, blbl), sh in zip(bands_o, shades_o):
        axB.axvspan(lo, hi, color=sh, zorder=0)
        if lo > 450:
            axB.axvline(lo, color=C["rule"], lw=0.65, ls=":", zorder=1)
        axB.text(0.5 * (lo + hi), 0.18, blbl, ha="center", va="bottom", fontsize=7.2,
                 color=C["muted"], fontweight="bold")
    axB.plot(wl_o, x_asd, color=C["navy"], lw=1.40, label="ASD Labspec (source mean)", zorder=3)
    axB.plot(wl_o, x_met, color=C["T2_Q"], lw=1.30, ls="--", label="Metrohm XDS (unseen #3330)", zorder=4)
    axB.annotate("Broadband continuum offset\n& splice shift ($\\Delta_{\\mathrm{coup}}=0.57$)",
                 xy=(1520, 0.405), xytext=(1560, 0.80), ha="center", va="center",
                 fontsize=6.8, color="#8F281A",
                 arrowprops=dict(arrowstyle="-|>", color="#8F281A", lw=0.80,
                                 connectionstyle="arc3,rad=0.14", mutation_scale=7))
    axB.set_xlim(450, 2450); axB.set_ylim(0.14, 1.44)
    axB.set_yticks([0.2, 0.6, 1.0, 1.4])
    axB.set_xlabel("Wavelength (nm)", labelpad=2.5)
    axB.set_ylabel("Pseudo-absorbance $\\log_{10}(1/R)$")
    panel_title(axB, "B", "Cross-library shift (OSSL Soil #3330)")
    axB.legend(loc="upper right", frameon=False, fontsize=6.9, handlelength=1.5)

    # ================= PANEL B': Visual ±2σ Interval Strip (Soil #3330) =================
    axB_int.yaxis.grid(False)
    axB_int.xaxis.grid(True, color="#E2E8F0", lw=0.45)
    axB_int.spines["left"].set_visible(False)
    axB_int.tick_params(axis="y", length=0, pad=4)
    true_o = 0.9425
    yhat_o, u_st_o, u_sg_o, ymed_o = 1.6047, 0.1758, 0.5876, 0.9216
    axB_int.axvline(true_o, color=C["ink"], ls="--", lw=1.0, zorder=2)
    axB_int.text(true_o - 0.05, 2.38, "True 0.94", ha="right", fontsize=6.5, color=C["ink"], fontweight="bold", va="center")
    axB_int.errorbar(yhat_o, 2, xerr=2 * u_st_o, fmt="o", color=C["T2_Q"], ms=4.2, lw=1.6,
                     capsize=2.4, capthick=1.1, zorder=4)
    axB_int.text(yhat_o + 2 * u_st_o + 0.06, 2, "3.7$\\sigma$ miss", ha="left", va="center",
                 fontsize=6.5, color=C["T2_Q"], fontweight="bold")
    axB_int.errorbar(yhat_o, 1, xerr=2 * u_sg_o, fmt="s", color=C["specgum"], ms=4.0, lw=1.6,
                     capsize=2.4, capthick=1.1, zorder=4)
    axB_int.text(yhat_o + 2 * u_sg_o + 0.06, 1, "$u=0.59$ dex", ha="left", va="center",
                 fontsize=6.5, color=C["specgum"], fontweight="bold")
    axB_int.plot(ymed_o, 0, "D", color=C["u_phys"], ms=4.6, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    axB_int.text(ymed_o - 0.09, 0, "0.92 dex", ha="right", va="center", fontsize=6.5, color=C["u_phys"], fontweight="bold")
    axB_int.set_yticks([0, 1, 2])
    axB_int.set_yticklabels(["Median $\\tilde{f}_w$", "SpecGUM ($\\pm 2\\sigma$)", "Full Deep ($\\pm 2\\sigma$)"], fontsize=6.7)
    axB_int.set_xlim(0.20, 3.55); axB_int.set_ylim(-0.6, 2.75)
    axB_int.set_xlabel("Predicted $\\log_{10}(w_{\\mathrm{OC}}/\\%)$ (dex)", fontsize=7.3, labelpad=2.0)

    # ================= PANEL C: Minimalist Swiss-Editorial Two-Tier Pipeline =================
    axC.axis("off")
    axC.set_xlim(0, 100); axC.set_ylim(0, 32)
    axC.text(0.0, 31.2, "$\\mathbf{C}$   Two-tier label-free spectroscopic auditing & conformal risk control",
             fontsize=8.3, color=C["ink"], va="top", ha="left")

    def clean_card(x, y, w, h, num, title, body, accent):
        # Crisp white card with hairline border
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.55",
                           facecolor="white", edgecolor="#CBD5E1", linewidth=0.75, zorder=2)
        axC.add_patch(p)
        # Sleek 2.2 pt top accent bar
        bar = Rectangle((x + 0.35, y + h - 0.75), w - 0.70, 0.80,
                        facecolor=accent, edgecolor="none", zorder=3)
        axC.add_patch(bar)
        # Editorial number + bold title (no heavy filled header box!)
        axC.text(x + 1.1, y + h - 2.6, num, ha="left", va="top", fontsize=7.0,
                 fontweight="bold", color=accent, zorder=4)
        axC.text(x + 3.8, y + h - 2.6, title, ha="left", va="top", fontsize=7.2,
                 fontweight="bold", color=C["ink"], zorder=4)
        # Thin hairline divider beneath title
        axC.plot([x + 1.0, x + w - 1.0], [y + h - 5.5, y + h - 5.5], color="#E2E8F0", lw=0.6, zorder=3)
        axC.text(x + w / 2, y + (h - 5.8) / 2, body, ha="center", va="center",
                 fontsize=6.65, color="#334155", linespacing=1.32, zorder=4)

    cy, ch = 5.6, 20.6
    clean_card(0.3, cy, 19.6, ch, "01", "Screen & Slice",
               "Linear-range check over $\\Lambda$\nPartition $V\\geq 3$ bands\n+ SNV shape & mag. views", C["navy"])
    clean_card(22.3, cy, 23.8, ch, "02", "Internal Audit",
               "Redundancy Gate ($R^2_{v,\\mathrm{OOG}}\\geq 0.15$)\nWeighted median $\\tilde{f}_w(x)$\n$u_{\\mathrm{band}}^2 = V_w + \\Delta_{\\mathrm{coup}}^2$; $u_{\\mathrm{rep}}$", C["u_phys"])
    clean_card(48.5, cy, 22.8, ch, "03", "GUM Budget & Triage",
               "$u_{\\mathrm{phys}}=[(u_{\\mathrm{band}}^2+u_{\\mathrm{rep}}^2)/2]^{1/2}$\n$u_{\\mathrm{SpecGUM}}=(u_{\\mathrm{phys}}^2+u_{\\mathrm{stat}}^2)^{1/2}$\n4-regime physical fault triage", C["specgum"])
    clean_card(73.7, cy, 26.0, ch, "04", "Split-Group IE-CRC",
               "Exact $O(N\\,\\log N)$ cutoff $\\hat{\\lambda}_{\\mathrm{IE}}(\\alpha)$\nAccept if $u_{\\mathrm{SpecGUM}}<\\hat{\\lambda}_{\\mathrm{IE}}$\nFinite-sample risk $\\mathbb{E}[L]\\leq\\alpha$", C["T2_Q"])

    for x0, x1 in [(20.2, 22.0), (46.4, 48.2), (71.6, 73.4)]:
        axC.annotate("", xy=(x1, cy + ch / 2), xytext=(x0, cy + ch / 2),
                     arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.0, mutation_scale=8.5), zorder=5)

    # Subtle bottom Two-Tier architectural bracket
    by = 3.4
    # Tier 1 bracket (Cards 01-03)
    axC.plot([0.5, 0.5, 71.1, 71.1], [by + 0.9, by, by, by + 0.9], color=C["specgum"], lw=0.85, alpha=0.8)
    axC.text(35.8, by - 0.6, "Tier 1: Single-spectrum audit, consensus & 4-regime triage ($K\\geq 2$ instruments)",
             ha="center", va="top", fontsize=6.6, color=C["specgum"], fontweight="bold")
    # Tier 2 bracket (Card 04)
    axC.plot([73.9, 73.9, 99.5, 99.5], [by + 0.9, by, by, by + 0.9], color=C["T2_Q"], lw=0.85, alpha=0.8)
    axC.text(86.7, by - 0.6, "Tier 2: Network IE-CRC ($M_{\\mathrm{cal}}\\geq 1/\\alpha-1$)",
             ha="center", va="top", fontsize=6.6, color=C["T2_Q"], fontweight="bold")

    save_fig(fig, "fig1")


def make_fig2(res):
    """Fig. 2: Clean Nature-style lollipop ablations (zero line-text collisions) + component bars."""
    abl_path = os.path.join(OUT_DIR, "dev_ablations.json")
    if not os.path.isfile(abl_path):
        abl_path = str(Path(__file__).resolve().parent.parent / "results" / "dev_ablations.json")
    abl = json.load(open(abl_path))
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W, 3.45), dpi=300, gridspec_kw={"width_ratios": [1.24, 1.0]})

    ax = axes[0]
    rows = [
        ("$V=4$ + EMSC (deg. 2)", abl["V4_EMSC_only"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_EMSC_only']['calib_specgum']['gaussian_nll']:.2f}", C["u_phys"]),
        ("$V=6$ Physical Bands", abl["V6_physical"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V6_physical']['calib_specgum']['gaussian_nll']:.2f}", C["specgum"]),
        ("$V=4$ Physical (Default)", abl["V4_physical_globalSNV"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_physical_globalSNV']['calib_specgum']['gaussian_nll']:.2f}", C["specgum"]),
        ("$V=4$ Boundary $-20$ nm", abl["V4_shift_minus20nm"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_shift_minus20nm']['calib_specgum']['gaussian_nll']:.2f}", C["specgum_lt"]),
        ("$V=4$ Boundary $+20$ nm", abl["V4_shift_plus20nm"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_shift_plus20nm']['calib_specgum']['gaussian_nll']:.2f}", C["specgum_lt"]),
        ("$V=3$ Physical Bands", abl["V3_physical"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V3_physical']['calib_specgum']['gaussian_nll']:.2f}", C["specgum_lt"]),
        ("11-Mem Deep Ens (Epist.)", abl["EqualCompute_11Mem_DeepEns"]["deep_ens"]["aurc_oot"] * 100,
         "epistemic only", C["deep_ens"]),
        ("$V=4$ Local SNV+SG1", abl["V4_physical_localSNV"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_physical_localSNV']['calib_specgum']['gaussian_nll']:.2f}", C["kNN"]),
        ("$V=4$ Random Bagging", abl["V4_random_channels"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V4_random_channels']['calib_specgum']['gaussian_nll']:.2f}", C["T2_Q"]),
        ("$V=2$ Physical Bands", abl["V2_physical"]["u_specgum"]["aurc_oot"] * 100,
         f"NLL {abl['V2_physical']['calib_specgum']['gaussian_nll']:.2f}", C["T2_Q"]),
        ("11-Mem Deep UQ (Total)", abl["EqualCompute_11Mem_DeepEns"]["deep_total_uq"]["aurc_oot"] * 100,
         f"NLL {abl['EqualCompute_11Mem_DeepEns']['calib_tot_uq']['gaussian_nll']:.2f}", C["ml"]),
    ]
    ys = np.arange(len(rows))
    ax.yaxis.grid(False)
    for yi in range(0, len(rows), 2):
        ax.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
    tot_ref = abl["V4_physical_globalSNV"]["deep_total_uq"]["aurc_oot"] * 100
    ax.axvline(tot_ref, color=C["ml"], linestyle=":", linewidth=1.05, alpha=0.80, zorder=1)
    # Place reference callout cleanly ABOVE all rows at y=-0.78 (zero collision with dotted line or labels!)
    ax.text(tot_ref + 1.1, -0.78, f"5-Mem Deep UQ ({tot_ref:.1f}%)", color=C["ml"],
            fontsize=6.8, ha="left", va="center", fontweight="bold", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
    for yi, (lbl, aurc, note, col) in enumerate(rows):
        is_def = "Default" in lbl
        ax.hlines(yi, 40.0, aurc, color=col, alpha=0.45 if not is_def else 0.85,
                  linewidth=1.35 if not is_def else 2.0, zorder=2)
        mk = "D" if is_def else "o"
        ms = 5.5 if is_def else 4.7
        ax.plot(aurc, yi, mk, color=col, markersize=ms, markeredgecolor="white",
                markeredgewidth=0.65, zorder=4)
        ax.text(aurc + 0.9, yi, f"{aurc:.1f}% ({note})", va="center",
                fontsize=6.85, fontweight="bold" if is_def else "normal",
                color=C["ink"] if is_def else "#334155",
                zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.9, alpha=0.95))
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    for tick_lbl, r in zip(ax.get_yticklabels(), rows):
        if "Default" in r[0]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C["specgum"])
    ax.set_ylim(len(rows) - 0.4, -1.25)
    ax.set_xlim(40.0, 91.5)
    ax.set_xlabel("Dev. OSSL OC Cross-Library AURC (%, lower = better)")
    panel_title(ax, "A", "Dev. design, compute & EMSC ablations")

    ax = axes[1]
    ax.xaxis.grid(False)
    btasks = [
        ("OSSL_OC_CrossLibrarySpec", "OSSL OC\nCross-Lib"),
        ("OSSL_pH_CrossLibrarySpec", "OSSL pH\nCross-Lib"),
        ("SERS_Conc_CrossLab", "SERS\nCross-Lab"),
        ("Corn_Moisture_PureHardware", "Corn NIR\nPure-HW"),
    ]
    comps = [
        ("u_vw", "$\\sqrt{V_w}$", C["kNN"]),
        ("u_band", "$u_{\\mathrm{band}}$", C["u_phys"]),
        ("u_rep", "$u_{\\mathrm{rep}}$", C["T2_Q"]),
        ("u_no_rep", "$u_{\\mathrm{no\\text{-}rep}}$", C["deep_ens"]),
        ("ml", "Deep UQ", C["ml"]),
        ("u_specgum", "SpecGUM", C["specgum"]),
    ]
    xb = np.arange(len(btasks))
    wb = 0.132
    for ci, (ck, clbl, ccol) in enumerate(comps):
        vals = []
        for tn, _ in btasks:
            td = res["tasks"][tn]
            if td["mode"] == "pure_hardware_pairs":
                pf = td["pooled_families"]["deep"]
                if ck == "u_vw":
                    v = np.mean([td["per_pair"][p]["families"]["deep"]["ranking"]["deep_u_vw"]["aurc_oot"] for p in td["per_pair"]])
                elif ck == "ml":
                    v = pf["primary_ml"]["mean_aurc"]
                else:
                    v = pf[ck]["mean_aurc"]
            else:
                rk = td["families"]["deep"]["ranking"]
                kmap = {"u_vw": "deep_u_vw", "u_band": "deep_u_band", "u_rep": "deep_u_rep",
                        "u_no_rep": "deep_u_no_rep", "ml": "deep_total_uq", "u_specgum": "deep_u_specgum"}
                v = rk[kmap[ck]]["aurc_oot"]
            vals.append(v * 100.0)
        ax.bar(xb + (ci - 2.5) * wb, vals, wb, label=clbl, color=ccol,
               edgecolor="white", linewidth=0.50, alpha=0.94, zorder=3)
    ax.set_xticks(xb)
    ax.set_xticklabels([b[1] for b in btasks], fontsize=7.2)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Blind AURC (%, lower = better)")
    panel_title(ax, "B", "Component decomposition (Deep)")
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=6.9, handlelength=1.0, columnspacing=0.6)

    fig.tight_layout(w_pad=1.05)
    save_fig(fig, "fig2")


def make_fig3(res):
    """Fig. 3: Pure-Hardware NIR Consensus/Ranking & OSSL Per-Spectrometer Breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(PRINT_W, 2.95), dpi=300)
    fams = ["pls", "ridge", "xgb", "deep"]
    flbls = ["PLS", "Ridge", "XGB", "Deep"]
    x = np.arange(len(fams))
    w = 0.255

    ax = axes[0]
    ax.xaxis.grid(False)
    td = res["tasks"]["IDRC_Tablet_Assay_PureHardware"]["pooled_families"]
    v_full = [td[f]["mean_full_mae"] for f in fams]
    v_lcm = [td[f]["mean_localcons_mean_mae"] for f in fams]
    v_lcmed = [td[f]["mean_localcons_med_mae"] for f in fams]
    ax.bar(x - w, v_full, w, label="Full Spectrum", color=C["ml"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(x, v_lcm, w, label="Weighted Mean", color=C["kNN"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(x + w, v_lcmed, w, label="Weighted Median", color=C["u_phys"], edgecolor="white", lw=0.5, alpha=0.96, zorder=3)
    ax.text(0, v_lcm[0] + 0.55, "23.5", ha="center", va="bottom", fontsize=7.0, color="#8C5912", fontweight="bold")
    ax.text(1, v_lcm[1] + 0.55, "21.6", ha="center", va="bottom", fontsize=7.0, color="#8C5912", fontweight="bold")
    ax.text(2 + w + 0.08, v_lcm[2] + 0.55, "\u221223%", ha="center", va="bottom", fontsize=6.9, color="#125C52", fontweight="bold")
    ax.text(3 + w + 0.08, v_lcm[3] + 0.55, "\u221228%", ha="center", va="bottom", fontsize=6.9, color="#125C52", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(flbls, fontsize=7.3)
    ax.set_xlim(-0.55, 3.68); ax.set_ylim(0, 28.0)
    ax.set_ylabel("Mean assay MAE (mg)")
    panel_title(ax, "A", "IDRC tablet consensus")
    ax.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.05)

    ax = axes[1]
    ax.xaxis.grid(False)
    cd = res["tasks"]["Corn_Moisture_PureHardware"]["pooled_families"]
    ax.bar(x - w, [cd[f]["T2_Q"]["mean_aurc"] * 100 for f in fams], w, label="$T^2+Q$", color=C["T2_Q"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(x, [cd[f]["primary_ml"]["mean_aurc"] * 100 for f in fams], w, label="Predictive UQ", color=C["ml"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(x + w, [cd[f]["u_specgum"]["mean_aurc"] * 100 for f in fams], w, label="SpecGUM", color=C["specgum"], edgecolor="white", lw=0.5, alpha=0.96, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(flbls, fontsize=7.3)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean blind AURC (%)")
    panel_title(ax, "B", "Cargill corn ranking")
    ax.legend(loc="upper right", frameon=False, fontsize=6.9, handlelength=1.05)

    ax = axes[2]
    ax.xaxis.grid(False)
    ps = res["tasks"]["OSSL_OC_CrossLibrarySpec"]["per_spectrometer"]
    sp_order = ["ASD FieldSpec Pro FR", "ASD Labspec 2500", "Metrohm NIRS XDS RapidContent Analyzer"]
    sp_short = ["FieldSpec\n(ICRAF)", "Labspec\n(KSSL)", "Metrohm\n(LUCAS)"]
    xs = np.arange(len(sp_order))
    w4 = 0.195
    ax.bar(xs - 1.5 * w4, [ps[s]["families"]["deep"]["T2_Q"]["aurc_oot"] * 100 for s in sp_order], w4, label="$T^2+Q$", color=C["T2_Q"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(xs - 0.5 * w4, [ps[s]["families"]["deep"]["primary_ml"]["aurc_oot"] * 100 for s in sp_order], w4, label="Deep UQ", color=C["ml"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(xs + 0.5 * w4, [ps[s]["families"]["deep"]["deep_ens"]["aurc_oot"] * 100 for s in sp_order], w4, label="Deep Ens", color=C["deep_ens"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(xs + 1.5 * w4, [ps[s]["families"]["deep"]["u_specgum"]["aurc_oot"] * 100 for s in sp_order], w4, label="SpecGUM", color=C["specgum"], edgecolor="white", lw=0.5, alpha=0.96, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels(sp_short, fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Per-spectrometer AURC (%)")
    panel_title(ax, "C", "OSSL OC per-spec (Deep)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.9, handlelength=1.05)

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig3")


def make_fig4(sealed, tasks_map):
    """Fig. 4: 6-Panel Blind Risk-Coverage Curves strictly on Deep ResMLP."""
    panels = [
        ("A", "GLORIA_Chla", "GLORIA Chl-$a$ (14 campaigns)"),
        ("B", "GLORIA_TSS", "GLORIA TSS (15 campaigns)"),
        ("C", "SERS_Conc_CrossLab", "SERS adenine (6 labs, $V=3$)"),
        ("D", "OSSL_OC_CrossLibrarySpec", "OSSL OC (cross-library)"),
        ("E", "OSSL_pH_CrossLibrarySpec", "OSSL pH (2-library swap)"),
        ("F", "OSSL_Clay_CrossRegion", "OSSL clay (38 regions)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(PRINT_W, 4.60), dpi=300)
    curves = [
        ("T2_Q", "$T^2+Q$ (CV-PLS)", C["T2_Q"], "--", 1.25, 3),
        ("kNN", "PCA $k$-NN", C["kNN"], ":", 1.35, 3),
        ("deep_ens", "Deep Ens (Epist.)", C["deep_ens"], "-.", 1.25, 4),
        ("deep_total_uq", "Deep Heteroscedastic UQ", C["ml"], "-.", 1.45, 4),
        ("deep_u_phys", "$u_{\\mathrm{phys}}$", C["u_phys"], "-", 1.35, 5),
        ("deep_u_specgum", "SpecGUM", C["specgum"], "-", 2.00, 6),
    ]
    for ax, (plet, tname, title) in zip(axes.ravel(), panels):
        tk = tasks_map[tname]
        y_true, tol = tk["y_con"], tk["tol"]
        yh = sealed[f"{tname}__deep_yhat"]
        err = np.abs(yh - y_true)
        oot = (err > tol).astype(np.float64)
        for sk, lbl, col, ls, lw, zo in curves:
            gx, gy = rc_curve(oot, sealed[f"{tname}__{sk}"])
            ax.plot(gx, gy, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=zo)
        gx, gy_o = rc_curve(oot, err)
        ax.plot(gx, gy_o, label="Oracle", color=C["oracle"], linestyle=":", linewidth=1.10, alpha=0.80, zorder=2)
        ax.set_title(f"$\\mathbf{{{plet}}}$  {title}", loc="left", fontsize=7.8, color=C["ink"], pad=5)
        ax.set_xlim(10, 100)
        y_top = min(100.0, max(28.0, float(np.mean(oot) * 155.0)))
        ax.set_ylim(0, y_top)
        ax.tick_params(labelsize=7.1)

    for ax in axes[1, :]:
        ax.set_xlabel("Delivery coverage (%)", fontsize=7.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("OOT rate (%)", fontsize=7.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.005), fontsize=7.2, handlelength=1.7, columnspacing=1.1)
    fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.95, w_pad=0.85)
    save_fig(fig, "fig4")


def make_fig5(res):
    """Fig. 5: 4-Family Gaussian NLL Improvement & Selective AURC Gain."""
    t_order = [
        ("OSSL_OC_CrossLibrarySpec", "OC\nX-Lib"),
        ("OSSL_pH_CrossLibrarySpec", "pH\nX-Lib"),
        ("SERS_Conc_CrossLab", "SERS\nX-Lab"),
        ("OSSL_Clay_CrossRegion", "Clay\nX-Reg"),
        ("OSSL_OC_CrossRegion", "OC\nX-Reg"),
        ("GLORIA_Chla", "Chl-$a$"),
        ("GLORIA_TSS", "TSS"),
        ("GLORIA_aCDOM440", "$a_{\\mathrm{CDOM}}^*$\n(Ctrl)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W, 3.12), dpi=300)
    x = np.arange(len(t_order))
    w = 0.205
    fspecs = [
        ("pls", "CV-PLS", C["pls"]),
        ("ridge", "CV-Ridge", C["ridge"]),
        ("xgb", "XGBoost", C["xgb"]),
        ("deep", "Deep ResMLP", C["deep"]),
    ]
    ml_keys = {"pls": "pls_pred_se", "ridge": "ridge_pred_se", "xgb": "xgb_qwidth", "deep": "deep_total_uq"}

    ax = axes[0]
    ax.xaxis.grid(False)
    ax.axhspan(-0.26, 0.0, color=C["neg_bg"], alpha=0.80, zorder=0)
    ax.axhline(0, color="#1E293B", linewidth=0.85, zorder=2)
    for fi, (fam, lbl, col) in enumerate(fspecs):
        vals = []
        for tn, _ in t_order:
            cb = res["tasks"][tn]["families"][fam]["calibration"]
            vals.append(cb["u_stat"]["gaussian_nll"] - cb["u_specgum"]["gaussian_nll"])
        ax.bar(x + (fi - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", lw=0.45, alpha=0.94, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in t_order], fontsize=7.2)
    ax.set_ylim(-0.26, 2.38)
    ax.set_yticks([-0.2, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("Gaussian NLL gain (nats, $>0$ better)")
    panel_title(ax, "A", "Proper scoring rule gain (NLL vs. $u_{\\mathrm{stat}}$)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.1)

    ax = axes[1]
    ax.xaxis.grid(False)
    all_v = []
    for fi, (fam, lbl, col) in enumerate(fspecs):
        vals = []
        for tn, _ in t_order:
            rk = res["tasks"][tn]["families"][fam]["ranking"]
            vals.append((rk[ml_keys[fam]]["aurc_oot"] - rk[f"{fam}_u_specgum"]["aurc_oot"]) * 100.0)
        all_v.extend(vals)
        ax.bar(x + (fi - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", lw=0.45, alpha=0.94, zorder=3)
    ymin = min(-7.0, min(all_v) - 1.2)
    ymax = max(all_v) + 1.8
    ax.axhspan(ymin, 0.0, color=C["neg_bg"], alpha=0.80, zorder=0)
    ax.axhline(0, color="#1E293B", linewidth=0.85, zorder=2)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in t_order], fontsize=7.2)
    ax.set_ylabel("AURC gain vs. predictive UQ (pp, $>0$ better)")
    panel_title(ax, "B", "Selective ranking gain vs. predictive UQ")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.1)

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig5")


def make_fig6(res):
    """Fig. 6: Exact Split-Group Left-Continuous IE-CRC Loss & Certified Coverage (Feasible Tasks)."""
    ie_tasks = [t for t, d in res["tasks"].items() if d.get("ie_eligible")]
    alphas = [0.10, 0.15, 0.20, 0.25]
    akeys = [f"{a:.2f}" for a in alphas]

    def feas_stat(sk, field):
        out = []
        for ak in akeys:
            vals = [res["tasks"][t]["families"]["deep"]["crc_split_eval"][sk]["alphas"][ak][field]
                    for t in ie_tasks
                    if res["tasks"][t]["families"]["deep"]["crc_split_eval"]["deep_u_specgum"]["alphas"][ak]["feasible_ie"]]
            out.append(float(np.mean(vals)))
        return out

    n_feas = [sum(res["tasks"][t]["families"]["deep"]["crc_split_eval"]["deep_u_specgum"]["alphas"][ak]["feasible_ie"] for t in ie_tasks) for ak in akeys]

    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W, 3.05), dpi=300)

    ax = axes[0]
    ax.plot([0.09, 0.26], [0.09, 0.26], color="#1E293B", ls="--", linewidth=1.1, label="Risk ceiling $L = \\alpha$", zorder=2)
    ax.fill_between([0.09, 0.26], [0.09, 0.26], [0.30, 0.30], color=C["T2_Q"], alpha=0.075, label="Violation ($L > \\alpha$)", zorder=1)
    mk_kw = dict(markeredgecolor="white", markeredgewidth=0.65)
    ax.plot(alphas, feas_stat("deep_u_specgum", "iid_loss"), "o--", color=C["kNN"], lw=1.55, markersize=5.0, label="SpecGUM + IID-CRC", zorder=4, **mk_kw)
    ax.plot(alphas, feas_stat("T2_Q", "ie_loss"), "^:", color=C["T2_Q"], lw=1.55, markersize=5.2, label="$T^2+Q$ + Split IE-CRC", zorder=4, **mk_kw)
    ax.plot(alphas, feas_stat("deep_total_uq", "ie_loss"), "D-.", color=C["ml"], lw=1.55, markersize=4.6, label="Deep UQ + Split IE-CRC", zorder=5, **mk_kw)
    ax.plot(alphas, feas_stat("deep_u_specgum", "ie_loss"), "s-", color=C["specgum"], lw=2.05, markersize=5.2, label="SpecGUM + Split IE-CRC", zorder=6, **mk_kw)
    ax.set_xlabel("Target OOT delivery risk ceiling $\\alpha$")
    ax.set_ylabel("Mean unseen-group OOT loss")
    panel_title(ax, "A", "Split-group IE-CRC loss (feasible tasks)")
    ax.set_xlim(0.09, 0.26); ax.set_ylim(-0.015, 0.285)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0",
              framealpha=0.96, fontsize=6.4, handlelength=1.45, labelspacing=0.22, borderpad=0.35)

    ax = axes[1]
    ax.xaxis.grid(False)
    xa = np.arange(len(alphas))
    wb = 0.245
    c_t2 = [v * 100 for v in feas_stat("T2_Q", "ie_cov")]
    c_ml = [v * 100 for v in feas_stat("deep_total_uq", "ie_cov")]
    c_sg = [v * 100 for v in feas_stat("deep_u_specgum", "ie_cov")]
    ax.bar(xa - wb, c_t2, wb, label="$T^2+Q$ + Split IE-CRC", color=C["T2_Q"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(xa, c_ml, wb, label="Deep UQ + Split IE-CRC", color=C["ml"], edgecolor="white", lw=0.5, alpha=0.93, zorder=3)
    ax.bar(xa + wb, c_sg, wb, label="SpecGUM + Split IE-CRC", color=C["specgum"], edgecolor="white", lw=0.5, alpha=0.96, zorder=3)
    for i, v in enumerate(c_sg):
        dx = 0.08 if i == 3 else 0.0
        ax.text(i + wb + dx, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C["specgum"], fontweight="bold")
    ax.text(3.0, c_ml[3] + 1.4, "$\\dagger$", ha="center", va="bottom", fontsize=8.0, color=C["ml"], fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([f"$\\alpha={a:.2f}$\n({nf}/5 feas.)" for a, nf in zip(alphas, n_feas)], fontsize=7.2)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Mean certified coverage (%)")
    panel_title(ax, "B", "Certified coverage yield (SpecGUM: 0/17 viol.)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.9, handlelength=1.1)

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig6")


def make_graphical_abstract(res):
    """
    Minimalist Swiss-editorial Graphical Abstract for Analytica Chimica Acta
    (exact 5:2 landscape ratio, 10.0 x 4.0 in @ 300 DPI = 3000 x 1200 px).
    """
    dt = np.load(os.path.join(DATA_DIR, "nir_tablet", "tablet_shootout.npz"), allow_pickle=True)
    wl_t = dt["wavelengths"].astype(np.float64)
    x1 = dt["X1_con"][4].astype(np.float64)
    x2 = dt["X2_con"][4].astype(np.float64)

    fig = plt.figure(figsize=(10.0, 4.0), dpi=300, facecolor="white")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.axis("off")
    ax_bg.set_xlim(0, 100); ax_bg.set_ylim(0, 40)

    # Refined minimalist top header (thin accent stripe + crisp dark title, no clunky heavy dark banner!)
    ax_bg.add_patch(Rectangle((1.0, 38.8), 98.0, 0.65, facecolor=C["navy"], edgecolor="none"))
    ax_bg.text(1.2, 37.3,
               "SpecGUM + Left-Continuous IE-CRC",
               ha="left", va="center", fontsize=12.2, fontweight="bold", color=C["ink"])
    ax_bg.text(98.8, 37.3,
               "Two-Tier Label-Free Cross-Instrument Spectroscopic Auditing & Risk Control",
               ha="right", va="center", fontsize=9.2, color=C["muted"])
    ax_bg.plot([1.0, 99.0], [35.3, 35.3], color=C["rule"], lw=0.8)

    # Three crisp white editorial panels with thin top accent bars
    col_specs = [
        (1.0, 1.2, 30.2, 32.8, "01", "Unseen-Spectrometer Shift", C["T2_Q"]),
        (33.4, 1.2, 33.8, 32.8, "02", "Two-Tier Audit & IE-CRC", C["specgum"]),
        (69.4, 1.2, 29.6, 32.8, "03", "Locked 40-Cell Blind Proof", C["u_phys"]),
    ]
    for x, y, w, h, num, hdr, acc in col_specs:
        ax_bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.55",
                                       facecolor="#FCFDFE", edgecolor="#CBD5E1", lw=0.85, zorder=1))
        ax_bg.add_patch(Rectangle((x + 0.35, y + h - 0.65), w - 0.70, 0.70,
                                  facecolor=acc, edgecolor="none", zorder=2))
        ax_bg.text(x + 1.3, y + h - 2.25, num, ha="left", va="center",
                   fontsize=8.6, fontweight="bold", color=acc, zorder=3)
        ax_bg.text(x + 4.0, y + h - 2.25, hdr, ha="left", va="center",
                   fontsize=8.8, fontweight="bold", color=C["ink"], zorder=3)
        ax_bg.plot([x + 1.1, x + w - 1.1], [y + h - 4.0, y + h - 4.0], color="#E2E8F0", lw=0.65, zorder=2)

    for x0, x1_a in [(31.4, 33.1), (67.4, 69.1)]:
        ax_bg.annotate("", xy=(x1_a, 17.5), xytext=(x0, 17.5),
                       arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.4, mutation_scale=11), zorder=5)

    # --- Column 1: Clean mini-spectrum + mini visual interval strip ---
    ax1 = fig.add_axes([0.056, 0.37, 0.238, 0.37])
    ax1.xaxis.grid(False)
    for (lo, hi, blbl), sh in zip([(600, 922, "B1"), (924, 1248, "B2"), (1250, 1572, "B3"), (1574, 1898, "B4")],
                                  [C["tint_a"], C["tint_b"], C["tint_a"], C["tint_warn"]]):
        ax1.axvspan(lo, hi, color=sh, zorder=0)
        if lo > 600:
            ax1.axvline(lo, color=C["rule"], lw=0.55, ls=":", zorder=1)
        ax1.text(0.5 * (lo + hi), 6.45, blbl, ha="center", va="top", fontsize=6.7,
                 color=C["T2_Q"] if blbl == "B4" else C["muted"], fontweight="bold")
    ax1.plot(wl_t, x1, color=C["navy"], lw=1.30, label="Source Spec.")
    ax1.plot(wl_t, x2, color=C["T2_Q"], lw=1.20, ls="--", label="Unseen Spec.")
    ax1.set_xlim(600, 1898); ax1.set_ylim(0, 6.75); ax1.set_yticks([0, 3, 6])
    ax1.set_xlabel("Wavelength (nm)", fontsize=7.2, labelpad=1.8)
    ax1.set_ylabel("Absorbance", fontsize=7.2, labelpad=2.0)
    ax1.tick_params(labelsize=6.6)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=6.4, frameon=False, handlelength=1.2)

    # Clean bottom summary strip in Col 1
    ax_bg.add_patch(FancyBboxPatch((2.1, 2.3), 28.0, 7.2, boxstyle="round,pad=0.10,rounding_size=0.4",
                                   facecolor="white", edgecolor="#E2E8F0", lw=0.75, zorder=3))
    ax_bg.add_patch(Rectangle((2.1, 2.3), 0.55, 7.2, facecolor=C["T2_Q"], edgecolor="none", zorder=4))
    ax_bg.text(3.6, 5.9,
               "Across benchmarks, full-spectrum models fail\n"
               "silently: native $2\\sigma$ PICP falls to $25.9\\%$–$63.5\\%$\n"
               "and ranking inverts (Corn NIR, $\\rho = -0.64$).",
               ha="left", va="center", fontsize=7.0, color="#334155", linespacing=1.32, zorder=4)

    # --- Column 2: Minimalist left-accent Two-Tier architecture steps ---
    steps = [
        (22.4, "Tier 1 · Redundancy Gate", "Verify $\\geq 2$ bands with $R^2_{v,\\mathrm{OOG}} \\geq 0.15$ (10/10 exact)", C["u_phys"]),
        (15.4, "Tier 1 · Internal Audit & Consensus", "$u_{\\mathrm{band}}^2 = V_w + \\Delta_{\\mathrm{coup}}^2$ (Lemma 1)  |  Weighted median $\\tilde{f}_w$", C["navy"]),
        (8.4,  "Tier 1 · GUM Budget & 4-Regime Triage", "$u_{\\mathrm{SpecGUM}} = (u_{\\mathrm{stat}}^2 + \\frac{1}{2}[u_{\\mathrm{band}}^2 + u_{\\mathrm{rep}}^2])^{1/2}$ | Fault playbook", C["specgum"]),
        (1.9,  "Tier 2 · Exact $O(N\\,\\log N)$ Split-Group IE-CRC", "Finite-sample risk cutoff $\\hat{\\lambda}_{\\mathrm{IE}}(\\alpha)$ ($M_{\\mathrm{cal}} \\geq 1/\\alpha - 1$)", C["T2_Q"]),
    ]
    for yy, stitle, sbody, sacc in steps:
        ax_bg.add_patch(FancyBboxPatch((34.7, yy), 31.2, 5.3, boxstyle="round,pad=0.08,rounding_size=0.4",
                                       facecolor="white", edgecolor="#E2E8F0", lw=0.75, zorder=3))
        ax_bg.add_patch(Rectangle((34.7, yy), 0.65, 5.3, facecolor=sacc, edgecolor="none", zorder=4))
        ax_bg.text(36.4, yy + 3.85, stitle, ha="left", va="center", fontsize=7.6, fontweight="bold", color=sacc, zorder=4)
        ax_bg.text(36.4, yy + 1.55, sbody, ha="left", va="center", fontsize=6.9, color="#334155", zorder=4)
    for y_top, y_bot in [(22.2, 20.9), (15.2, 13.9), (8.2, 7.4)]:
        ax_bg.annotate("", xy=(50.3, y_bot), xytext=(50.3, y_top),
                       arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.0, mutation_scale=7.5), zorder=5)

    # --- Column 3: Clean minimalist 2x2 KPI tiles + sleek breach bar ---
    kpis = [
        (70.7, 21.8, 13.0, 6.7, "31 / 40", "Joint NLL & Winkler\nWins vs. Native UQ", C["specgum"]),
        (84.7, 21.8, 13.0, 6.7, "\u221223% to \u221228%", "Nonlinear Tablet NIR\nMAE Cut (No Standards)", C["u_phys"]),
        (70.7, 13.9, 13.0, 6.7, "10 / 10", "Redundancy Gate\n(Flags $a_{\\mathrm{CDOM}}$ Ctrl)", C["navy"]),
        (84.7, 13.9, 13.0, 6.7, "37/68 \u2192 1/68", "Feasible Risk Breaches\n(Split-Group IE-CRC)", C["T2_Q"]),
    ]
    for kx, ky, kw, kh, kval, klbl, kcol in kpis:
        ax_bg.add_patch(FancyBboxPatch((kx, ky), kw, kh, boxstyle="round,pad=0.06,rounding_size=0.4",
                                       facecolor="white", edgecolor="#E2E8F0", lw=0.75, zorder=3))
        ax_bg.add_patch(Rectangle((kx + 0.25, ky + kh - 0.45), kw - 0.50, 0.45,
                                  facecolor=kcol, edgecolor="none", zorder=4))
        ax_bg.text(kx + kw / 2, ky + 4.45, kval, ha="center", va="center",
                   fontsize=10.0, fontweight="bold", color=kcol, zorder=4)
        ax_bg.text(kx + kw / 2, ky + 1.65, klbl, ha="center", va="center",
                   fontsize=6.6, color="#475569", linespacing=1.18, zorder=4)

    ax3 = fig.add_axes([0.756, 0.122, 0.214, 0.175])
    ax3.set_facecolor("#FCFDFE")
    ax3.yaxis.grid(False)
    ax3.barh([1, 0], [37, 1], height=0.54, color=[C["kNN"], C["specgum"]], edgecolor="white", lw=0.6, zorder=3)
    ax3.set_yticks([1, 0])
    ax3.set_yticklabels(["IID-CRC", "IE-CRC"], fontsize=7.1, fontweight="bold")
    ax3.set_xlim(0, 49)
    ax3.set_xlabel("Feasible ceiling breaches (out of 68)", fontsize=6.8, labelpad=2.0)
    ax3.tick_params(axis="x", labelsize=6.6)
    ax3.text(38.0, 1, "37/68", va="center", ha="left", fontsize=7.0, fontweight="bold", color="#8C5912")
    ax3.text(2.3, 0, "1/68 (0/17 Deep)", va="center", ha="left", fontsize=7.0, fontweight="bold", color=C["specgum"])

    save_fig(fig, "graphical_abstract", tight=False)


def main():
    res = json.load(open(os.path.join(OUT_DIR, "confirmation_results.json")))
    sealed = np.load(os.path.join(OUT_DIR, "sealed_predictions.npz"), allow_pickle=True)
    tasks_map = {tk["name"]: tk for tk in load_tasks(include_confirm_y=True)}
    make_fig1(sealed)
    make_fig2(res)
    make_fig3(res)
    make_fig4(sealed, tasks_map)
    make_fig5(res)
    make_fig6(res)
    make_graphical_abstract(res)
    print(f"Generated publication figures and 5:2 graphical abstract in {FIG_DIR}")


if __name__ == "__main__":
    main()
