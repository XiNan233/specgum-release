# SpecGUM: Internal Spectral Consistency Auditing and Left-Continuous Conformal Risk Control

Reference implementation and reproducibility package for:

> **Internal Spectral Consistency Auditing and Left-Continuous Conformal Risk Control for Label-Free Cross-Instrument Spectroscopy**  
> *(Submitted to Analytica Chimica Acta)*

## Overview

SpecGUM is a two-tier label-free chemometric framework for transferring multivariate spectroscopic calibrations to unseen spectrometers, laboratories, or campaigns without paired calibration-transfer standards:

- **Tier 1 (Single-spectrum audit, consensus, and fault triage; works on $K \ge 2$ instruments):**
  - Pre-deployment **Spectral Redundancy Gate** checking out-of-group sub-band predictability ($R^2_{v,\mathrm{OOG}} \ge 0.15$ on at least two disjoint bands).
  - Exact Pythagorean decomposition of band disagreement ($u_{\mathrm{band}}^2 = V_w + \Delta_{\mathrm{coup}}^2$) paired with representation disagreement ($u_{\mathrm{rep}}$) and predictive uncertainty ($u_{\mathrm{stat}}$) in shared measurand units.
  - Robust weighted-median local-band consensus ($\tilde{f}_w$) protecting against localized optical saturation and detector-edge artifacts.
- **Tier 2 (Network-level acceptance certification; requires $M_{\mathrm{cal}} \ge 1/\alpha - 1$ exchangeable calibration groups):**
  - Exact $O(N\log N)$ left-continuous split-group **Instrument-Exchangeable Conformal Risk Control (IE-CRC)** under strict-inequality delivery $\mathbb{I}[s(x) < \lambda]$.

## Installation

Python 3.10+ is required (tested with Python 3.12, NumPy 2.2, SciPy 1.13, XGBoost 3.2, PyTorch 2.5, and Matplotlib 3.10).

```bash
pip install -r requirements.txt
pip install -e .
```

Run the self-contained unit tests and release integrity check immediately (no external data download required):

```bash
python verify_release.py
python scripts/summarize_results.py
```

## Public Benchmark Data

All experiments use four publicly available, peer-reviewed spectroscopic archives. Because third-party archives carry their own licenses and sizes, raw spectra are not redistributed inside this repository; download the original files into `data/raw/` (or set `SPECGUM_RAW_DIR`):

| Archive | Expected file(s) in `data/raw/` | Source |
| :--- | :--- | :--- |
| **GLORIA** (aquatic hyperspectral $R_{rs}$) | `GLORIA-2022.zip` | Lehmann et al., *Scientific Data* 10 (2023) 100, DOI: [10.1038/s41597-023-01973-y](https://doi.org/10.1038/s41597-023-01973-y) |
| **Raman4Clinics SERS** (15 European labs) | `ILSdata.csv` | Fornasaro et al., *Analytical Chemistry* 92(5) (2020) 4053–4064, Zenodo record `3572359` |
| **OSSL v1.2** (continental soil Vis-NIR) | `ossl_soilsite_L0_v1.2.csv.gz`, `ossl_soillab_L1_v1.2.csv.gz`, `ossl_visnir_L0_v1.2.csv.gz` | Safanelli et al., *PLOS ONE* 20(1) (2025) e0296545, DOI: [10.1371/journal.pone.0296545](https://doi.org/10.1371/journal.pone.0296545) |
| **Eigenvector NIR Archive** (IDRC 2002 Tablet & Cargill Corn) | `nir_shootout_2002.mat.zip`, `corn.mat.zip` | [Eigenvector Research Data Sets](https://eigenvector.com/resources/data-sets/) |

Deterministic split manifests (with SHA-256 hashes of every source file and split assignment) are archived in `manifests/`.

## Full Reproduction Pipeline

### 1. Curate deterministic DEV / BLIND_CONFIRMATION splits
```bash
python scripts/prepare_gloria.py
python scripts/prepare_sers.py
python scripts/prepare_ossl_visnir.py
python scripts/prepare_pure_hardware_nir.py
```

### 2. Development-set ablations (strictly DEV-only)
```bash
python scripts/run_dev_ablations.py
```

### 3. Two-stage SHA-256-sealed blind confirmation
```bash
# Stage 1: Fit models and freeze predictions/thresholds without loading test targets
python scripts/run_blind_confirmation.py --stage predict

# Stage 2: Verify SHA-256 seal and score all 10 blind tasks x 4 model families
python scripts/run_blind_confirmation.py --stage score
```

### 4. Independent verification, bootstrap CIs, oracle-scale diagnostic, and figures
```bash
# Independent 1,888-check metric recomputation from sealed_predictions.npz
python scripts/audit_independent.py

# 68-feasible-cell IE-CRC breakdown, PCA k-NN, and 2,000-draw cluster-bootstrap CIs
python scripts/compute_proper_scoring_cis.py

# Exploratory post-unblinding scale-vs-shape NLL check
python scripts/compute_oracle_scale_nll.py

# Print aggregate tables and regenerate Figures 1-6 + 5:2 Graphical Abstract
python scripts/summarize_results.py
python scripts/plot_figures.py
```

Custom directory overrides are supported via environment variables (`SPECGUM_RAW_DIR`, `SPECGUM_DATA_DIR`, `SPECGUM_RESULTS_DIR`, `SPECGUM_FIGURES_DIR`).

## Minimal API Example

```python
import numpy as np
from specgum import calibrate_crc_exact_left_continuous, compute_specgum

# Combine full-spectrum prediction, V=4 band predictions, complementary views, and u_stat
out = compute_specgum(
    y_full=y_full,
    view_preds=view_preds,    # shape (N, V)
    y_shape=y_shape,
    y_mag=y_mag,
    w_v=band_weights,         # shape (V,), summing to 1
    u_stat=u_stat,
)
u_specgum = out["u_specgum"]  # total 1-sigma uncertainty in target units
y_med = out["y_med_w"]        # robust weighted-median consensus

# Exact O(N log N) left-continuous split-group IE-CRC thresholds on calibration groups (|g| >= 5)
th = calibrate_crc_exact_left_continuous(
    score_cal=cal_scores,
    oot_cal=cal_oot_indicators,
    groups_cal=cal_group_ids,
    alphas=(0.10, 0.15, 0.20, 0.25),
)
lam_ie = th["ie"]["0.15"]          # strict acceptance rule: accept iff score < lam_ie
is_feasible = th["feasible_ie"]["0.15"]
```

## Repository Structure

```text
specgum-release/
├── specgum/
│   ├── __init__.py                  # Public API exports
│   ├── core.py                      # Preprocessing, CV-PLS, CV-Ridge, XGBoost, Deep ResMLP, SpecGUM, IE-CRC
│   └── paths.py                     # Portable repository and environment path resolution
├── scripts/
│   ├── prepare_gloria.py            # GLORIA aquatic R_rs curation
│   ├── prepare_sers.py              # Raman4Clinics SERS curation
│   ├── prepare_ossl_visnir.py       # OSSL v1.2 soil Vis-NIR curation
│   ├── prepare_pure_hardware_nir.py # IDRC 2002 Tablet & Cargill Corn NIR curation
│   ├── run_dev_ablations.py         # DEV-only band, compute, and EMSC ablations
│   ├── run_blind_confirmation.py    # Two-stage SHA-256-sealed blind evaluation
│   ├── audit_independent.py         # Independent 1,888-check metric recomputation
│   ├── compute_proper_scoring_cis.py# Paired bootstrap CIs and 68-cell IE-CRC breakdown
│   ├── compute_oracle_scale_nll.py  # Post-unblinding scale-vs-shape NLL diagnostic
│   ├── summarize_results.py         # Aggregate scorecard printer
│   └── plot_figures.py              # Figures 1-6 and 5:2 Graphical Abstract generator
├── manifests/                       # Frozen SHA-256 dataset split manifests (5 archives)
├── results/                         # Published JSON outputs and audit receipts
├── tests/                           # Unit tests for Lemma 1, Eq. 8, Theorem 1, and results integrity
├── verify_release.py                # SHA-256 manifest verifier and test runner
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE).
