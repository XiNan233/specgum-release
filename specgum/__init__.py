"""SpecGUM: Internal Spectral Consistency Auditing and Left-Continuous IE-CRC."""
from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PLS1Clean",
    "RidgeClean",
    "SpectralResMLP",
    "bh_fdr_adjust",
    "calibrate_crc_exact_left_continuous",
    "compute_pls_knn_clean",
    "compute_specgum",
    "emsc_transform",
    "feat_band_clean",
    "feat_mag_clean",
    "fit_predict_deep",
    "fit_xgb_hist",
    "make_group_folds",
    "modpoly_baseline",
    "paired_group_inference",
    "pred_xgb",
    "preprocess_raw_modality",
    "select_pls_ncomp_cv",
    "select_ridge_alpha_cv",
    "selective_metrics",
    "uncertainty_calibration_metrics",
    "weighted_median_rows",
]


def __getattr__(name: str):
    if name in __all__ and name != "__version__":
        from specgum import core
        return getattr(core, name)
    raise AttributeError(f"module 'specgum' has no attribute {name!r}")
