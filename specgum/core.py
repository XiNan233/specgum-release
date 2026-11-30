"""
Core chemometric, uncertainty quantification, and conformal risk control
primitives for SpecGUM and exact O(N log N) left-continuous split-group IE-CRC.
"""
import numpy as np
from scipy.signal import savgol_filter
import torch
import torch.nn as nn
import xgboost as xgb


# ---------------------------------------------------------------------------
# 1. Domain-Standard Clean Spectral Preprocessing
# ---------------------------------------------------------------------------
def modpoly_baseline(X, deg=4, n_iter=12):
    """Iterative modified polynomial (ModPoly) lower-envelope baseline removal for Raman/SERS."""
    N, P = X.shape
    t = np.linspace(-1.0, 1.0, P)
    V = np.vander(t, deg + 1)
    pinv_V = np.linalg.pinv(V)
    out = np.empty_like(X, dtype=np.float64)
    for i in range(N):
        y = X[i].astype(np.float64)
        cur = y.copy()
        for _ in range(n_iter):
            fit = V @ (pinv_V @ cur)
            cur = np.minimum(cur, fit)
        out[i] = y - (V @ (pinv_V @ cur))
    return out


def emsc_transform(X_tr, X_te, deg=2):
    """Extended Multiplicative Signal Correction (EMSC) fitted strictly on X_tr mean spectrum."""
    ref = np.mean(X_tr, axis=0)
    P = X_tr.shape[1]
    t = np.linspace(-1.0, 1.0, P)
    cols = [ref, np.ones(P)] + [t ** d for d in range(1, deg + 1)]
    M = np.column_stack(cols)
    pinv_M = np.linalg.pinv(M)

    def apply(X):
        B = (pinv_M @ X.T).T
        b_scale = np.where(np.abs(B[:, 0]) < 1e-4, 1.0, B[:, 0])
        poly = B[:, 1:] @ M[:, 1:].T
        return (X - poly) / b_scale[:, None]

    return apply(X_tr), apply(X_te)


def preprocess_raw_modality(X, modality):
    """Convert raw archive spectra into clean physical units prior to band slicing."""
    X = X.astype(np.float64)
    if modality == "ossl":
        # Beer-Lambert pseudo-absorbance A = log10(1 / R)
        return np.log10(1.0 / np.clip(X, 1e-4, 10.0))
    elif modality == "sers":
        # Iterative ModPoly fluorescence baseline removal
        return modpoly_baseline(X, deg=4, n_iter=12)
    else:
        return X


def feat_band_clean(X_band, step=1, sg_win=7, include_amp_stats=False):
    """Within-band SNV + physically scaled SG1 derivative (+ optional optical albedo stats for Rrs)."""
    N, P = X_band.shape
    mu = np.mean(X_band, axis=1, keepdims=True)
    sd = np.std(X_band, axis=1, keepdims=True) + 1e-8
    snv = (X_band - mu) / sd

    w = min(sg_win, P if P % 2 == 1 else P - 1)
    if w >= 5:
        sg1 = savgol_filter(snv, window_length=w, polyorder=2, deriv=1, axis=1)
    else:
        sg1 = np.gradient(snv, axis=1)
    sg1 = sg1 / (np.std(sg1, axis=1, keepdims=True) + 1e-8)

    feats = [snv[:, ::step], sg1[:, ::step]]
    if include_amp_stats:
        pos_mean = np.log10(np.maximum(np.mean(np.maximum(X_band, 0.0), axis=1), 1e-6))[:, None]
        pos_max = np.log10(np.maximum(np.max(X_band, axis=1), 1e-6))[:, None]
        q10 = np.log10(np.maximum(np.percentile(np.maximum(X_band, 0.0), 10, axis=1), 1e-6))[:, None]
        feats.append(np.hstack([pos_mean, pos_max, q10]))
    return np.hstack(feats).astype(np.float64)


def feat_mag_clean(X_raw, step=2, modality="gloria"):
    """Complementary un-SNV-normalized amplitude/absorbance representation."""
    Xs = X_raw[:, ::step]
    if modality == "gloria":
        return np.log10(np.maximum(Xs, 1e-5)).astype(np.float64)
    return np.clip(Xs, -10.0, 1e6).astype(np.float64)


def make_group_folds(groups, K=4):
    uniq = sorted(set(groups))
    K = min(K, max(2, len(uniq)))
    sizes = sorted([(int(np.sum(groups == g)), g) for g in uniq], reverse=True)
    fold_sz = [0] * K
    g2f = {}
    for sz, g in sizes:
        f = int(np.argmin(fold_sz))
        g2f[g] = f
        fold_sz[f] += sz
    return np.array([g2f[g] for g in groups], dtype=int)


# ---------------------------------------------------------------------------
# 2. Parsimonious Mean-Centered Chemometric Models (PLS1 + Ridge)
# ---------------------------------------------------------------------------
class PLS1Clean:
    """
    Mean-centered (isotropically scaled) NIPALS PLS1 with Hotelling T2, Q-residual (SPE),
    leverage h(x), and predictive SE. Avoids column-wise autoscaling on continuous spectra
    so low-variance noisy edge channels are not amplified.
    """
    def __init__(self, n_components=10):
        self.A = int(n_components)

    def fit(self, X, y):
        N, P = X.shape
        self.A = max(1, min(self.A, N - 2, P))
        self.xm = X.mean(axis=0)
        Xc = X - self.xm
        self.s_global = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
        Xs = Xc / self.s_global
        self.ym = float(y.mean())
        yc = y - self.ym

        T = np.zeros((N, self.A))
        Pmat = np.zeros((P, self.A))
        W = np.zeros((P, self.A))
        q = np.zeros(self.A)
        E = Xs.copy()
        f = yc.copy()
        for a in range(self.A):
            w = E.T @ f
            nw = np.linalg.norm(w)
            if nw < 1e-12:
                self.A = max(1, a)
                T, Pmat, W, q = T[:, :self.A], Pmat[:, :self.A], W[:, :self.A], q[:self.A]
                break
            w /= nw
            t = E @ w
            tt = float(t @ t) + 1e-12
            p = (E.T @ t) / tt
            qa = float(f @ t) / tt
            E -= np.outer(t, p)
            f -= qa * t
            T[:, a], Pmat[:, a], W[:, a], q[a] = t, p, w, qa

        self.W, self.Pmat, self.q = W, Pmat, q
        self.R = W @ np.linalg.pinv(Pmat.T @ W)
        self.beta = self.R @ q
        self.t_var = np.var(T, axis=0) + 1e-10
        self.TtT_inv = np.linalg.pinv(T.T @ T + 1e-6 * np.eye(self.A))

        T_tr = Xs @ self.R
        E_tr = Xs - T_tr @ self.Pmat.T
        t2_tr = np.sum((T_tr ** 2) / self.t_var[None, :], axis=1)
        q_tr = np.sum(E_tr ** 2, axis=1)
        self.t2_lim = float(np.percentile(t2_tr, 95)) + 1e-8
        self.q_lim = float(np.percentile(q_tr, 95)) + 1e-8
        yhat_tr = self.ym + Xs @ self.beta
        dof = max(1, N - self.A - 1)
        self.sigma_res2 = float(np.sum((y - yhat_tr) ** 2) / dof)
        return self

    def predict_and_diagnostics(self, X):
        Xs = (X - self.xm) / self.s_global
        T = Xs @ self.R
        E = Xs - T @ self.Pmat.T
        yhat = self.ym + Xs @ self.beta
        t2 = np.sum((T ** 2) / self.t_var[None, :], axis=1)
        qr = np.sum(E ** 2, axis=1)
        t2q = t2 / self.t2_lim + qr / self.q_lim
        lev = np.maximum(np.sum((T @ self.TtT_inv) * T, axis=1), 0.0)
        pred_se = np.sqrt(self.sigma_res2 * (1.0 + lev))
        return {"yhat": yhat, "t2": t2, "q": qr, "t2q": t2q, "leverage": lev, "pred_se": pred_se}


def select_pls_ncomp_cv(X, y, groups, candidates=(2, 3, 4, 6, 8, 10, 12)):
    """
    Parsimonious group-CV latent-variable selector:
      - Enforces chemometric cap A <= min(max(candidates), 12, floor(N_min_train / 4), P)
      - Applies the standard 1-SE parsimony rule (Martens-Naes / Hastie-Tibshirani)
        to prevent small-N overfitting (e.g., Cargill Corn N=48).
    """
    folds = make_group_folds(groups, K=min(4, max(2, len(set(groups)))))
    uniq_f = sorted(set(folds))
    min_tr = min(int(np.sum(folds != f)) for f in uniq_f)
    max_a = max(2, min(max(candidates), 12, min_tr // 4, X.shape[1]))
    valid_c = [a for a in candidates if a <= max_a]
    if not valid_c:
        return min(2, X.shape[1])
    oof = {a: np.zeros(len(y)) for a in valid_c}
    for f in uniq_f:
        te = (folds == f); tr = ~te
        pls = PLS1Clean(max_a).fit(X[tr], y[tr])
        Xs = (X[te] - pls.xm) / pls.s_global
        for a in valid_c:
            a_eff = min(a, pls.A)
            Ra = pls.W[:, :a_eff] @ np.linalg.pinv(pls.Pmat[:, :a_eff].T @ pls.W[:, :a_eff])
            oof[a][te] = pls.ym + Xs @ (Ra @ pls.q[:a_eff])
    sq_errs = {a: (oof[a] - y) ** 2 for a in valid_c}
    mses = {a: float(np.mean(sq_errs[a])) for a in valid_c}
    best_a = min(valid_c, key=lambda a: mses[a])
    se_best = float(np.std(sq_errs[best_a])) / np.sqrt(len(y))
    thresh = mses[best_a] + se_best
    for a in sorted(valid_c):
        if mses[a] <= thresh:
            return int(a)
    return int(best_a)


def compute_pls_knn_clean(Xf_tr, y_tr, g_tr, Xf_te, n_comp=None):
    """Parsimonious mean-centered PLS1 T2+Q + mean-centered 15-PC 5-NN distance."""
    if n_comp is None:
        n_comp = select_pls_ncomp_cv(Xf_tr, y_tr, g_tr)
    pls = PLS1Clean(n_comp).fit(Xf_tr, y_tr)
    po = pls.predict_and_diagnostics(Xf_te)

    xm = Xf_tr.mean(axis=0)
    Xc_tr = Xf_tr - xm
    s_g = float(np.sqrt(np.mean(Xc_tr ** 2))) + 1e-8
    Ztr_s = Xc_tr / s_g; Zte_s = (Xf_te - xm) / s_g
    _, _, Vt = np.linalg.svd(Ztr_s, full_matrices=False)
    Vp = Vt[:min(15, Vt.shape[0])].T
    Ztr_p = Ztr_s @ Vp; Zte_p = Zte_s @ Vp
    ztr2 = np.sum(Ztr_p ** 2, axis=1)
    kn = np.empty(len(Zte_p))
    for i in range(0, len(Zte_p), 256):
        zb = Zte_p[i:i + 256]
        d2 = np.maximum(np.sum(zb ** 2, axis=1)[:, None] + ztr2[None, :] - 2.0 * (zb @ Ztr_p.T), 0.0)
        k_use = min(5, d2.shape[1])
        kn[i:i + 256] = np.sqrt(np.mean(np.partition(d2, k_use - 1, axis=1)[:, :k_use], axis=1))
    return po, kn, n_comp


class RidgeClean:
    """
    Mean-centered (isotropically scaled) CV-tuned Ridge with proper predictive SE
    sqrt(sigma_res^2 * (1 + h(x)) + boot_var) + Group Jackknife (LOIO).
    """
    def __init__(self, alpha=50.0, compute_uq=True, n_boot=25):
        self.alpha = float(alpha)
        self.compute_uq = compute_uq
        self.n_boot = n_boot

    def fit(self, X, y, groups=None):
        N, P = X.shape
        self.xm = X.mean(axis=0)
        Xc = X - self.xm
        self.s_global = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
        Xs = Xc / self.s_global
        self.ym = float(y.mean())
        yc = y - self.ym
        A = Xs.T @ Xs + self.alpha * np.eye(P)
        self.A_inv = np.linalg.inv(A)
        self.w = self.A_inv @ (Xs.T @ yc)

        if self.compute_uq:
            yhat_tr = self.ym + Xs @ self.w
            eff_df = float(np.sum(np.diag((Xs.T @ Xs) @ self.A_inv)))
            dof = max(1.0, N - eff_df - 1.0)
            self.sigma_res2 = float(np.sum((y - yhat_tr) ** 2) / dof)

            rng = np.random.RandomState(42)
            self.w_boot = np.empty((self.n_boot, P))
            self.b_boot = np.empty(self.n_boot)
            for b in range(self.n_boot):
                idx = rng.randint(0, N, size=N)
                Xb = Xs[idx]; yb = y[idx]
                ym_b = float(yb.mean())
                self.w_boot[b] = np.linalg.solve(Xb.T @ Xb + self.alpha * np.eye(P), Xb.T @ (yb - ym_b))
                self.b_boot[b] = ym_b

            self.w_loio = None
            if groups is not None and len(set(groups)) >= 2:
                folds = make_group_folds(groups, K=min(10, len(set(groups))))
                uniq_f = sorted(set(folds))
                w_l, b_l = [], []
                for f in uniq_f:
                    m = (folds != f)
                    Xm = Xs[m]; ym = y[m]
                    ymean = float(ym.mean())
                    w_l.append(np.linalg.solve(Xm.T @ Xm + self.alpha * np.eye(P), Xm.T @ (ym - ymean)))
                    b_l.append(ymean)
                self.w_loio = np.array(w_l)
                self.b_loio = np.array(b_l)
        return self

    def predict(self, X):
        Xs = (X - self.xm) / self.s_global
        return self.ym + Xs @ self.w

    def predict_and_scores(self, X):
        Xs = (X - self.xm) / self.s_global
        yhat = self.ym + Xs @ self.w
        if not self.compute_uq:
            return {"yhat": yhat}
        lev = np.maximum(np.sum((Xs @ self.A_inv) * Xs, axis=1), 0.0)
        yb = self.b_boot[:, None] + self.w_boot @ Xs.T
        boot_std = np.std(yb, axis=0)
        pred_se = np.sqrt(self.sigma_res2 * (1.0 + lev) + boot_std ** 2)
        if self.w_loio is not None:
            yl = self.b_loio[:, None] + self.w_loio @ Xs.T
            loio_std = np.std(yl, axis=0)
        else:
            loio_std = boot_std.copy()
        return {"yhat": yhat, "leverage": lev, "boot_std": boot_std, "pred_se": pred_se, "loio_std": loio_std}


def select_ridge_alpha_cv(X, y, groups, candidates=(0.01, 0.1, 1.0, 10.0, 50.0, 200.0, 1000.0)):
    folds = make_group_folds(groups, K=min(4, max(2, len(set(groups)))))
    uniq_f = sorted(set(folds))
    oof = {al: np.zeros(len(y)) for al in candidates}
    for f in uniq_f:
        te = (folds == f); tr = ~te
        xm = X[tr].mean(axis=0)
        Xc_tr = X[tr] - xm
        s_g = float(np.sqrt(np.mean(Xc_tr ** 2))) + 1e-8
        ym = float(y[tr].mean())
        Xtr_s = Xc_tr / s_g; Xte_s = (X[te] - xm) / s_g
        U, sv, Vt = np.linalg.svd(Xtr_s, full_matrices=False)
        Uty = U.T @ (y[tr] - ym)
        Xte_V = Xte_s @ Vt.T
        for al in candidates:
            coef = (sv / (sv ** 2 + al)) * Uty
            oof[al][te] = ym + Xte_V @ coef
    best_al = min(candidates, key=lambda al: float(np.mean((oof[al] - y) ** 2)))
    return float(best_al)


# ---------------------------------------------------------------------------
# 3. XGBoost (CPU hist) & PyTorch Heteroscedastic SpectralResMLP
# ---------------------------------------------------------------------------
def fit_xgb_hist(X_tr, y_tr, seed=42, objective="reg:squarederror", quantile_alpha=None, n_rounds=120):
    params = {
        "objective": objective, "max_depth": 5, "eta": 0.06,
        "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 5.0,
        "tree_method": "hist", "device": "cpu", "nthread": 8, "seed": seed, "verbosity": 0,
    }
    if quantile_alpha is not None:
        params["quantile_alpha"] = quantile_alpha
    dtr = xgb.DMatrix(X_tr.astype(np.float32), label=y_tr.astype(np.float32))
    return xgb.train(params, dtr, num_boost_round=n_rounds)


def pred_xgb(bst, X_te):
    return bst.predict(xgb.DMatrix(X_te.astype(np.float32))).astype(np.float64)


class SpectralResMLP(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head_mu = nn.Linear(hidden, 1)
        self.head_logvar = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        mu = self.head_mu(h).squeeze(-1)
        lv = torch.clamp(self.head_logvar(h).squeeze(-1), -6.0, 3.0)
        return mu, lv


def fit_predict_deep(X_tr, y_tr, X_te, seed=42, epochs=40, heteroscedastic=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    xm = X_tr.mean(axis=0); xs = X_tr.std(axis=0) + 1e-8
    ym = float(y_tr.mean()); ys = float(y_tr.std()) + 1e-8
    Xt = torch.tensor(np.clip((X_tr - xm) / xs, -8.0, 8.0), dtype=torch.float32, device=device)
    yt = torch.tensor((y_tr - ym) / ys, dtype=torch.float32, device=device)
    Xe = torch.tensor(np.clip((X_te - xm) / xs, -8.0, 8.0), dtype=torch.float32, device=device)

    model = SpectralResMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(X_tr)
    bs = min(2048, max(512, N // 2))

    model.train()
    for _ in range(epochs):
        if N <= bs:
            mu, lv = model(Xt)
            if heteroscedastic:
                var = torch.exp(lv)
                loss = torch.mean((var.detach() ** 0.5) * (0.5 * lv + 0.5 * ((yt - mu) ** 2) / var))
            else:
                loss = torch.mean((yt - mu) ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        else:
            perm = torch.randperm(N, device=device)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                mu, lv = model(Xt[idx])
                if heteroscedastic:
                    var = torch.exp(lv)
                    loss = torch.mean((var.detach() ** 0.5) * (0.5 * lv + 0.5 * ((yt[idx] - mu) ** 2) / var))
                else:
                    loss = torch.mean((yt[idx] - mu) ** 2)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        mu_e, lv_e = model(Xe)
        mu_np = mu_e.cpu().numpy().astype(np.float64) * ys + ym
        if heteroscedastic:
            sig_np = np.exp(0.5 * lv_e.cpu().numpy().astype(np.float64)) * ys
            return mu_np, sig_np
        return mu_np


# ---------------------------------------------------------------------------
# 4. Exact SpecGUM Decomposition, Weighted Median Consensus, & Exact O(N log N) IE-CRC
# ---------------------------------------------------------------------------
def weighted_median_rows(values, weights):
    """BIPM/CIPM robust weighted median across columns (V bands) for each row (N samples)."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum > 0.0:
        w = w / w_sum
    else:
        w = np.full_like(w, 1.0 / max(len(w), 1), dtype=np.float64)
    N, V = values.shape
    order = np.argsort(values, axis=1)
    v_sorted = np.take_along_axis(values, order, axis=1)
    w_sorted = w[order]
    cw = np.cumsum(w_sorted, axis=1)
    out = np.empty(N, dtype=np.float64)
    for i in range(N):
        idx = int(np.searchsorted(cw[i], 0.5 - 1e-12, side="left"))
        if idx >= V:
            idx = V - 1
        if abs(cw[i, idx] - 0.5) < 1e-12 and idx + 1 < V:
            out[i] = 0.5 * (v_sorted[i, idx] + v_sorted[i, idx + 1])
        else:
            out[i] = v_sorted[i, idx]
    return out


def compute_specgum(y_full, view_preds, y_shape, y_mag, w_v, u_stat):
    """
    Exact Proposition 1 / Lemma 1 decomposition + GUM-inspired RSS quadrature
    + BIPM/CIPM robust weighted median consensus (y_med_w) + u_no_rep ablation:
      u_band^2   = V_w + Delta_coup^2
      u_rep^2    = 0.5 * [(y_shape - y_full)^2 + (y_mag - y_full)^2]
      u_phys     = sqrt(0.5 * u_band^2 + 0.5 * u_rep^2)
      u_no_rep   = sqrt(u_band^2 + u_stat^2)
      u_specgum  = sqrt(u_phys^2 + u_stat^2)
    """
    w = np.asarray(w_v, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    y_bar_w = np.sum(view_preds * w[None, :], axis=1)
    y_med_w = weighted_median_rows(view_preds, w)
    v_w = np.sum(w[None, :] * ((view_preds - y_bar_w[:, None]) ** 2), axis=1)
    coup_sq = (y_full - y_bar_w) ** 2
    u_band = np.sqrt(np.maximum(v_w + coup_sq, 0.0))
    u_rep = np.sqrt(0.5 * ((y_shape - y_full) ** 2 + (y_mag - y_full) ** 2))
    u_phys = np.sqrt(0.5 * (u_band ** 2) + 0.5 * (u_rep ** 2))
    u_s = np.maximum(u_stat, 0.0)
    u_no_rep = np.sqrt(u_band ** 2 + u_s ** 2)
    u_specgum = np.sqrt(u_phys ** 2 + u_s ** 2)
    return {
        "y_bar_w": y_bar_w,
        "y_med_w": y_med_w,
        "u_vw": np.sqrt(np.maximum(v_w, 0.0)),
        "u_coup": np.sqrt(np.maximum(coup_sq, 0.0)),
        "u_band": u_band,
        "u_rep": u_rep,
        "u_phys": u_phys,
        "u_no_rep": u_no_rep,
        "u_specgum": u_specgum,
    }


def calibrate_crc_exact_left_continuous(score_cal, oot_cal, groups_cal, alphas=(0.10, 0.15, 0.20, 0.25)):
    """
    EXACT O(N log N) Left-Continuous Theorem 1 IE-CRC vs IID-CRC (ZERO grid discretization!):
      Delivery rule: I[s(x_i) < lambda] (strict inequality).
      L_g(lambda) = (1/|g|) sum_{i in g} I[s(x_i) < lambda] * l_i is non-decreasing & LEFT-continuous.
      hat_lambda = sup { lambda in R U {+inf} : (sum_{m=1}^M L_{g_m}(lambda) + 1) / (M + 1) <= alpha }.
      Returns -inf if the feasible set is empty (explicitly flagged via feasible_ie[alpha]).
    """
    score_cal = np.asarray(score_cal, dtype=np.float64)
    oot_cal = np.asarray(oot_cal, dtype=np.float64)
    N = len(score_cal)

    uniq_g = [g for g in sorted(set(groups_cal)) if int(np.sum(groups_cal == g)) >= 5]
    M = len(uniq_g)
    g_sizes = {g: int(np.sum(groups_cal == g)) for g in uniq_g}

    # Sort all calibration samples by score ascending
    order = np.argsort(score_cal, kind="mergesort")
    s_sorted = score_cal[order]
    o_sorted = oot_cal[order]
    g_sorted = groups_cal[order]

    # Sample weights for IE group-sum (0 for samples in groups with |g| < 5)
    w_ie_sorted = np.array([o_sorted[i] / g_sizes[g_sorted[i]] if g_sorted[i] in g_sizes else 0.0 for i in range(N)], dtype=np.float64)

    uniq_s, first_idx = np.unique(s_sorted, return_index=True)
    cs_iid = np.concatenate([[0.0], np.cumsum(o_sorted)])
    cs_ie = np.concatenate([[0.0], np.cumsum(w_ie_sorted)])

    # Evaluate exact left-continuous sum at every unique score u_k AND at +inf
    cand = np.append(uniq_s, np.inf)
    idx_eval = np.append(first_idx, N)
    r_iid = (cs_iid[idx_eval] + 1.0) / (N + 1.0)
    r_ie = (cs_ie[idx_eval] + 1.0) / (M + 1.0)

    th = {
        "M_cal_groups": M,
        "N_cal_samples": int(N),
        "min_alpha_ie": round(1.0 / (M + 1.0), 6),
        "iid": {}, "ie": {}, "feasible_ie": {},
    }
    for a in alphas:
        ak = f"{a:.2f}"
        ok1 = np.where(r_iid <= a + 1e-12)[0]
        ok2 = np.where(r_ie <= a + 1e-12)[0]
        th["iid"][ak] = float(cand[ok1[-1]]) if len(ok1) > 0 else float("-inf")
        th["ie"][ak] = float(cand[ok2[-1]]) if len(ok2) > 0 else float("-inf")
        th["feasible_ie"][ak] = bool(a >= (1.0 / (M + 1.0)) - 1e-12)
    return th


# ---------------------------------------------------------------------------
# 5. Selective, Proper-Scoring-Rule Calibration, and Paired Group Inference
# ---------------------------------------------------------------------------
def selective_metrics(err, oot, score, groups):
    """Truncated AURC over [0.10, 1.00], OOT@50, OOT@70, Macro50, Spearman rho."""
    from scipy.stats import spearmanr
    N = len(err)
    grid = np.linspace(0.10, 1.0, 91)
    n_u = len(np.unique(score))
    if n_u < 0.95 * N:
        rng = np.random.RandomState(123)
        aurcs, o50s, o70s = [], [], []
        for _ in range(20):
            idx = np.lexsort((rng.rand(N), score))
            o = oot[idx]
            rc = np.array([float(np.mean(o[:max(1, int(np.floor(c * N)))])) for c in grid])
            aurcs.append(float(np.trapezoid(rc, grid) / 0.90))
            o50s.append(float(np.mean(o[:max(1, int(0.50 * N))])))
            o70s.append(float(np.mean(o[:max(1, int(0.70 * N))])))
        aurc, o50, o70 = float(np.mean(aurcs)), float(np.mean(o50s)), float(np.mean(o70s))
    else:
        idx = np.argsort(score, kind="mergesort")
        o = oot[idx]
        rc = np.array([float(np.mean(o[:max(1, int(np.floor(c * N)))])) for c in grid])
        aurc = float(np.trapezoid(rc, grid) / 0.90)
        o50 = float(np.mean(o[:max(1, int(0.50 * N))]))
        o70 = float(np.mean(o[:max(1, int(0.70 * N))]))

    m50_list = []
    for g in sorted(set(groups)):
        mg = (groups == g)
        if mg.sum() < 5:
            continue
        ig = np.argsort(score[mg], kind="mergesort")
        m50_list.append(float(np.mean(oot[mg][ig][:max(1, int(0.50 * mg.sum()))])))
    macro50 = float(np.mean(m50_list)) if m50_list else o50
    rho = float(spearmanr(score, err).statistic)
    if not np.isfinite(rho):
        rho = 0.0
    return {"aurc_oot": round(aurc, 4), "oot50": round(o50, 4), "oot70": round(o70, 4),
            "macro50": round(macro50, 4), "spearman": round(rho, 4)}


def uncertainty_calibration_metrics(err, u, u_ref=None):
    """
    Comprehensive metrological calibration & strictly proper scoring rules:
      - 1-sigma (68.3%) & 2-sigma (95.4%) PICP
      - median |e|/u (ideal 0.6745)
      - UNCAPPED RMS z-score (ideal 1.00) + explicitly labeled cap20 diagnostic
      - Gaussian NLL: mean(0.5*log(2*pi*u^2) + e^2 / (2*u^2))  [lower is better]
      - 95% Winkler Interval Score (alpha=0.05, +-1.96u)        [lower is better]
      - Mean width & Width Ratio vs u_ref (sharpness accountability!)
    """
    u_safe = np.maximum(np.asarray(u, dtype=np.float64), 1e-6)
    err = np.asarray(err, dtype=np.float64)
    z = err / u_safe
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * (u_safe ** 2)) + 0.5 * (z ** 2)))
    half_w = 1.96 * u_safe
    winkler = float(np.mean(2.0 * half_w + (2.0 / 0.05) * np.maximum(err - half_w, 0.0)))
    mean_u = float(np.mean(u_safe))
    out = {
        "picp_1sig": round(float(np.mean(err <= u_safe)), 4),
        "picp_2sig": round(float(np.mean(err <= 2.0 * u_safe)), 4),
        "med_z": round(float(np.median(z)), 4),
        "rms_z_uncapped": round(float(np.sqrt(np.mean(z ** 2))), 4),
        "rms_z_cap20": round(float(np.sqrt(np.mean(np.minimum(z, 20.0) ** 2))), 4),
        "gaussian_nll": round(nll, 4),
        "winkler_95": round(winkler, 4),
        "mean_u": round(mean_u, 4),
    }
    if u_ref is not None:
        ref_mean = float(np.mean(np.maximum(np.asarray(u_ref, dtype=np.float64), 1e-6)))
        out["width_ratio_vs_stat"] = round(mean_u / (ref_mean + 1e-12), 4)
    return out


def paired_group_inference(oot, score_a, score_b, groups, n_boot=2000):
    """Exact two-sided Wilcoxon signed-rank p + 2,000-draw cluster bootstrap 95% CIs."""
    from scipy.stats import wilcoxon
    uniq_g = [g for g in sorted(set(groups)) if int(np.sum(groups == g)) >= 5]
    if len(uniq_g) < 3:
        return {"n_eval_groups": len(uniq_g), "win_rate": None, "macro_aurc_diff": None,
                "wilcoxon_p_two_sided": None, "global_daurc_ci95": None, "global_doot50_ci95": None}

    grid = np.linspace(0.10, 1.0, 91)
    diffs_g = []
    g_data = []
    for g in uniq_g:
        mg = (groups == g)
        og, sa, sb = oot[mg], score_a[mg], score_b[mg]
        g_data.append((og, sa, sb))
        ng = len(og)
        oa = og[np.argsort(sa, kind="mergesort")]
        ob = og[np.argsort(sb, kind="mergesort")]
        rca = np.array([float(np.mean(oa[:max(1, int(np.floor(c * ng)))])) for c in grid])
        rcb = np.array([float(np.mean(ob[:max(1, int(np.floor(c * ng)))])) for c in grid])
        diffs_g.append(float(np.trapezoid(rca - rcb, grid) / 0.90))
    diffs_g = np.array(diffs_g)

    rng = np.random.RandomState(2026)
    M = len(g_data)
    b_daurc = np.empty(n_boot)
    b_d50 = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, M, size=M)
        ob = np.concatenate([g_data[i][0] for i in pick])
        sab = np.concatenate([g_data[i][1] for i in pick])
        sbb = np.concatenate([g_data[i][2] for i in pick])
        nb = len(ob)
        k50 = max(1, int(0.50 * nb))
        oa = ob[np.argsort(sab, kind="mergesort")]
        obb = ob[np.argsort(sbb, kind="mergesort")]
        b_d50[b] = float(np.mean(oa[:k50]) - np.mean(obb[:k50]))
        rca = np.array([float(np.mean(oa[:max(1, int(np.floor(c * nb)))])) for c in grid])
        rcb = np.array([float(np.mean(obb[:max(1, int(np.floor(c * nb)))])) for c in grid])
        b_daurc[b] = float(np.trapezoid(rca - rcb, grid) / 0.90)

    nz = diffs_g[np.abs(diffs_g) > 1e-12]
    p_two = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else 1.0

    return {
        "n_eval_groups": M,
        "win_rate": round(float(np.mean(diffs_g < 0)), 4),
        "macro_aurc_diff": round(float(np.mean(diffs_g)), 4),
        "wilcoxon_p_two_sided": round(p_two, 6),
        "global_daurc_ci95": [round(float(np.percentile(b_daurc, 2.5)), 4), round(float(np.percentile(b_daurc, 97.5)), 4)],
        "global_doot50_ci95": [round(float(np.percentile(b_d50, 2.5)), 4), round(float(np.percentile(b_d50, 97.5)), 4)],
    }


def bh_fdr_adjust(p_values):
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, p[idx] * m / rank)
        q[idx] = val
        prev = val
    return np.round(q, 6).tolist()
