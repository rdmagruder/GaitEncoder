"""
Paper evaluations for GaitEncoder (the held-out model used in the manuscript).

This is a cleaned reporting script for the analyses that test.py prints. It does
not retrain the paper model. Statistical reporting differs from test.py in four
ways requested for the revision:

* Intervals are 95% confidence intervals.
* Hypothesis tests are two-sided.
* Benjamini-Hochberg FDR is applied once per family: every neuromuscular test
  together, and every Parkinson's test together. The hip-arthroplasty comparison
  is a single validation test and is not pooled into those families.
* Parkinson's regressions are linear mixed models with a random intercept for
  subject, so on- and off-medication visits are repeated measures from the same
  person. Leave-one-subject-out holds out both medication states together.
  The FDR-adjusted p-value is the two-sided Pearson test of the LOSO
  correlation. A subject bootstrap supplies the 95% interval for that r.
  A subject-level UPDRS permutation of the LOSO pipeline is also reported
  and is not FDR-adjusted. The in-sample slope or likelihood-ratio
  statistic is descriptive. Permutation p-values are discrete with
  resolution 1/(n_perm+1).
* Hip arthroplasty personalization scores each predicted post stride by MAE to
  the nearest actual post stride. The predictor is an MLP zTransistor trained
  on that nearest-post reconstruction loss. An exploratory linear mixed model
  maps pre μ to post μ with a subject random intercept and a slope on mean pre
  μ, using nearest-post assignment. The validation test is not pooled into the
  NM or PD FDR families.

Supplemental 16-dimensional models are reported on the same tasks and are not
entered into the FDR correction:

* PCA fit on unimpaired training strides
* PCA fit on the same 70% foundation training split as GaitEncoder and the
  deep-learning ablations
* VAE with the gait-speed loss weight set to 0 (KL retained)
* deterministic autoencoder with gait-speed and KL weights set to 0

Run from the repository root:
    python evaluate_paper.py
    python evaluate_paper.py --self-test
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import copy
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import mahalanobis
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*[Rr]andom effects covariance.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42
Z_DIMS = 16
N_BOOT = 2000
N_PERM = 1000


# ---------------------------------------------------------------------------
# Formatting and small-sample intervals
# ---------------------------------------------------------------------------

def _finite(x):
    x = np.asarray(x, dtype=float).ravel()
    return x[np.isfinite(x)]


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<.001"
    text = f"{p:.3f}"
    return text[1:] if text.startswith("0") else text


def p_label(name, p):
    """Paper-style p text: p<.001 or p=.031."""
    text = fmt_p(p)
    if text == "NA":
        return f"{name}=NA"
    if text.startswith("<"):
        return f"{name}{text}"
    return f"{name}={text}"


def fmt_num(x, digits=2):
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:.{digits}f}"


def fmt_ci(est, lo, hi, digits=2):
    return f"{fmt_num(est, digits)} (95% CI {fmt_num(lo, digits)} to {fmt_num(hi, digits)})"


def mean_ci(x, alpha=0.05):
    """Mean, Student-t 95% CI, sample SD, and n."""
    x = _finite(x)
    n = int(x.size)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    mean = float(np.mean(x))
    if n < 2:
        return mean, np.nan, np.nan, np.nan, n
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(1 - alpha / 2, n - 1))
    return mean, mean - tcrit * se, mean + tcrit * se, sd, n


def cohens_d_unweighted(a, b):
    """
    Cohen's d with the average of the two variances, matching the definition
    printed by test.py. Sign is mean(b) - mean(a).
    """
    a, b = _finite(a), _finite(b)
    sp = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    if not np.isfinite(sp) or sp == 0:
        return np.nan, np.nan, np.nan
    d = (np.mean(b) - np.mean(a)) / sp
    n1, n2 = a.size, b.size
    se = np.sqrt((n1 + n2) / (n1 * n2) + (d ** 2) / (2 * (n1 + n2)))
    z = stats.norm.ppf(0.975)
    return float(d), float(d - z * se), float(d + z * se)


def two_sample_t(control, disease):
    """
    Two-sided Student t-test. The reported t is positive when the disease
    group has the larger mean. The difference is disease - control.
    """
    control, disease = _finite(control), _finite(disease)
    n1, n2 = int(control.size), int(disease.size)
    diff = float(np.mean(disease) - np.mean(control))
    t_stat, p = stats.ttest_ind(disease, control, equal_var=True, alternative="two-sided")
    s1, s2 = np.var(control, ddof=1), np.var(disease, ddof=1)
    df = n1 + n2 - 2
    sp = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / df)
    se = sp * np.sqrt(1 / n1 + 1 / n2)
    tcrit = stats.t.ppf(0.975, df)
    d, d_lo, d_hi = cohens_d_unweighted(control, disease)
    c_mean, c_lo, c_hi, c_sd, _ = mean_ci(control)
    d_mean, d_lo_m, d_hi_m, d_sd, _ = mean_ci(disease)
    return {
        "n_control": n1,
        "n_disease": n2,
        "control_mean": c_mean,
        "control_ci": (c_lo, c_hi),
        "control_sd": c_sd,
        "disease_mean": d_mean,
        "disease_ci": (d_lo_m, d_hi_m),
        "disease_sd": d_sd,
        "diff": diff,
        "diff_ci": (float(diff - tcrit * se), float(diff + tcrit * se)),
        "t": float(t_stat),
        "df": int(df),
        "p": float(p),
        "d": d,
        "d_ci": (d_lo, d_hi),
    }


def paired_t(baseline, model):
    """
    Two-sided paired t-test of baseline - model. Positive t means the model
    has the smaller error.
    """
    baseline = np.asarray(baseline, dtype=float)
    model = np.asarray(model, dtype=float)
    keep = np.isfinite(baseline) & np.isfinite(model)
    baseline, model = baseline[keep], model[keep]
    delta = baseline - model
    n = int(delta.size)
    t_stat, p = stats.ttest_rel(baseline, model, alternative="two-sided")
    mean, lo, hi, sd, _ = mean_ci(delta)
    d = mean / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
    if np.isfinite(d):
        se_d = np.sqrt(1 / n + (d ** 2) / (2 * n))
        z = stats.norm.ppf(0.975)
        d_ci = (float(d - z * se_d), float(d + z * se_d))
    else:
        d_ci = (np.nan, np.nan)
    b_mean, b_lo, b_hi, b_sd, _ = mean_ci(baseline)
    m_mean, m_lo, m_hi, m_sd, _ = mean_ci(model)
    return {
        "n": n,
        "baseline_mean": b_mean,
        "baseline_ci": (b_lo, b_hi),
        "baseline_sd": b_sd,
        "model_mean": m_mean,
        "model_ci": (m_lo, m_hi),
        "model_sd": m_sd,
        "diff": mean,
        "diff_ci": (lo, hi),
        "t": float(t_stat),
        "df": n - 1,
        "p": float(p),
        "d": float(d) if np.isfinite(d) else np.nan,
        "d_ci": d_ci,
    }


class MuLinearMap:
    """μ_post ≈ μ_pre @ W + b."""

    def __init__(self, weights, intercept, shrinkage=np.nan, method=""):
        self.weights = np.asarray(weights, dtype=float)
        self.intercept = np.asarray(intercept, dtype=float).ravel()
        self.shrinkage = float(shrinkage) if np.isfinite(shrinkage) else float("nan")
        self.method = method or "linear μ map"

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return x @ self.weights + self.intercept


def fit_mu_linear_map(mu_pre, mu_post, ids):
    """
    Multivariate linear map μ_pre -> μ_post.

    Ledoit-Wolf shrinks the joint covariance of [μ_pre, μ_post]. The regression
    matrix is then W = Σ_pre^{-1} Σ_pre,post, plus an intercept at the means.
    """
    from sklearn.covariance import LedoitWolf

    ids = list(ids)
    x = np.stack([np.asarray(mu_pre[pid], dtype=float).ravel() for pid in ids])
    y = np.stack([np.asarray(mu_post[pid], dtype=float).ravel() for pid in ids])
    n, z_dim = x.shape
    if y.shape != (n, z_dim):
        raise ValueError(f"pre/post μ shapes differ: {x.shape} vs {y.shape}")
    joint = np.concatenate([x, y], axis=1)
    lw = LedoitWolf().fit(joint)
    cov = np.asarray(lw.covariance_, dtype=float)
    sigma_xx = cov[:z_dim, :z_dim]
    sigma_xy = cov[:z_dim, z_dim:]
    weights = np.linalg.solve(sigma_xx, sigma_xy)
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    intercept = mean_y - mean_x @ weights
    shrinkage = float(np.mean(np.asarray(lw.shrinkage_).reshape(-1)))
    return MuLinearMap(weights, intercept, shrinkage, method="Ledoit-Wolf on patient-mean μ")


def _nearest_post_indices(pred_x, post_x, joint_idx):
    pred_x = np.asarray(pred_x)
    post_x = np.asarray(post_x)
    pa = pred_x[:, :, joint_idx]
    po = post_x[:, :, joint_idx]
    dist = np.abs(pa[:, None] - po[None, :]).mean(axis=(2, 3))
    return dist.argmin(axis=1)


def fit_mu_linear_map_from_pairs(x, y, groups):
    """
    Stride-level multivariate map with a mixed model per post dimension.

    Fixed effects: intercept + all pre μ dimensions.
    Random effects: subject intercept and a slope on mean(pre μ), so repeated
    strides are clustered. Prediction for new people uses fixed effects only.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    n, z_dim = x.shape
    weights = np.zeros((z_dim, z_dim), dtype=float)
    intercept = np.zeros(z_dim, dtype=float)
    x_bar = x.mean(axis=1)
    exog = np.column_stack([np.ones(n), x])
    exog_re = np.column_stack([np.ones(n), x_bar])
    mixed_ok = 0
    for k in range(z_dim):
        fitted = False
        try:
            result = MixedLM(y[:, k], exog, groups=groups, exog_re=exog_re).fit(
                method="lbfgs", reml=True, maxiter=250, disp=False
            )
            params = np.asarray(result.fe_params, dtype=float)
            if params.size == z_dim + 1 and np.all(np.isfinite(params)):
                intercept[k] = params[0]
                weights[:, k] = params[1:]
                mixed_ok += 1
                fitted = True
        except Exception:
            fitted = False
        if not fitted:
            beta, *_ = np.linalg.lstsq(exog, y[:, k], rcond=None)
            intercept[k] = float(beta[0])
            weights[:, k] = beta[1:]
    return MuLinearMap(
        weights, intercept, shrinkage=np.nan,
        method=f"cloud mixed FE ({mixed_ok}/{z_dim} dims); RE intercept + slope on mean pre mu",
    )


def fit_mu_linear_map_cloud(pre_mu, post_mu, post_x, ids, decode_rows, joint_idx, n_iter=4):
    """
    Exploratory linear μ_pre -> μ_post on stride clouds.

    Initialize from patient means, then iterate: decode predicted μ, assign each
    pre stride to the nearest actual post stride (hip/knee/ankle MAE), refit the
    mixed-effects map on those pairs. Prediction uses fixed effects only.
    """
    ids = list(ids)
    lin = fit_mu_linear_map(
        {pid: np.mean(np.stack(pre_mu[pid], axis=0), axis=0) for pid in ids},
        {pid: np.mean(np.stack(post_mu[pid], axis=0), axis=0) for pid in ids},
        ids,
    )
    for _ in range(max(int(n_iter), 1)):
        xs, ys, groups = [], [], []
        for pid in ids:
            mu_pre = np.stack(pre_mu[pid], axis=0)
            mu_post = np.stack(post_mu[pid], axis=0)
            x_post = np.stack(post_x[pid], axis=0)
            mu_hat = lin.predict(mu_pre)
            x_hat = decode_rows(mu_hat, x_post.shape[1:])
            assign = _nearest_post_indices(x_hat, x_post, joint_idx)
            xs.append(mu_pre)
            ys.append(mu_post[assign])
            groups.append(np.repeat(str(pid), mu_pre.shape[0]))
        lin = fit_mu_linear_map_from_pairs(
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(groups, axis=0),
        )
    return lin


def predict_mu_linear_map(lin, mu):
    mu = np.asarray(mu, dtype=float).reshape(1, -1)
    return lin.predict(mu).ravel()


def latent_change_per_person_sd(mu_pre, mu_post, ids):
    """
    Per latent dimension: mixed model μ ~ time + (1 | subject) on patient-mean
    pre/post vectors. Returns the time effect, person-level random-intercept SD,
    and Δ / σ_person, matching the NMD longitudinal standardized-change summary.
    """
    ids = list(ids)
    pre = np.stack([np.asarray(mu_pre[pid], dtype=float).ravel() for pid in ids])
    post = np.stack([np.asarray(mu_post[pid], dtype=float).ravel() for pid in ids])
    n, z_dim = pre.shape
    groups = np.repeat(np.arange(n), 2)
    time = np.tile([0.0, 1.0], n)
    rows = []
    for k in range(z_dim):
        y = np.empty(2 * n, dtype=float)
        y[0::2] = pre[:, k]
        y[1::2] = post[:, k]
        delta = float(np.mean(post[:, k] - pre[:, k]))
        person_sd = float(np.std(pre[:, k], ddof=1))
        p = np.nan
        method = "mean difference / SD(pre)"
        try:
            fit = _fit_mixed(y, time, groups, reml=True)
            params = np.asarray(fit.fe_params, dtype=float)
            delta = float(params[1])
            cov_re = np.asarray(fit.cov_re, dtype=float).reshape(-1)
            if cov_re.size and cov_re[0] > 0:
                person_sd = float(np.sqrt(cov_re[0]))
            pvalues = np.asarray(fit.pvalues, dtype=float)
            p = float(pvalues[1]) if pvalues.size > 1 else np.nan
            method = "mixedlm μ ~ time + (1|subject)"
        except Exception:
            pass
        ratio = delta / person_sd if person_sd and np.isfinite(person_sd) and person_sd > 0 else np.nan
        rows.append({
            "dim": k,
            "delta": delta,
            "person_sd": person_sd,
            "delta_over_sd": ratio,
            "p": p,
            "method": method,
        })
    ratios = np.array([r["delta_over_sd"] for r in rows], dtype=float)
    finite = ratios[np.isfinite(ratios)]
    rms = float(np.sqrt(np.mean(finite ** 2))) if finite.size else np.nan
    return rows, rms


def mcnemar_report(baseline_correct, model_correct):
    """Two-sided McNemar test with continuity correction, plus a CI on the accuracy difference."""
    baseline_correct = np.asarray(baseline_correct, dtype=bool)
    model_correct = np.asarray(model_correct, dtype=bool)
    both = int(np.sum(baseline_correct & model_correct))
    base_only = int(np.sum(baseline_correct & ~model_correct))
    model_only = int(np.sum(~baseline_correct & model_correct))
    neither = int(np.sum(~baseline_correct & ~model_correct))
    table = [[both, base_only], [model_only, neither]]
    result = mcnemar(table, exact=False, correction=True)
    n = baseline_correct.size
    diff = (model_only - base_only) / n
    se = np.sqrt(base_only + model_only - (model_only - base_only) ** 2 / n) / n
    z = stats.norm.ppf(0.975)
    return {
        "n": int(n),
        "table": table,
        "statistic": float(result.statistic),
        "p": float(result.pvalue),
        "acc_baseline": float(np.mean(baseline_correct)),
        "acc_model": float(np.mean(model_correct)),
        "acc_diff": float(diff),
        "acc_diff_ci": (float(diff - z * se), float(diff + z * se)),
    }


def balanced_accuracy_ci(y_true, y_pred, n_boot=N_BOOT, seed=SEED):
    from sklearn.metrics import balanced_accuracy_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    point = float(balanced_accuracy_score(y_true, y_pred))
    rng = np.random.default_rng(seed)
    scores = []
    n = y_true.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(y_true[idx]).size < 2:
            continue
        scores.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
    if len(scores) < 10:
        return point, np.nan, np.nan
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return point, float(lo), float(hi)


def _pearson_rp(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    keep = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[keep], yhat[keep]
    if y.size < 3 or np.std(y) == 0 or np.std(yhat) == 0:
        return np.nan, np.nan
    result = stats.pearsonr(y, yhat)
    return float(result[0]), float(result[1])


def _pearson_r(y, yhat):
    return _pearson_rp(y, yhat)[0]


def subject_bootstrap_r(subjects, y, yhat, n_boot=N_BOOT, seed=SEED):
    subjects = np.asarray(subjects)
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    keep = np.isfinite(y) & np.isfinite(yhat)
    subjects, y, yhat = subjects[keep], y[keep], yhat[keep]
    point, p = _pearson_rp(y, yhat)
    if not np.isfinite(point):
        return np.nan, np.nan, np.nan, np.nan
    uniq = np.unique(subjects)
    buckets = {s: np.flatnonzero(subjects == s) for s in uniq}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([buckets[s] for s in draw])
        if np.std(y[idx]) == 0 or np.std(yhat[idx]) == 0:
            continue
        scores.append(stats.pearsonr(y[idx], yhat[idx])[0])
    if len(scores) < 10:
        return point, np.nan, np.nan, p
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return point, float(lo), float(hi), p


def apply_fdr(tests):
    """Benjamini-Hochberg within each family, ignoring supplemental tests."""
    families = sorted({t["family"] for t in tests if t.get("in_fdr")})
    for family in families:
        idxs = [i for i, t in enumerate(tests) if t.get("in_fdr") and t["family"] == family]
        p = np.array([tests[i]["p"] for i in idxs], dtype=float)
        valid = np.isfinite(p)
        adjusted = np.full(p.shape, np.nan)
        if valid.any():
            _, p_adj, _, _ = multipletests(p[valid], alpha=0.05, method="fdr_bh")
            adjusted[valid] = p_adj
        for i, p_adj in zip(idxs, adjusted):
            tests[i]["p_fdr"] = float(p_adj) if np.isfinite(p_adj) else np.nan
    for t in tests:
        t.setdefault("p_fdr", np.nan)


# ---------------------------------------------------------------------------
# Linear mixed model: random subject intercept, repeated medication states
# ---------------------------------------------------------------------------

def _design(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


def _fit_mixed(y, X, groups, reml):
    X = _design(X)
    exog = np.column_stack([np.ones(len(y)), X])
    model = MixedLM(np.asarray(y, dtype=float), exog, np.asarray(groups))
    result = model.fit(method="lbfgs", reml=reml, maxiter=300, disp=False)
    return result


def _fit_cluster_ols(y, X, groups):
    import statsmodels.api as sm

    X = _design(X)
    exog = np.column_stack([np.ones(len(y)), X])
    return sm.OLS(np.asarray(y, dtype=float), exog).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(groups)}
    )


def _standardize(X, mu=None, sd=None):
    X = _design(X)
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _loso_predict(y, X_raw, groups, standardize):
    """Leave-one-subject-out fixed-effect predictions. Both rows of a subject are held out together."""
    y = np.asarray(y, dtype=float)
    X_raw = _design(X_raw)
    groups = np.asarray(groups)
    yhat = np.full(len(y), np.nan)
    n_loso_fallback = 0

    def prepare(X, mu=None, sd=None):
        if standardize:
            return _standardize(X, mu, sd)
        return _design(X), None, None

    for subject in pd.unique(groups):
        train = groups != subject
        test = ~train
        X_train, mu_s, sd_s = prepare(X_raw[train])
        X_test, _, _ = prepare(X_raw[test], mu_s, sd_s)
        try:
            fold = _fit_mixed(y[train], X_train, groups[train], reml=True)
            beta = np.asarray(fold.fe_params, dtype=float)
        except Exception:
            n_loso_fallback += 1
            beta = np.asarray(_fit_cluster_ols(y[train], X_train, groups[train]).params, dtype=float)
        exog_test = np.column_stack([np.ones(int(test.sum())), X_test])
        yhat[test] = exog_test @ beta
    return yhat, n_loso_fallback


def _permute_outcome_by_subject(y, subjects, states, rng):
    """
    Reassign outcome bundles across subjects who share the same set of states.

    On and off values from one person move together and are reattached by state.
    A subject with only one scored visit is exchanged only with other one-visit subjects.
    """
    y = np.asarray(y, dtype=float)
    subjects = np.asarray(subjects)
    states = np.asarray(states).astype(str)
    y_perm = y.copy()
    rows = {}
    for i, (sid, state) in enumerate(zip(subjects, states)):
        rows.setdefault(sid, {})[state] = i
    by_sig = {}
    for sid, state_map in rows.items():
        by_sig.setdefault(tuple(sorted(state_map)), []).append(sid)
    for sids in by_sig.values():
        if len(sids) < 2:
            continue
        donors = rng.permutation(np.asarray(sids, dtype=object))
        for recipient, donor in zip(sids, donors):
            for state, idx in rows[recipient].items():
                y_perm[idx] = y[rows[donor][state]]
    return y_perm


def _loso_permutation_p(y, X_raw, groups, states, standardize, observed_r, n_perm, seed):
    """Two-sided subject-permutation p for the LOSO correlation, including the observed result."""
    n_perm = int(n_perm)
    if n_perm < 0:
        raise ValueError(f"n_perm must be non-negative, got {n_perm}")
    if n_perm == 0 or not np.isfinite(observed_r):
        return np.nan, 0, np.nan
    rng = np.random.default_rng(seed)
    extreme = 0
    finite = 0
    abs_sum = 0.0
    threshold = abs(float(observed_r))
    for _ in range(n_perm):
        y_perm = _permute_outcome_by_subject(y, groups, states, rng)
        yhat, _ = _loso_predict(y_perm, X_raw, groups, standardize)
        r_perm = _pearson_r(y_perm, yhat)
        if not np.isfinite(r_perm):
            continue
        finite += 1
        abs_sum += abs(r_perm)
        if abs(r_perm) >= threshold:
            extreme += 1
    if finite == 0:
        return np.nan, 0, np.nan
    return (extreme + 1) / (finite + 1), finite, abs_sum / finite


def parkinsons_lme(df, y_col, x_cols, standardize=False, n_boot=N_BOOT, n_perm=N_PERM, seed=SEED):
    """
    Mixed model y ~ X + (1 | subject), plus subject-holdout predictive correlation.

    The FDR-adjusted p-value is the two-sided Pearson test of the LOSO
    correlation. A subject bootstrap supplies its 95% interval. A subject-level
    permutation of UPDRS, with LOSO refit each time, is also reported.
    One predictor still reports an in-sample slope. Several predictors still
    report an in-sample likelihood-ratio statistic. Those in-sample results
    are descriptive. Leave-one-subject-out removes both medication states of
    the held-out person.
    """
    keep = ["subject", y_col, *x_cols]
    if "state" in df.columns:
        keep = ["subject", "state", y_col, *x_cols]
    work = df[keep].dropna().reset_index(drop=True)
    if "state" not in work.columns:
        work["state"] = work.groupby("subject").cumcount().astype(str)
    y = work[y_col].to_numpy(dtype=float)
    X_raw = work[x_cols].to_numpy(dtype=float)
    groups = work["subject"].to_numpy()
    states = work["state"].to_numpy()
    n_subjects = int(pd.unique(groups).size)
    both = int(work.groupby("subject").size().ge(2).sum())
    multi = X_raw.shape[1] > 1

    def prepare(X, mu=None, sd=None):
        if standardize:
            return _standardize(X, mu, sd)
        return _design(X), None, None

    method = "mixedlm"
    try:
        X, mu, sd = prepare(X_raw)
        if multi:
            full = _fit_mixed(y, X, groups, reml=False)
            null = _fit_mixed(y, np.zeros((len(y), 0)), groups, reml=False)
            lr = float(2 * (full.llf - null.llf))
            lr = max(lr, 0.0)
            df_test = int(X.shape[1])
            p_insample = float(stats.chi2.sf(lr, df_test))
            stat, stat_name = lr, "LRT chi2"
            slope = slope_ci = np.nan
        else:
            full = _fit_mixed(y, X, groups, reml=True)
            params = np.asarray(full.fe_params, dtype=float)
            ci = np.asarray(full.conf_int(), dtype=float)
            pvalues = np.asarray(full.pvalues, dtype=float)
            slope = float(params[1])
            slope_ci = (float(ci[1, 0]), float(ci[1, 1]))
            p_insample = float(pvalues[1])
            stat, stat_name = float(np.asarray(full.tvalues, dtype=float)[1]), "Wald t"
            df_test = int(getattr(full, "df_resid", n_subjects - 2))
    except Exception as exc:
        method = f"cluster-robust OLS ({type(exc).__name__})"
        X, _, _ = prepare(X_raw)
        ols = _fit_cluster_ols(y, X, groups)
        if multi:
            k = X.shape[1] + 1
            R = np.eye(k)[1:]
            wald = ols.wald_test(R, scalar=True)
            p_insample = float(np.asarray(wald.pvalue).reshape(-1)[0])
            stat, stat_name = float(np.asarray(wald.statistic).reshape(-1)[0]), "Wald chi2"
            df_test = int(X.shape[1])
            slope = slope_ci = np.nan
        else:
            ci = np.asarray(ols.conf_int(), dtype=float)
            slope = float(ols.params[1])
            slope_ci = (float(ci[1, 0]), float(ci[1, 1]))
            p_insample = float(ols.pvalues[1])
            stat, stat_name = float(ols.tvalues[1]), "Wald t"
            df_test = int(ols.df_resid)

    yhat, n_loso_fallback = _loso_predict(y, X_raw, groups, standardize)
    r, r_lo, r_hi, p = subject_bootstrap_r(groups, y, yhat, n_boot=n_boot, seed=seed)
    p_perm, n_perm_finite, r_perm_mean_abs = _loso_permutation_p(
        y, X_raw, groups, states, standardize, r, n_perm, seed
    )
    return {
        "method": method,
        "n_obs": int(len(work)),
        "n_subjects": n_subjects,
        "n_subjects_both_states": both,
        "p": p,
        "p_insample": p_insample,
        "p_perm": p_perm,
        "stat": stat,
        "stat_name": stat_name,
        "df": df_test,
        "slope": slope,
        "slope_ci": slope_ci if isinstance(slope_ci, tuple) else (np.nan, np.nan),
        "r": r,
        "r_ci": (r_lo, r_hi),
        "n_perm": int(n_perm),
        "n_perm_finite": int(n_perm_finite),
        "r_perm_mean_abs": r_perm_mean_abs,
        "n_loso_fallback": n_loso_fallback,
    }


def _self_test():
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(40), 2)
    x = rng.normal(size=subjects.size)
    y = 0.5 + 2.0 * x + rng.normal(scale=0.8, size=40)[subjects] + rng.normal(scale=0.4, size=subjects.size)
    states = np.tile(["off", "on"], 40)
    frame = pd.DataFrame({"subject": subjects, "y": y, "x": x, "state": states})
    perm_y = _permute_outcome_by_subject(y, subjects, states, np.random.default_rng(1))

    def _pair_key(values):
        pairs = []
        for sid in np.unique(subjects):
            mask = subjects == sid
            bundle = {st: float(val) for val, st in zip(values[mask], states[mask])}
            pairs.append((round(bundle["off"], 8), round(bundle["on"], 8)))
        return sorted(pairs)

    if _pair_key(perm_y) != _pair_key(y):
        raise AssertionError("subject permutation changed the on/off outcome bundles")
    if np.array_equal(perm_y, y):
        raise AssertionError("subject permutation left every outcome in place")

    n_perm_test = 199
    out = parkinsons_lme(frame, "y", ["x"], standardize=False, n_boot=200, n_perm=n_perm_test, seed=0)
    if not (out["slope_ci"][0] < 2.0 < out["slope_ci"][1]):
        raise AssertionError(f"mixed-model slope CI missed 2: {out['slope']} {out['slope_ci']}")
    if not (out["p_insample"] < 0.001):
        raise AssertionError(f"expected a clear in-sample slope, p={out['p_insample']}")
    # Held-out correlation should be positive and the CI should exclude 0.
    # Permutation p cannot be smaller than 1/(n_perm+1).
    if not (out["r"] > 0.5 and out["r_ci"][0] > 0):
        raise AssertionError(f"LOSO r was unexpected: {out['r']} {out['r_ci']}")
    if not (out["p"] < 0.001):
        raise AssertionError(f"LOSO Pearson p was unexpected: {out['p']}")
    if not (out["p_perm"] <= 0.05):
        raise AssertionError(f"LOSO permutation p was unexpected: {out['p_perm']}")
    if not (np.isfinite(out["r_perm_mean_abs"]) and out["r_perm_mean_abs"] < abs(out["r"])):
        raise AssertionError(
            f"null |r| was not smaller than LOSO r: {out['r_perm_mean_abs']} vs {out['r']}"
        )

    latent = rng.normal(size=(subjects.size, 4))
    y_lat = 1.0 + latent @ np.array([0.4, -0.2, 0.0, 0.5]) + rng.normal(scale=0.5, size=40)[subjects]
    lat_df = pd.DataFrame(latent, columns=[f"z{i}" for i in range(4)])
    lat_df["subject"] = subjects
    lat_df["state"] = states
    lat_df["y"] = y_lat
    lat = parkinsons_lme(
        lat_df, "y", [f"z{i}" for i in range(4)], standardize=True, n_boot=100, n_perm=n_perm_test, seed=1
    )
    if not (lat["p_insample"] < 0.05 and lat["r"] > 0 and lat["p"] < 0.05 and lat["p_perm"] <= 0.05):
        raise AssertionError(
            f"multivariate mixed model failed: in-sample p={lat['p_insample']} "
            f"Pearson p={lat['p']} permutation p={lat['p_perm']} r={lat['r']}"
        )
    if not (np.isfinite(lat["r_perm_mean_abs"]) and lat["r_perm_mean_abs"] < abs(lat["r"])):
        raise AssertionError(
            f"multivariate null |r| was not smaller than LOSO r: {lat['r_perm_mean_abs']} vs {lat['r']}"
        )

    a = rng.normal(loc=0.0, scale=1.0, size=30)
    b = rng.normal(loc=0.8, scale=1.0, size=40)
    report = two_sample_t(a, b)
    if report["t"] <= 0 or report["diff"] <= 0:
        raise AssertionError("two-sample sign should follow disease - control")
    if report["p"] > 0.05:
        raise AssertionError("two-sample test missed a large synthetic difference")

    pre = {str(i): rng.normal(loc=0.0, scale=2.0, size=4) for i in range(40)}
    post = {pid: vec + np.array([1.0, 0.0, -0.5, 2.0]) + rng.normal(scale=0.2, size=4) for pid, vec in pre.items()}
    chg, rms = latent_change_per_person_sd(pre, post, list(pre))
    if not (chg[0]["delta"] > 0.7 and chg[3]["delta"] > 1.5):
        raise AssertionError(f"latent time effects missed the planted shifts: {chg}")
    if not (chg[0]["delta_over_sd"] > 0.3 and np.isfinite(rms)):
        raise AssertionError(f"Δ/σ_person unexpected: {chg[0]} rms={rms}")

    w_true = np.eye(4) * 0.4
    b_true = np.array([0.8, -0.2, 0.0, 1.1])
    lin_pre = {str(i): rng.normal(size=4) for i in range(80)}
    lin_post = {
        pid: vec @ w_true + b_true + rng.normal(scale=0.15, size=4)
        for pid, vec in lin_pre.items()
    }
    lin_fit = fit_mu_linear_map(lin_pre, lin_post, list(lin_pre))
    if not (0.0 <= lin_fit.shrinkage <= 1.0):
        raise AssertionError(f"Ledoit-Wolf shrinkage out of range: {lin_fit.shrinkage}")
    pred = predict_mu_linear_map(lin_fit, lin_pre["0"])
    err = np.linalg.norm(pred - lin_post["0"])
    naive = np.linalg.norm(lin_pre["0"] - lin_post["0"])
    if err > naive:
        raise AssertionError(f"shrunk linear map worse than identity: {err} vs {naive}")

    pair_x, pair_y, pair_g = [], [], []
    for sid in range(30):
        xp = rng.normal(size=(6, 4))
        yp = xp @ w_true + b_true + rng.normal(scale=0.1, size=(6, 4))
        pair_x.append(xp)
        pair_y.append(yp)
        pair_g.append(np.repeat(str(sid), 6))
    pair_fit = fit_mu_linear_map_from_pairs(
        np.concatenate(pair_x), np.concatenate(pair_y), np.concatenate(pair_g)
    )
    pair_pred = pair_fit.predict(pair_x[0][0])
    if np.linalg.norm(pair_pred - pair_y[0][0]) > np.linalg.norm(pair_x[0][0] - pair_y[0][0]):
        raise AssertionError("cloud mixed linear map worse than identity on paired strides")

    tests = [
        {"family": "nm", "in_fdr": True, "p": 0.01},
        {"family": "nm", "in_fdr": True, "p": 0.04},
        {"family": "nm", "in_fdr": False, "p": 0.001},
        {"family": "pd", "in_fdr": True, "p": 0.02},
    ]
    apply_fdr(tests)
    if not (tests[0]["p_fdr"] <= tests[1]["p_fdr"]):
        raise AssertionError("FDR should preserve order")
    if np.isfinite(tests[2]["p_fdr"]):
        raise AssertionError("supplemental tests must stay out of the FDR adjustment")
    if tests[0]["family"] == tests[3]["family"]:
        raise AssertionError("families leaked")
    print("Self-test passed.")
    print(
        f"  scalar LME slope {fmt_ci(out['slope'], *out['slope_ci'])}, "
        f"in-sample {p_label('p', out['p_insample'])}"
    )
    print(
        f"  scalar LOSO r {fmt_ci(out['r'], *out['r_ci'])}, "
        f"Pearson {p_label('p', out['p'])}, permutation {p_label('p', out['p_perm'])}"
    )
    print(
        f"  4D in-sample LRT {p_label('p', lat['p_insample'])}, "
        f"LOSO r {fmt_ci(lat['r'], *lat['r_ci'])}, "
        f"Pearson {p_label('p', lat['p'])}, permutation {p_label('p', lat['p_perm'])}"
    )
    print(f"  latent delta/person SD z0={fmt_num(chg[0]['delta_over_sd'], 3)}, RMS {fmt_num(rms, 3)}")
    print(f"  Ledoit-Wolf shrinkage {fmt_num(lin_fit.shrinkage, 3)}")
    print(f"  cloud mixed linear map: {pair_fit.method}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(sections, n_boot, train_ablations, n_perm=N_PERM):
    import matplotlib.pyplot as plt
    import torch
    from sklearn.decomposition import PCA
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    import utilsGDI as uGDI
    import utilsModels as uModels
    import utilsNeuroMuscular as uNM
    import utilsSurgery as uSurgery
    import utilsTraining as uTraining
    from utilsUniversalDatasets import (
        compute_normalization_with_subtalar_override,
        makeDataset,
        makeDataset_noWeighting,
        makeDataset_no_split,
        makeDataset_no_split_multiple,
    )

    plt.show = lambda *args, **kwargs: None

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log = []

    def say(message=""):
        print(message)
        log.append(message)

    data_root = r"C:\Users\MoBL2\DATA\CleanedStrides"
    paths = {
        "bertaux_healthy": os.path.join(data_root, "Bertaux_healthy"),
        "criekinge_healthy": os.path.join(data_root, "Criekinge_healthy"),
        "meyns_healthy": os.path.join(data_root, "Meyns_healthy"),
        "opencap_healthy": os.path.join(data_root, "OpenCap_healthy"),
        "bertaux_hoa": os.path.join(data_root, "Bertaux_HOA"),
        "criekinge_stroke": os.path.join(data_root, "Criekinge_stroke"),
        "meyns_cp": os.path.join(data_root, "Meyns_CP"),
        "niu_elderly": os.path.join(data_root, "Niu_elderly"),
        "koa": os.path.join(data_root, "GaitRetraining_KOA"),
        "dm": os.path.join(data_root, "OpenCap_DM"),
        "nm": os.path.join(data_root, "OpenCap_NM"),
        "fshd": os.path.join(data_root, "OpenCap_FSHD"),
        "pd": os.path.join(data_root, "Boari_PD"),
        "nmd_ctl": os.path.join(data_root, "OpenCap_NMD_CTL"),
        "nmd_dm": os.path.join(data_root, "OpenCap_NMD_DM"),
        "nmd_fshd": os.path.join(data_root, "OpenCap_NMD_FSHD"),
    }
    missing = [p for p in paths.values() if not os.path.isdir(p)]
    if missing:
        raise FileNotFoundError("Missing dataset folders:\n" + "\n".join(missing))

    all_angles = [
        "time",
        "pelvis_tilt", "pelvis_list", "pelvis_rotation",
        "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
        "knee_angle_ips", "ankle_angle_ips", "subtalar_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
        "knee_angle_contra", "ankle_angle_contra", "subtalar_angle_contra",
        "lumbar_extension", "lumbar_bending", "lumbar_rotation",
        "arm_add_ips", "arm_flex_ips", "arm_rot_ips", "elbow_flex_ips", "pro_sup_ips",
        "arm_add_contra", "arm_flex_contra", "arm_rot_contra", "elbow_flex_contra", "pro_sup_contra",
    ]
    all_angles_no_ankle = [
        "time",
        "pelvis_tilt", "pelvis_list", "pelvis_rotation",
        "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
        "knee_angle_ips", "ankle_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
        "knee_angle_contra", "ankle_angle_contra",
        "lumbar_extension", "lumbar_bending", "lumbar_rotation",
        "arm_add_ips", "arm_flex_ips", "arm_rot_ips", "elbow_flex_ips", "pro_sup_ips",
        "arm_add_contra", "arm_flex_contra", "arm_rot_contra", "elbow_flex_contra", "pro_sup_contra",
    ]
    lower_limb_angles = [
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
        "knee_angle_ips", "ankle_angle_ips",
    ]
    # Joint list used to build the surgery loaders in test.py. Joints outside
    # this list are present but zeroed, which is how that script fed the VAE.
    surgery_joint_list = [
        "pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips", "knee_angle_ips", "ankle_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra", "knee_angle_contra", "ankle_angle_contra",
    ]
    training_datasets = [
        paths["bertaux_healthy"], paths["criekinge_healthy"], paths["meyns_healthy"], paths["opencap_healthy"],
        paths["bertaux_hoa"], paths["criekinge_stroke"], paths["meyns_cp"], paths["niu_elderly"], paths["koa"],
    ]
    training_datasets_without_opencap = [p for p in training_datasets if p != paths["opencap_healthy"]]
    healthy_datasets = [
        paths["bertaux_healthy"], paths["criekinge_healthy"], paths["meyns_healthy"], paths["opencap_healthy"],
    ]
    batch_size = 64
    time_steps = 24
    input_dim = len(all_angles) * time_steps
    hidden_layers = [256, 128]
    alpha, beta, gamma = 8, 1, 1
    paper_scale = (alpha, beta, gamma, "MAE")

    say(f"Device: {device}")
    say("Loading datasets...")
    train_healthy, _ = makeDataset_noWeighting(healthy_datasets, all_angles, batch_size=batch_size)
    train_opencap, val_opencap = makeDataset_noWeighting([paths["opencap_healthy"]], all_angles, batch_size=batch_size)
    train_all, _ = makeDataset_noWeighting(training_datasets, all_angles, batch_size=batch_size)
    _, val_no_opencap = makeDataset_noWeighting(training_datasets_without_opencap, all_angles, batch_size=batch_size)
    train_surgery, val_surgery = makeDataset_noWeighting(
        [paths["bertaux_hoa"]], surgery_joint_list, batch_size=batch_size
    )
    loader_nm = makeDataset_no_split(paths["nm"], all_angles)
    # DM and FSHD reconstruction include the original held-out visits and the
    # added OpenCap visits. Those added visits stay out of foundation training.
    loader_dm = makeDataset_no_split_multiple([paths["dm"], paths["nmd_dm"]], all_angles)
    loader_fshd = makeDataset_no_split_multiple([paths["fshd"], paths["nmd_fshd"]], all_angles)
    loader_pd = makeDataset_no_split(paths["pd"], all_angles)
    loader_nmd_ctl = makeDataset_no_split(paths["nmd_ctl"], all_angles)
    loader_nmd_disease = makeDataset_no_split_multiple(
        [paths["nmd_dm"], paths["nmd_fshd"]], all_angles
    )

    say("Computing the unimpaired normalization used by the paper model...")
    mean, std = compute_normalization_with_subtalar_override(train_healthy, train_opencap, all_angles)
    mean = mean.float().to(device)
    std = std.float().to(device)
    std = torch.where(std == 0, torch.full_like(std, 1e-6), std)
    mean_np = mean.detach().cpu().numpy()
    std_np = std.detach().cpu().numpy()

    # Stored kinematics are radians and meters. Report angles in degrees and translations in cm.
    hip = all_angles.index("hip_flexion_ips")
    tx = all_angles.index("pelvis_tx")
    sample = next(iter(train_healthy))["features"].numpy()
    angle_scale = 180.0 / np.pi if np.nanmedian(np.abs(sample[:, :, hip])) < 3.0 else 1.0
    trans_scale = 100.0 if np.nanmax(np.abs(sample[:, :, tx])) < 20.0 else 1.0
    angle_unit = "deg" if angle_scale != 1.0 else "stored units"
    trans_unit = "cm" if trans_scale == 100.0 else "stored units"
    say(f"Angle report unit: {angle_unit}. Translation report unit: {trans_unit}.")

    translation_names = {"pelvis_tx", "pelvis_ty", "pelvis_tz"}
    angle_idx = [
        i for i, name in enumerate(all_angles)
        if name != "time" and name not in translation_names
    ]
    trans_idx = [all_angles.index(name) for name in ("pelvis_tx", "pelvis_ty", "pelvis_tz")]
    lower_idx = [all_angles.index(name) for name in lower_limb_angles]

    def make_vae():
        model = uModels.VariationalAutoEncoder(
            input_dim, hidden_layers, Z_DIMS, dropout=0.1,
            num_masked=0, timepoint_mask=0, use_gs_regressor=True,
            normalize=(mean, std),
        ).to(device)
        return model

    def load_vae(path):
        model = make_vae()
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model

    paper_path = os.path.join(ROOT, "saved_models_finegrain", "vae_model_ve113tap.pth")
    if not os.path.isfile(paper_path):
        paper_path = os.path.join(ROOT, "Final_model_VAE", "vae_model_mu16.pth")
    if not os.path.isfile(paper_path):
        raise FileNotFoundError("Paper VAE checkpoint was not found.")
    say(f"Loading paper VAE: {paper_path}")
    paper_model = load_vae(paper_path)

    class PCADecoder(torch.nn.Module):
        """Differentiable inverse PCA: x = z @ components_ + mean_ (normalized space)."""

        def __init__(self, pca_model):
            super().__init__()
            self.register_buffer(
                "components",
                torch.tensor(np.asarray(pca_model.components_, dtype=np.float32)),
            )
            self.register_buffer(
                "pca_mean",
                torch.tensor(np.asarray(pca_model.mean_, dtype=np.float32)),
            )

        def forward(self, z):
            return z @ self.components.to(dtype=z.dtype) + self.pca_mean.to(dtype=z.dtype)

    class PCAEncoder(torch.nn.Module):
        """16-component PCA in the same normalized stride space as GaitEncoder."""

        def __init__(self, pca_model, norm_mean, norm_std):
            super().__init__()
            self.pca_model = pca_model
            self.decoder = PCADecoder(pca_model)
            self.register_buffer("normalize_mean", norm_mean.detach().float().cpu())
            self.register_buffer("normalize_std", norm_std.detach().float().cpu())

        def forward(self, x, use_reparam=False):
            raw = x.detach().float().cpu().numpy()
            norm = (raw - self.normalize_mean.cpu().numpy()) / self.normalize_std.cpu().numpy()
            scores = self.pca_model.transform(norm.reshape(raw.shape[0], -1)).astype(np.float32)
            recon = self.pca_model.inverse_transform(scores).reshape(raw.shape)
            recon = recon * self.normalize_std.cpu().numpy() + self.normalize_mean.cpu().numpy()
            mu = torch.tensor(scores, device=x.device, dtype=x.dtype)
            recon_t = torch.tensor(recon, device=x.device, dtype=x.dtype)
            return recon_t, mu, mu, torch.zeros_like(mu), torch.zeros(mu.shape[0], device=x.device, dtype=x.dtype)

    def fit_pca(rows, description):
        rows = np.asarray(rows, dtype=np.float64)
        fitted = PCA(n_components=Z_DIMS, random_state=SEED).fit(rows)
        encoder = PCAEncoder(fitted, mean, std).to(device)
        encoder.eval()
        say(
            f"PCA variance explained by 16 components ({description}): "
            f"{100 * fitted.explained_variance_ratio_.sum():.1f}% "
            f"(n={rows.shape[0]} strides)."
        )
        return encoder

    say("Fitting 16D PCA on unimpaired training strides...")
    pca_rows = []
    for batch in train_healthy:
        feats = batch["features"].numpy()
        for i, meta in enumerate(batch["metadata"]):
            if meta["subjectTags"] == "['healthy']":
                norm = (feats[i] - mean_np) / std_np
                pca_rows.append(norm.reshape(-1))
    pca_model = fit_pca(pca_rows, "unimpaired training strides")

    # Same subjects as GaitEncoder and the deep-learning ablations: the 70%
    # patient split of the foundation datasets. Each training stride is used
    # once, in dataset order, so the fit does not depend on loader shuffle.
    say("Fitting 16D PCA on the GaitEncoder training cohort...")
    cohort_feats = np.asarray(train_all.dataset.features, dtype=np.float64)
    cohort_norm = (cohort_feats - mean_np) / std_np
    pca_cohort_model = fit_pca(
        cohort_norm.reshape(cohort_norm.shape[0], -1),
        "GaitEncoder training cohort",
    )

    supplemental_dir = os.path.join(ROOT, "saved_models_supplemental")
    os.makedirs(supplemental_dir, exist_ok=True)
    ablated_path = os.path.join(supplemental_dir, "vae_z16_gait_speed_ablated.pth")
    ae_path = os.path.join(supplemental_dir, "ae_z16_plain.pth")

    def train_ablated_vae(save_path):
        say(f"Training gait-speed-ablated VAE -> {save_path}")
        weighted_train, _ = makeDataset(training_datasets, all_angles, batch_size=batch_size)
        model = make_vae()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-6)
        # gamma = 0 removes the gait-speed term. KL remains.
        uTraining.train_vae_save_best(
            model, optimizer, weighted_train, val_no_opencap, device,
            len(all_angles), time_steps, 400, (alpha, 1, 0, "MAE"), save_path,
        )
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        model.eval()
        return model

    def train_plain_ae(save_path):
        say(f"Training plain autoencoder (reconstruction only) -> {save_path}")
        weighted_train, _ = makeDataset(training_datasets, all_angles, batch_size=batch_size)
        model = make_vae()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-6)
        best = np.inf
        best_epoch = 0
        for epoch in range(400):
            model.train()
            for batch in weighted_train:
                data = batch["features"].float().to(device)
                mask = batch["mask"].to(device)
                optimizer.zero_grad()
                recon, _, _, _, _ = model(data, use_reparam=False)
                loss = alpha * uModels.Recon_loss(recon, data, mask, loss_type="MAE")
                loss.backward()
                optimizer.step()
            model.eval()
            total, n_batches = 0.0, 0
            with torch.no_grad():
                for batch in val_no_opencap:
                    data = batch["features"].float().to(device)
                    mask = batch["mask"].to(device)
                    recon, _, _, _, _ = model(data, use_reparam=False)
                    total += uModels.Recon_loss(recon, data, mask, loss_type="MAE").item()
                    n_batches += 1
            val_loss = total / max(n_batches, 1)
            if val_loss < best:
                best = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)
            if (epoch + 1) % 5 == 0:
                say(f"  epoch {epoch + 1}: val recon {val_loss:.4f}")
            if epoch - best_epoch > 30:
                say("  early stop: no validation improvement for 30 epochs.")
                break
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        model.eval()
        return model

    if os.path.isfile(ablated_path):
        say(f"Loading gait-speed-ablated VAE: {ablated_path}")
        ablated_model = load_vae(ablated_path)
    elif train_ablations:
        ablated_model = train_ablated_vae(ablated_path)
    else:
        raise FileNotFoundError(f"Missing {ablated_path}. Re-run without --skip-ablation-train.")

    if os.path.isfile(ae_path):
        say(f"Loading plain autoencoder: {ae_path}")
        ae_model = load_vae(ae_path)
    elif train_ablations:
        ae_model = train_plain_ae(ae_path)
    else:
        raise FileNotFoundError(f"Missing {ae_path}. Re-run without --skip-ablation-train.")

    models = [
        ("GaitEncoder", paper_model, False),
        ("PCA-16 unimpaired", pca_model, True),
        ("PCA-16 training cohort", pca_cohort_model, True),
        ("VAE gait-speed ablated", ablated_model, True),
        ("AE-16 plain", ae_model, True),
    ]

    def reference_cloud(model, loader, high_performing):
        return uTraining.healthy_mu_values(
            model, loader, device, filter_by_gait_speed=high_performing
        )

    def fit_mahalanobis(reference):
        reference = np.asarray(reference, dtype=float)
        center = reference.mean(axis=0)
        cov = np.cov(reference, rowvar=False)
        return center, np.linalg.pinv(cov), reference.shape[1]

    def dmu_value(sample, center, inv_cov, dim):
        distance = mahalanobis(np.asarray(sample, dtype=float).ravel(), center, inv_cov)
        return (distance ** 2) / dim

    def patient_mean_dmu(stride_dict, reference):
        center, inv_cov, dim = fit_mahalanobis(reference)
        scores = {}
        for pid, entries in stride_dict.items():
            mus = [entry[0] for entry in entries]
            if not mus:
                continue
            scores[str(pid)] = float(np.mean([dmu_value(mu, center, inv_cov, dim) for mu in mus]))
        return scores

    def participant_mae(model, loader, channels, scale):
        """Participant-level mean absolute error on the requested channels."""
        sums = defaultdict(float)
        counts = defaultdict(int)
        model.eval()
        channels = np.asarray(channels, dtype=int)
        with torch.no_grad():
            for batch in loader:
                data = batch["features"].float().to(device)
                recon = model(data, use_reparam=False)[0].detach().cpu().numpy()
                raw = data.detach().cpu().numpy()
                mask = batch["mask"].detach().cpu().numpy()
                err = np.abs(recon - raw)
                for i, meta in enumerate(batch["metadata"]):
                    valid = channels[mask[i, channels] > 0.5]
                    if valid.size == 0:
                        continue
                    pid = str(meta["patientId"])
                    sums[pid] += float(err[i][:, valid].sum())
                    counts[pid] += int(err[i][:, valid].size)
        values = np.array([sums[pid] / counts[pid] for pid in counts], dtype=float) * scale
        return values

    tests = []

    def add_test(**kwargs):
        kwargs.setdefault("in_fdr", not kwargs.get("supplemental", False))
        kwargs.setdefault("p_fdr", np.nan)
        tests.append(kwargs)

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    if "recon" in sections:
        say("")
        say("=" * 72)
        say("Reconstruction")
        say("Participant-level mean absolute error. Angles exclude time and pelvis translations.")
        say("Myotonic dystrophy and FSHD include the original held-out visits and the added OpenCap visits.")
        cohorts = [
            ("Training, in distribution", train_all),
            ("Validation, in distribution", val_no_opencap),
            ("Myotonic dystrophy (held out)", loader_dm),
            ("FSHD (held out)", loader_fshd),
            ("Parkinson's disease (held out)", loader_pd),
        ]
        for model_name, model, supplemental in models:
            say("")
            say(f"--- {model_name} ---")
            for cohort_name, loader in cohorts:
                angles = participant_mae(model, loader, angle_idx, angle_scale)
                trans = participant_mae(model, loader, trans_idx, trans_scale)
                a_mean, a_lo, a_hi, a_sd, n = mean_ci(angles)
                t_mean, t_lo, t_hi, t_sd, _ = mean_ci(trans)
                say(
                    f"  {cohort_name}: angles {fmt_ci(a_mean, a_lo, a_hi)} {angle_unit}, "
                    f"SD {fmt_num(a_sd)}; translations {fmt_ci(t_mean, t_lo, t_hi)} {trans_unit}, "
                    f"SD {fmt_num(t_sd)}; n={n}"
                )
                add_test(
                    family="reconstruction", supplemental=supplemental, in_fdr=False,
                    model=model_name, analysis=f"reconstruction angles, {cohort_name}",
                    estimate=a_mean, ci=(a_lo, a_hi), sd=a_sd, n=n, p=np.nan,
                    notes=angle_unit,
                )
                add_test(
                    family="reconstruction", supplemental=supplemental, in_fdr=False,
                    model=model_name, analysis=f"reconstruction translations, {cohort_name}",
                    estimate=t_mean, ci=(t_lo, t_hi), sd=t_sd, n=n, p=np.nan,
                    notes=trans_unit,
                )

    # ------------------------------------------------------------------
    # Neuromuscular classification and DMU
    # ------------------------------------------------------------------
    if "nm" in sections:
        say("")
        say("=" * 72)
        say("Neuromuscular disease")
        say("Two-sided Student t-tests. McNemar tests use a continuity correction.")
        say("FDR is Benjamini-Hochberg across the GaitEncoder and SVD tests only.")

        def merge_subject_dicts(*parts):
            merged = {}
            seen = set()
            for part in parts:
                for pid, value in part.items():
                    token = str(pid)
                    if token in seen:
                        raise RuntimeError(f"Duplicate neuromuscular patient {token}")
                    seen.add(token)
                    merged[pid] = value
            return merged

        def subjects_with_finite_feature(subject_dicts, feature_key):
            filtered = []
            for label, subjects in subject_dicts:
                kept = {}
                for pid, sample in subjects.items():
                    values = np.asarray(sample.get(feature_key, np.nan), dtype=float).ravel()
                    if values.size and np.all(np.isfinite(values)):
                        kept[pid] = sample
                filtered.append((label, kept))
            return filtered

        def svm_predict(subject_dicts, feature_key, label_map):
            X, y, pids = [], [], []
            for label, subjects in subject_dicts:
                for pid, sample in subjects.items():
                    X.append(np.asarray(sample[feature_key], dtype=float))
                    y.append(label_map[label])
                    pids.append(str(pid))
            X = np.asarray(X)
            y = np.asarray(y)
            pids = np.asarray(pids)
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            rows = []
            for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
                clf = SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced")
                clf.fit(X[train_idx], y[train_idx])
                pred = clf.predict(X[test_idx])
                for pid, yt, yp in zip(pids[test_idx], y[test_idx], pred):
                    rows.append({"pid": pid, "fold": fold, "y_true": int(yt), "y_pred": int(yp)})
            frame = pd.DataFrame(rows).sort_values("pid").reset_index(drop=True)
            score = float(balanced_accuracy_score(frame.y_true, frame.y_pred))
            return score, frame

        def add_group_test(model_name, supplemental, analysis, control, disease, disease_name):
            report = two_sample_t(list(control.values()), list(disease.values()))
            say(
                f"  {analysis}: {disease_name} - control = {fmt_ci(report['diff'], *report['diff_ci'])}; "
                f"t({report['df']})={fmt_num(report['t'])}, unadjusted {p_label('p', report['p'])}; "
                f"d={fmt_ci(report['d'], *report['d_ci'])}"
            )
            say(
                f"    control {fmt_ci(report['control_mean'], *report['control_ci'])} "
                f"(SD {fmt_num(report['control_sd'])}, n={report['n_control']}); "
                f"{disease_name} {fmt_ci(report['disease_mean'], *report['disease_ci'])} "
                f"(SD {fmt_num(report['disease_sd'])}, n={report['n_disease']})"
            )
            add_test(
                family="nm", supplemental=supplemental, model=model_name, analysis=analysis,
                estimate=report["diff"], ci=report["diff_ci"], statistic=report["t"],
                stat_name="t", df=report["df"], p=report["p"], effect=report["d"],
                effect_ci=report["d_ci"], n=report["n_control"] + report["n_disease"],
                notes="two-sided Student t; d uses the average of the two variances",
            )
            return report

        nm_comparisons = {}
        for model_name, model, supplemental in models:
            say("")
            say(f"--- {model_name} zero-shot ---")
            video_features = os.path.join(paths["nm"], "video_features.csv")
            healthy, fshd, dm = uNM.get_NM_mu_values(
                model, loader_nm, val_opencap, device, add_meta=video_features
            )
            healthy_new, fshd_new, dm_new = uNM.get_NM_mu_values(
                model, loader_nmd_disease, loader_nmd_ctl, device, add_meta=video_features
            )
            healthy = merge_subject_dicts(healthy, healthy_new)
            fshd = merge_subject_dicts(fshd, fshd_new)
            dm = merge_subject_dicts(dm, dm_new)
            ref = reference_cloud(model, train_healthy, high_performing=True)
            h_s, f_s, d_s = uNM.get_NM_mu_strides(model, loader_nm, val_opencap, device, add_meta=None)
            h_new, f_new, d_new = uNM.get_NM_mu_strides(
                model, loader_nmd_disease, loader_nmd_ctl, device, add_meta=None
            )
            h_s = merge_subject_dicts(h_s, h_new)
            f_s = merge_subject_dicts(f_s, f_new)
            d_s = merge_subject_dicts(d_s, d_new)
            control_dmu = patient_mean_dmu(h_s, ref)
            dm_dmu = patient_mean_dmu(d_s, ref)
            fshd_dmu = patient_mean_dmu(f_s, ref)
            add_group_test(model_name, supplemental, "zero-shot DMU, myotonic dystrophy vs control", control_dmu, dm_dmu, "DM")
            add_group_test(model_name, supplemental, "zero-shot DMU, FSHD vs control", control_dmu, fshd_dmu, "FSHD")

            for disease_name, disease_dict, label_map, class_names in (
                ("DM", dm, {"Healthy": 0, "DM": 1}, ["Healthy", "DM"]),
                ("FSHD", fshd, {"Healthy": 0, "FSHD": 1}, ["Healthy", "FSHD"]),
            ):
                subject_dicts = [("Healthy", healthy), (disease_name, disease_dict)]
                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                # New holdouts have no video-feature rows, so those SVMs stay on
                # the subjects whose engineered features are finite.
                acc_gait, df_gait = svm_predict(
                    subjects_with_finite_feature(subject_dicts, "10mwt_features"),
                    "10mwt_features", label_map,
                )
                acc_multi, df_multi = svm_predict(
                    subjects_with_finite_feature(subject_dicts, "parker_features"),
                    "parker_features", label_map,
                )
                acc_z, df_z = svm_predict(subject_dicts, "mu", label_map)
                for label, acc, frame in (
                    ("hand-engineered gait", acc_gait, df_gait),
                    ("nine-activity features", acc_multi, df_multi),
                    ("zero-shot latent", acc_z, df_z),
                ):
                    bal, lo, hi = balanced_accuracy_ci(frame.y_true, frame.y_pred, n_boot=n_boot, seed=SEED)
                    say(f"  {disease_name} balanced accuracy, {label}: {fmt_ci(bal, lo, hi)} (point from CV {acc:.3f})")
                    add_test(
                        family="nm", supplemental=True, in_fdr=False, model=model_name,
                        analysis=f"{disease_name} balanced accuracy, {label}",
                        estimate=bal, ci=(lo, hi), p=np.nan, n=len(frame),
                        notes="subject bootstrap CI of 5-fold balanced accuracy; not an FDR test",
                    )
                nm_comparisons[(model_name, disease_name)] = {
                    "supplemental": supplemental,
                    "gait": df_gait,
                    "multi": df_multi,
                    "zero": df_z,
                    "dicts": subject_dicts,
                    "label_map": label_map,
                    "class_names": class_names,
                }

        # Paper linear baseline (SVD / single-vector decomposition), included in the NM family.
        say("")
        say("--- SVD 16 (paper linear baseline) ---")
        components, _ = uGDI.get_top_eigenvectors(
            train_healthy, all_angles, all_angles_no_ankle, num_vectors=Z_DIMS
        )
        h_svd, f_svd, d_svd = uNM.get_NM_svd_strides(
            components, loader_nm, val_opencap, all_angles, all_angles_no_ankle
        )
        h_svd_new, f_svd_new, d_svd_new = uNM.get_NM_svd_strides(
            components, loader_nmd_disease, loader_nmd_ctl, all_angles, all_angles_no_ankle
        )
        h_svd = merge_subject_dicts(h_svd, h_svd_new)
        f_svd = merge_subject_dicts(f_svd, f_svd_new)
        d_svd = merge_subject_dicts(d_svd, d_svd_new)
        ref_svd = uTraining.healthy_svd_values(components, train_healthy, all_angles, all_angles_no_ankle)
        add_group_test(
            "SVD-16", False, "SVD distance, myotonic dystrophy vs control",
            patient_mean_dmu(h_svd, ref_svd), patient_mean_dmu(d_svd, ref_svd), "DM",
        )
        add_group_test(
            "SVD-16", False, "SVD distance, FSHD vs control",
            patient_mean_dmu(h_svd, ref_svd), patient_mean_dmu(f_svd, ref_svd), "FSHD",
        )

        say("")
        say("--- GaitEncoder fine-tuned DMU and classifiers ---")
        checkpoint_dir = os.path.join("models", "neuromuscular")
        os.makedirs(checkpoint_dir, exist_ok=True)
        finetune_sets = (
            (
                "DM",
                [paths["dm"], paths["nmd_dm"], paths["opencap_healthy"], paths["nmd_ctl"]],
                "DM",
                "NM_finetune_Healthy_DM",
            ),
            (
                "FSHD",
                [paths["fshd"], paths["nmd_fshd"], paths["opencap_healthy"], paths["nmd_ctl"]],
                "FSHD",
                "NM_finetune_Healthy_FSHD",
            ),
        )
        for disease_name, dataset_paths, tag, final_name in finetune_sets:
            pack = nm_comparisons[("GaitEncoder", disease_name)]
            classifier = uModels.LinearClassifier(Z_DIMS, 2).to(device)
            class_mapping = {"['healthy']": 0, f"['{tag}']": 1}
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            acc_ft, df_ft, fold_records = uNM.run_finetune_and_svm_on_mu(
                pack["dicts"], label_map=pack["label_map"], class_names=pack["class_names"],
                dataset_paths=dataset_paths, joint_names=all_angles,
                vae=paper_model, classifier=classifier, device=device,
                numJoints=len(all_angles), time_steps=time_steps, num_epochs=64,
                scale_cache=paper_scale,
                save_base_path=os.path.join(checkpoint_dir, f"{final_name}_nmdholdout"),
                batch_size=batch_size, val_loader_OpenCap=val_opencap, feature_key="mu",
                delta=1, use_class_loss=True, class_mapping=class_mapping,
                reference_loader=train_opencap, return_leftout_strides=True,
            )
            df_ft = df_ft.sort_values("pid").reset_index(drop=True)
            bal, lo, hi = balanced_accuracy_ci(df_ft.y_true, df_ft.y_pred, n_boot=n_boot, seed=SEED)
            say(f"  {disease_name} balanced accuracy, fine-tuned latent: {fmt_ci(bal, lo, hi)} (point from CV {acc_ft:.3f})")
            add_test(
                family="nm", supplemental=True, in_fdr=False, model="GaitEncoder",
                analysis=f"{disease_name} balanced accuracy, fine-tuned latent",
                estimate=bal, ci=(lo, hi), p=np.nan, n=len(df_ft),
                notes="subject bootstrap CI of 5-fold left-out subjects; inference is the McNemar test",
            )
            pack["fine"] = df_ft

            control_scores = {}
            disease_scores = {}
            for record in fold_records:
                held_control = patient_mean_dmu(record["healthy_strides"], record["reference"])
                held_disease = patient_mean_dmu(record["disease_strides"], record["reference"])
                repeated = (set(control_scores) & set(held_control)) or (set(disease_scores) & set(held_disease))
                if repeated:
                    raise RuntimeError(f"{disease_name} subject was scored in more than one fine-tune fold")
                control_scores.update(held_control)
                disease_scores.update(held_disease)
            scored = set(control_scores) | set(disease_scores)
            expected = set(df_ft["pid"].astype(str))
            if scored != expected:
                raise RuntimeError(
                    f"{disease_name} fine-tuned DMU subjects do not match the 5-fold left-out cohort"
                )
            add_group_test(
                "GaitEncoder", False,
                f"fine-tuned DMU, {disease_name} vs control",
                control_scores,
                disease_scores,
                disease_name,
            )

        def mcnemar_pair(model_name, supplemental, disease_name, contrast, base_df, other_df):
            base_df = base_df.copy()
            other_df = other_df.copy()
            base_df["pid"] = base_df["pid"].astype(str)
            other_df["pid"] = other_df["pid"].astype(str)
            shared = sorted(set(base_df["pid"]) & set(other_df["pid"]))
            base_df = base_df[base_df.pid.isin(shared)].sort_values("pid").reset_index(drop=True)
            other_df = other_df[other_df.pid.isin(shared)].sort_values("pid").reset_index(drop=True)
            if not np.array_equal(base_df.pid.to_numpy(), other_df.pid.to_numpy()):
                raise RuntimeError(f"McNemar pid mismatch for {disease_name}: {contrast}")
            if not np.array_equal(base_df.y_true.to_numpy(), other_df.y_true.to_numpy()):
                raise RuntimeError(f"McNemar label mismatch for {disease_name}: {contrast}")
            base_ok = base_df.y_pred.to_numpy() == base_df.y_true.to_numpy()
            other_ok = other_df.y_pred.to_numpy() == other_df.y_true.to_numpy()
            report = mcnemar_report(base_ok, other_ok)
            say(
                f"  {disease_name} McNemar, {contrast}: accuracy difference "
                f"{fmt_ci(report['acc_diff'], *report['acc_diff_ci'])}; "
                f"chi2={fmt_num(report['statistic'])}, unadjusted {p_label('p', report['p'])}"
            )
            add_test(
                family="nm", supplemental=supplemental, model=model_name,
                analysis=f"{disease_name} McNemar, {contrast}",
                estimate=report["acc_diff"], ci=report["acc_diff_ci"],
                statistic=report["statistic"], stat_name="chi2", df=1, p=report["p"],
                n=report["n"], notes="two-sided McNemar with continuity correction; difference is the second classifier minus gait features",
            )

        for disease_name in ("DM", "FSHD"):
            pack = nm_comparisons[("GaitEncoder", disease_name)]
            mcnemar_pair("GaitEncoder", False, disease_name, "nine-activity vs gait features", pack["gait"], pack["multi"])
            mcnemar_pair("GaitEncoder", False, disease_name, "zero-shot latent vs gait features", pack["gait"], pack["zero"])
            mcnemar_pair("GaitEncoder", False, disease_name, "fine-tuned latent vs gait features", pack["gait"], pack["fine"])
            for model_name, _, supplemental in models:
                if model_name == "GaitEncoder":
                    continue
                other = nm_comparisons[(model_name, disease_name)]
                mcnemar_pair(model_name, True, disease_name, "zero-shot latent vs gait features", pack["gait"], other["zero"])

    # ------------------------------------------------------------------
    # Parkinson's mixed models
    # ------------------------------------------------------------------
    if "pd" in sections:
        say("")
        say("=" * 72)
        say("Parkinson's disease")
        say("Linear mixed model with a random subject intercept. On- and off-medication")
        say("visits are repeated measures. LOSO holds out both visits of one subject.")
        say("FDR uses the two-sided Pearson p-value of the LOSO correlation.")
        say("A subject bootstrap supplies the 95% interval for that r.")
        say("A subject-level UPDRS permutation of the same LOSO pipeline is also reported.")
        say(f"Each test uses {n_perm} permutations.")
        say("FDR is Benjamini-Hochberg across the eight GaitEncoder tests (2 representations x 4 scores).")
        metadata = pd.read_excel(os.path.join(paths["pd"], "Metadata.xlsx"))
        metadata["ID"] = metadata["ID"].astype(str)
        outcomes = ["UPDRS-II", "UPDRS-III", "UPDRS-II - walking", "UPDRS-III - walking"]

        def updrs_value(row, state, outcome):
            column = f"{state.upper()} - {outcome}"
            if column not in row.index:
                return np.nan
            value = row[column]
            if isinstance(value, str) and value.strip() in {"", "-"}:
                return np.nan
            return pd.to_numeric(value, errors="coerce")

        for model_name, model, supplemental in models:
            say("")
            say(f"--- {model_name} ---")
            strides = uNM_prepost_strides(model, loader_pd, device)
            ref = reference_cloud(model, train_healthy, high_performing=True)
            center, inv_cov, dim = fit_mahalanobis(ref)
            records = []
            for pid, states in strides.items():
                meta_row = metadata[metadata["ID"] == str(pid)]
                if meta_row.empty:
                    say(f"  warning: no UPDRS metadata for {pid}")
                    continue
                meta_row = meta_row.iloc[0]
                for state, mus in states.items():
                    if len(mus) == 0:
                        continue
                    mu_bar = np.mean(np.stack(mus, axis=0), axis=0)
                    dmu = float(np.mean([dmu_value(mu, center, inv_cov, dim) for mu in mus]))
                    record = {
                        "subject": str(pid),
                        "state": state,
                        "dmu": dmu,
                        **{f"z{i}": float(mu_bar[i]) for i in range(mu_bar.shape[0])},
                    }
                    for outcome in outcomes:
                        record[outcome] = updrs_value(meta_row, state, outcome)
                    records.append(record)
            frame = pd.DataFrame(records)
            z_cols = [c for c in frame.columns if c.startswith("z")]
            n_both = int(frame.groupby("subject")["state"].nunique().ge(2).sum())
            say(f"  observations={len(frame)}, subjects={frame['subject'].nunique()}, both medication states={n_both}")
            specs = [("DMU", ["dmu"], False), ("latent", z_cols, True)]
            for spec_name, cols, standardize in specs:
                for outcome in outcomes:
                    say(f"  {outcome} ~ {spec_name}: LOSO fit and {n_perm} subject permutations...")
                    result = parkinsons_lme(
                        frame, outcome, cols, standardize=standardize,
                        n_boot=n_boot, n_perm=n_perm, seed=SEED,
                    )
                    if spec_name == "DMU":
                        say(
                            f"  {outcome} ~ DMU [{result['method']}]: in-sample slope "
                            f"{fmt_ci(result['slope'], *result['slope_ci'])} "
                            f"({result['stat_name']}={fmt_num(result['stat'])}, "
                            f"df={result['df']}, in-sample {p_label('p', result['p_insample'])})"
                        )
                    else:
                        say(
                            f"  {outcome} ~ latent [{result['method']}]: in-sample "
                            f"{result['stat_name']}({result['df']})={fmt_num(result['stat'])}, "
                            f"in-sample {p_label('p', result['p_insample'])}"
                        )
                    say(
                        f"    LOSO r {fmt_ci(result['r'], *result['r_ci'])}; "
                        f"Pearson {p_label('p', result['p'])}; "
                        f"subject-permutation {p_label('p', result['p_perm'])} "
                        f"({result['n_perm_finite']} finite / {result['n_perm']} permutations); "
                        f"n_obs={result['n_obs']}, n_subjects={result['n_subjects']}"
                    )
                    add_test(
                        family="pd", supplemental=supplemental, model=model_name,
                        analysis=f"{outcome} ~ {spec_name}",
                        estimate=result["slope"] if spec_name == "DMU" else result["r"],
                        ci=result["slope_ci"] if spec_name == "DMU" else result["r_ci"],
                        statistic=result["stat"], stat_name=result["stat_name"],
                        df=result["df"], p=result["p"], p_insample=result["p_insample"],
                        p_perm=result["p_perm"],
                        effect=result["r"], effect_ci=result["r_ci"], n=result["n_obs"],
                        notes=(
                            f"{result['method']}; random subject intercept; "
                            f"subjects={result['n_subjects']}; "
                            f"p is the two-sided Pearson test of the LOSO correlation; "
                            f"p_perm is a subject-level UPDRS permutation of the LOSO pipeline "
                            f"({result['n_perm_finite']} finite of {result['n_perm']}); "
                            f"in-sample {result['stat_name']} is descriptive"
                        ),
                    )

    # ------------------------------------------------------------------
    # Total hip arthroplasty
    # ------------------------------------------------------------------
    if "surgery" in sections:
        say("")
        say("=" * 72)
        say("Total hip arthroplasty")
        say("Validation paired t-test, two-sided. Training MAE is descriptive.")
        say("Each predicted pre stride is scored by mean absolute error of hip, knee, and ankle")
        say("angles to the nearest actual post stride.")
        say("The personalized predictor is an MLP zTransistor from pre μ to post μ, trained on")
        say("training stride clouds with nearest-post reconstruction loss.")
        say("It is compared with the average surgical effect: the training mean pre-to-post")
        say("kinematic change, added to each pre stride.")
        say("Exploratory: a linear mixed model from pre μ to assigned post μ, with a subject")
        say("random intercept and a slope on mean pre μ. Assignment is nearest-post on the training clouds.")
        say("Latent change / person SD is from μ ~ time + (1|subject) on training patient-mean pre/post vectors.")
        say("Positive difference means the personalized model has lower error than the average surgical effect.")

        def collect_surgery_strides(loader, model):
            pre_x, post_x = defaultdict(list), defaultdict(list)
            pre_mu, post_mu = defaultdict(list), defaultdict(list)
            model.eval()
            with torch.no_grad():
                for batch in loader:
                    feats = batch["features"].float().to(device)
                    mu = model(feats, use_reparam=False)[2].detach().cpu().numpy()
                    raw = feats.detach().cpu().numpy()
                    for i, meta in enumerate(batch["metadata"]):
                        pid = str(meta["patientId"])
                        if not pid.startswith("HOA"):
                            continue
                        state = str(meta["prepost"])
                        if state == "pre":
                            pre_x[pid].append(raw[i])
                            pre_mu[pid].append(mu[i])
                        elif state == "post":
                            post_x[pid].append(raw[i])
                            post_mu[pid].append(mu[i])
            return pre_x, post_x, pre_mu, post_mu

        def surgery_patient_means(pre_x, post_x, pre_mu, post_mu):
            x_pre, x_post, mu_pre, mu_post = {}, {}, {}, {}
            for pid in sorted(set(pre_x) & set(post_x)):
                x_pre[pid] = np.mean(pre_x[pid], axis=0)
                x_post[pid] = np.mean(post_x[pid], axis=0)
                mu_pre[pid] = np.mean(pre_mu[pid], axis=0)
                mu_post[pid] = np.mean(post_mu[pid], axis=0)
            return x_pre, x_post, mu_pre, mu_post

        def decode_mu_rows(model, mu_rows, shape):
            mu_rows = np.asarray(mu_rows, dtype=np.float32)
            if mu_rows.size == 0:
                return np.zeros((0, *shape), dtype=np.float32)
            if mu_rows.ndim == 1:
                mu_rows = mu_rows.reshape(1, -1)
            model.eval()
            with torch.no_grad():
                z = torch.tensor(mu_rows, dtype=torch.float32, device=device)
                flat = model.decoder(z)
                recon = flat.view(mu_rows.shape[0], *shape)
                norm_mean = model.normalize_mean.to(recon.device)
                norm_std = model.normalize_std.to(recon.device)
                recon = recon * norm_std + norm_mean
                return recon.detach().cpu().numpy()

        def nearest_cloud_mae(pred_strides, post_strides):
            """Mean over predicted strides of hip/knee/ankle MAE to the nearest actual post stride."""
            if len(pred_strides) == 0 or len(post_strides) == 0:
                return np.nan
            pred = np.stack(pred_strides, axis=0)
            post = np.stack(post_strides, axis=0)
            pa = pred[:, :, lower_idx]
            po = post[:, :, lower_idx]
            dist = np.abs(pa[:, None] - po[None, :]).mean(axis=(2, 3)) * angle_scale
            return float(np.mean(np.min(dist, axis=1)))

        ztrans_dir = os.path.join(ROOT, "paper_eval_results")
        os.makedirs(ztrans_dir, exist_ok=True)

        for model_name, model, supplemental in models:
            say("")
            say(f"--- {model_name} ---")
            pre_x_tr, post_x_tr, pre_mu_tr, post_mu_tr = collect_surgery_strides(train_surgery, model)
            pre_x_va, post_x_va, pre_mu_va, post_mu_va = collect_surgery_strides(val_surgery, model)
            x_pre_tr, x_post_tr, mu_pre_means, mu_post_means = surgery_patient_means(
                pre_x_tr, post_x_tr, pre_mu_tr, post_mu_tr
            )
            train_ids = sorted(set(x_pre_tr) & set(x_post_tr))
            delta = np.mean([x_post_tr[pid] - x_pre_tr[pid] for pid in train_ids], axis=0)

            if model_name == "GaitEncoder":
                z_path = os.path.join(ROOT, "Final_zTransistor_cloud.pth")
            else:
                slug = model_name.lower().replace(" ", "_")
                z_path = os.path.join(ztrans_dir, f"ztrans_cloud_{slug}.pth")
            ztrans = uModels.Z_to_Zprime(Z_DIMS, hidden_layers=[64], dropout=0.1).to(device)
            if os.path.isfile(z_path):
                ztrans.load_state_dict(torch.load(z_path, map_location=device, weights_only=True))
                say(f"  loaded MLP zTransistor: {z_path}")
            else:
                mu_pre_cloud = {
                    pid: torch.tensor(np.stack(pre_mu_tr[pid], axis=0), dtype=torch.float32)
                    for pid in train_ids if pid in pre_mu_tr and pid in post_x_tr
                }
                x_post_cloud = {
                    pid: torch.tensor(np.stack(post_x_tr[pid], axis=0), dtype=torch.float32)
                    for pid in mu_pre_cloud
                }
                optimizer = torch.optim.Adam(ztrans.parameters(), lr=1e-3)
                uSurgery.train_ztransistor_on_stride_clouds(
                    ztrans, optimizer, model,
                    mu_pre_cloud, x_post_cloud, device,
                    epochs=64, joint_indices=lower_idx, unnormalize=True, verbose=False,
                )
                torch.save(ztrans.state_dict(), z_path)
                say(f"  trained MLP zTransistor: {z_path}")
            ztrans.eval()

            sample_shape = next(iter(post_x_tr.values()))[0].shape
            lin_map = fit_mu_linear_map_cloud(
                pre_mu_tr, post_mu_tr, post_x_tr, train_ids,
                decode_rows=lambda mu, shape=sample_shape: decode_mu_rows(model, mu, shape),
                joint_idx=lower_idx,
                n_iter=4,
            )
            say(f"  fitted exploratory linear mixed μ map: {lin_map.method}")
            mixed_rows, mixed_rms = latent_change_per_person_sd(mu_pre_means, mu_post_means, train_ids)
            ratio_txt = ", ".join(f"z{r['dim']}={fmt_num(r['delta_over_sd'], 3)}" for r in mixed_rows)
            say("  training latent change / person SD (mu ~ time + (1|subject)):")
            say(f"    delta/sd: {ratio_txt}")
            say(f"    RMS |delta/sd| {fmt_num(mixed_rms, 3)}")
            add_test(
                family="surgery", supplemental=supplemental, in_fdr=False,
                model=model_name, analysis="training latent RMS |delta mu| / person SD",
                estimate=mixed_rms, ci=(np.nan, np.nan), p=np.nan, n=len(train_ids),
                notes="RMS of per-dimension mixed-model time effect / random-intercept SD; patient-mean pre/post",
            )
            for row in mixed_rows:
                add_test(
                    family="surgery", supplemental=True, in_fdr=False,
                    model=model_name,
                    analysis=f"training latent z{row['dim']} delta / person SD",
                    estimate=row["delta_over_sd"], ci=(np.nan, np.nan),
                    sd=row["person_sd"], statistic=row["delta"], stat_name="delta mu",
                    p=row["p"], n=len(train_ids),
                    notes=f"{row['method']}; delta_mu={row['delta']:.4g}; person_sd={row['person_sd']:.4g}",
                )

            say("  Stride-level personalization (MAE to nearest actual post stride)")
            for split_name, pre_x, post_x, pre_mu, post_mu, infer in (
                ("Training", pre_x_tr, post_x_tr, pre_mu_tr, post_mu_tr, False),
                ("Validation", pre_x_va, post_x_va, pre_mu_va, post_mu_va, True),
            ):
                average, linear, mlp, oracle = {}, {}, {}, {}
                n_pre, n_post = [], []
                for pid in sorted(set(pre_x) & set(post_x) & set(pre_mu) & set(post_mu)):
                    posts = post_x[pid]
                    pres = pre_x[pid]
                    if len(posts) == 0 or len(pres) == 0:
                        continue
                    shape = posts[0].shape
                    avg_pred = [p + delta for p in pres]
                    lin_mu = np.stack([predict_mu_linear_map(lin_map, mu) for mu in pre_mu[pid]], axis=0)
                    lin_pred = decode_mu_rows(model, lin_mu, shape)
                    with torch.no_grad():
                        z_in = torch.tensor(np.stack(pre_mu[pid], axis=0), dtype=torch.float32, device=device)
                        mlp_mu = ztrans(z_in).detach().cpu().numpy()
                    mlp_pred = decode_mu_rows(model, mlp_mu, shape)
                    oracle_pred = decode_mu_rows(model, np.stack(post_mu[pid], axis=0), shape)
                    average[pid] = nearest_cloud_mae(avg_pred, posts)
                    linear[pid] = nearest_cloud_mae(lin_pred, posts)
                    mlp[pid] = nearest_cloud_mae(mlp_pred, posts)
                    oracle[pid] = nearest_cloud_mae(oracle_pred, posts)
                    n_pre.append(len(pres))
                    n_post.append(len(posts))
                ids = sorted(set(average) & set(linear) & set(mlp) & set(oracle))
                if not ids:
                    say(f"  {split_name}: no paired patients")
                    continue
                base = np.array([average[pid] for pid in ids])
                lin_err = np.array([linear[pid] for pid in ids])
                mlp_err = np.array([mlp[pid] for pid in ids])
                ora_err = np.array([oracle[pid] for pid in ids])
                lin_report = paired_t(base, lin_err)
                mlp_report = paired_t(base, mlp_err)
                ora_mean, ora_lo, ora_hi, ora_sd, _ = mean_ci(ora_err)
                say(
                    f"  {split_name}: average effect "
                    f"{fmt_ci(mlp_report['baseline_mean'], *mlp_report['baseline_ci'])} {angle_unit} "
                    f"(SD {fmt_num(mlp_report['baseline_sd'])}); "
                    f"MLP zTransistor {fmt_ci(mlp_report['model_mean'], *mlp_report['model_ci'])} {angle_unit} "
                    f"(SD {fmt_num(mlp_report['model_sd'])}); n={mlp_report['n']} "
                    f"(mean {fmt_num(np.mean(n_pre), 1)} pre / {fmt_num(np.mean(n_post), 1)} post strides)"
                )
                say(
                    f"    exploratory linear mixed μ map "
                    f"{fmt_ci(lin_report['model_mean'], *lin_report['model_ci'])} {angle_unit} "
                    f"(SD {fmt_num(lin_report['model_sd'])}); "
                    f"oracle decode-post {fmt_ci(ora_mean, ora_lo, ora_hi)} {angle_unit} (SD {fmt_num(ora_sd)})"
                )
                if infer:
                    say(
                        f"    paired difference (average - MLP zTransistor) "
                        f"{fmt_ci(mlp_report['diff'], *mlp_report['diff_ci'])}; "
                        f"t({mlp_report['df']})={fmt_num(mlp_report['t'])}, {p_label('p', mlp_report['p'])}; "
                        f"paired d={fmt_ci(mlp_report['d'], *mlp_report['d_ci'])}"
                    )
                    say(
                        f"    exploratory paired difference (average - linear mixed μ map) "
                        f"{fmt_ci(lin_report['diff'], *lin_report['diff_ci'])}; "
                        f"t({lin_report['df']})={fmt_num(lin_report['t'])}, {p_label('p', lin_report['p'])}; "
                        f"paired d={fmt_ci(lin_report['d'], *lin_report['d_ci'])}"
                    )
                    add_test(
                        family="surgery", supplemental=supplemental, in_fdr=False,
                        model=model_name,
                        analysis="validation nearest-post-stride MAE, average effect vs MLP zTransistor",
                        estimate=mlp_report["diff"], ci=mlp_report["diff_ci"], statistic=mlp_report["t"],
                        stat_name="t", df=mlp_report["df"], p=mlp_report["p"], effect=mlp_report["d"],
                        effect_ci=mlp_report["d_ci"], n=mlp_report["n"],
                        notes="two-sided paired t; MLP trained with nearest-post reconstruction loss; prespecified validation comparison, outside the NM and PD FDR families",
                    )
                    add_test(
                        family="surgery", supplemental=True, in_fdr=False,
                        model=model_name,
                        analysis="exploratory validation nearest-post-stride MAE, average effect vs linear mixed μ map",
                        estimate=lin_report["diff"], ci=lin_report["diff_ci"], statistic=lin_report["t"],
                        stat_name="t", df=lin_report["df"], p=lin_report["p"], effect=lin_report["d"],
                        effect_ci=lin_report["d_ci"], n=lin_report["n"],
                        notes="exploratory; nearest-post assignment; mixed-model fixed effects with subject random intercept and slope on mean pre mu; outside the FDR families",
                    )
                    add_test(
                        family="surgery", supplemental=True, in_fdr=False,
                        model=model_name,
                        analysis="validation nearest-post-stride MAE, oracle decode of true post μ",
                        estimate=ora_mean, ci=(ora_lo, ora_hi), sd=ora_sd, p=np.nan, n=len(ids),
                        notes="reconstruction floor: decode actual post μ, MAE to nearest actual post stride",
                    )
                else:
                    add_test(
                        family="surgery", supplemental=supplemental, in_fdr=False,
                        model=model_name,
                        analysis="training nearest-post-stride MAE, MLP zTransistor",
                        estimate=mlp_report["model_mean"], ci=mlp_report["model_ci"], sd=mlp_report["model_sd"],
                        p=np.nan, n=mlp_report["n"],
                        notes="descriptive; nearest-post recon zTransistor was fit on these participants",
                    )
                    add_test(
                        family="surgery", supplemental=True, in_fdr=False,
                        model=model_name,
                        analysis="exploratory training nearest-post-stride MAE, linear mixed μ map",
                        estimate=lin_report["model_mean"], ci=lin_report["model_ci"], sd=lin_report["model_sd"],
                        p=np.nan, n=lin_report["n"],
                        notes="descriptive exploratory; nearest-post assignment and subject slopes; fit on these participants",
                    )

    apply_fdr(tests)
    say("")
    say("=" * 72)
    say("FDR-adjusted tests")
    say("Neuromuscular tests are adjusted together. Parkinson's tests are adjusted together.")
    say("Parkinson's FDR p-values are two-sided Pearson tests of the LOSO correlation.")
    say("The subject-permutation p is reported and is not FDR-adjusted.")
    say("Supplemental models and descriptive estimates are omitted here.")
    for family in ("nm", "pd"):
        family_tests = [t for t in tests if t["family"] == family and t.get("in_fdr")]
        if not family_tests:
            continue
        say("")
        say(f"--- {family.upper()} ({len(family_tests)} tests) ---")
        for t in family_tests:
            if family == "pd":
                say(
                    f"  {t['model']}: {t['analysis']}: LOSO r {fmt_ci(t['effect'], *t['effect_ci'])}; "
                    f"{p_label('p', t['p'])}; {p_label('p_FDR', t['p_fdr'])}; "
                    f"permutation {p_label('p', t.get('p_perm', np.nan))}"
                )
                if "~ DMU" in t["analysis"] and np.isfinite(t.get("estimate", np.nan)):
                    say(f"    in-sample slope {fmt_ci(t['estimate'], *t['ci'])}")
            else:
                say(
                    f"  {t['model']}: {t['analysis']}: {fmt_ci(t['estimate'], *t['ci'])}; "
                    f"{p_label('p', t['p'])}; {p_label('p_FDR', t['p_fdr'])}"
                )

    out_dir = os.path.join(ROOT, "paper_eval_results")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t in tests:
        lo, hi = t.get("ci", (np.nan, np.nan))
        elo, ehi = t.get("effect_ci", (np.nan, np.nan))
        rows.append({
            "family": t["family"],
            "model": t["model"],
            "supplemental": bool(t.get("supplemental", False)),
            "in_fdr": bool(t.get("in_fdr", False)),
            "analysis": t["analysis"],
            "estimate": t.get("estimate", np.nan),
            "ci_low": lo,
            "ci_high": hi,
            "sd": t.get("sd", np.nan),
            "statistic": t.get("statistic", np.nan),
            "stat_name": t.get("stat_name", ""),
            "df": t.get("df", np.nan),
            "p": t.get("p", np.nan),
            "p_insample": t.get("p_insample", np.nan),
            "p_perm": t.get("p_perm", np.nan),
            "p_fdr": t.get("p_fdr", np.nan),
            "effect": t.get("effect", np.nan),
            "effect_ci_low": elo,
            "effect_ci_high": ehi,
            "n": t.get("n", np.nan),
            "notes": t.get("notes", ""),
        })
    table = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "paper_evaluation_results.csv")
    txt_path = os.path.join(out_dir, "paper_evaluation_summary.txt")
    table.to_csv(csv_path, index=False)
    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    say("")
    say(f"Wrote {csv_path}")
    say(f"Wrote {txt_path}")


def uNM_prepost_strides(model, loader, device):
    """Subject -> {'off': [mu, ...], 'on': [mu, ...]} without treating the two states as different people."""
    import torch

    model.eval()
    store = defaultdict(lambda: {"off": [], "on": []})
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].float().to(device)
            mu = model(features, use_reparam=False)[2].detach().cpu().numpy()
            for i, meta in enumerate(batch["metadata"]):
                state = "off" if str(meta["prepost"]).lower() == "off" else "on"
                store[str(meta["patientId"])][state].append(mu[i])
    return store


def main():
    parser = argparse.ArgumentParser(description="Report GaitEncoder paper evaluations with CIs, two-sided tests, and FDR.")
    parser.add_argument(
        "--self-test", action="store_true",
        help="Check the mixed model, LOSO permutation test, t-test, and FDR helpers on synthetic data.",
    )
    parser.add_argument(
        "--sections", nargs="+", default=["recon", "nm", "pd", "surgery"],
        choices=["recon", "nm", "pd", "surgery"],
        help="Which paper evaluations to run.",
    )
    parser.add_argument("--bootstrap", type=int, default=N_BOOT, help="Bootstrap resamples for predictive intervals.")
    parser.add_argument(
        "--permutations", type=int, default=N_PERM,
        help="Subject-level UPDRS permutations for the Parkinson's LOSO correlation test.",
    )
    parser.add_argument(
        "--skip-ablation-train", action="store_true",
        help="Require the supplemental VAE and autoencoder checkpoints instead of training them.",
    )
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    run_evaluation(
        set(args.sections), args.bootstrap,
        train_ablations=not args.skip_ablation_train, n_perm=args.permutations,
    )


if __name__ == "__main__":
    main()
