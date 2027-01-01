"""Calibrated content-only simulation of measurement error in the text measures, Equations (9)-(10).

Each instrument's text measures are summarised by two principal components. Text measures are then re-simulated as
noisy indicators of those components, and every country's pattern as a function of item content alone. The reference
gain that survives in such data is the gain that measurement error can produce without extra shared structure.
"""
import numpy as np
import pandas as pd

from .decomposition import decompose

N_COMPONENTS = 2


def standardise(a):
    return (a - a.mean(axis=0)) / a.std(axis=0)


def components(T):
    """Standardised scores F on the first two components of the text-measure correlation matrix."""
    Z = standardise(T)
    if Z.shape[1] < N_COMPONENTS:
        raise ValueError("at least two nonconstant text measures are needed")
    _, vec = np.linalg.eigh(np.corrcoef(Z, rowvar=False))      # ascending eigenvalues
    return standardise(Z @ vec[:, ::-1][:, :N_COMPONENTS])


def calibrate_text(T, F):
    """Least-squares loadings (not truncated) and residual SD of each standardised text measure."""
    Z = standardise(T)
    loadings = np.linalg.lstsq(F, Z, rcond=None)[0]
    return loadings, (Z - F @ loadings).std(axis=0)


def simulate_text(F, loadings, sigma, rho, rng):
    """Equation (9): errors are independent across item pairs and correlate rho across measures."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must lie in [0, 1]")
    common = rng.standard_normal((len(F), 1))
    own = rng.standard_normal((len(F), len(sigma)))
    return F @ loadings + sigma * (np.sqrt(rho) * common + np.sqrt(1 - rho) * own)


def calibrate_patterns(y, D):
    """Equation (10): content-only fit and root mean squared residual per country and subsample."""
    flat = standardise(y.reshape(len(y), -1))
    fit = D @ np.linalg.lstsq(D, flat, rcond=None)[0]
    rmse = np.sqrt(((flat - fit) ** 2).mean(axis=0))
    return fit.reshape(y.shape), rmse.reshape(y.shape[1:])


def mean_reference_gain(y, S, ref):
    """Reference gain averaged over subsamples, then countries.

    Adding one predictor raises R2 by the squared projection of y on the part of that predictor not explained by S,
    so the full model need not be refitted. Equals decompose(...).reference_gain.mean().
    """
    q = len(y)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(q), S]))
    r = ref - Q @ (Q.T @ ref)
    gain = np.einsum("qc,qcb->cb", r, y) ** 2 / (r ** 2).sum(axis=0)[:, None] / (q * y.var(axis=0))
    return gain.mean(axis=1).mean()


def null_gains(p, T, key, rho, n_sims, seed):
    """Simulated mean reference gains under the content-only model."""
    fixed = np.empty((len(T), 0)) if key is None else key
    F = components(T)
    loadings, sigma = calibrate_text(T, F)
    fit, rmse = calibrate_patterns(p.y, np.column_stack([np.ones(len(T)), F, fixed]))
    text_rng, pattern_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    out = np.empty(n_sims)
    for i in range(n_sims):
        X = simulate_text(F, loadings, sigma, rho, text_rng)        # the same measures for every country
        y = fit + rmse * pattern_rng.standard_normal(fit.shape)
        out[i] = mean_reference_gain(y, np.hstack([X, fixed]), p.ref)
    return out


def check(p, T, key, settings):
    """Observed against simulated gains at each error correlation, plus the check without the scoring key."""
    runs = [(rho, key, "with key" if key is not None else "no key available")
            for rho in settings["error_correlations"]]
    if key is not None:
        runs.append((settings["no_key_check_at"], None, "key removed"))
    rows = []
    for rho, k, label in runs:
        observed = decompose(p, T if k is None else np.hstack([T, k])).reference_gain.mean()
        null = null_gains(p, T, k, rho, settings["n_sims"], settings["seed"])
        p95 = np.percentile(null, 95)
        rows.append(dict(error_correlation=rho, scoring_key=label, observed_gain=observed, simulated_mean=null.mean(),
                         simulated_p95=p95, exceeds_p95=bool(observed > p95)))
    return pd.DataFrame(rows)
