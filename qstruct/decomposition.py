"""Cross-country decomposition of absolute inter-item correlations, Equations (3)-(8)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import upper


@dataclass
class Patterns:
    """Absolute correlation patterns over item pairs."""
    countries: list
    ref: np.ndarray    # pairs x countries: fixed other-country reference
    y: np.ndarray      # pairs x countries x draws: focal subsamples


def corr(X):
    """Pearson correlations between items; NaN where an item is constant."""
    sd = X.std(axis=0, ddof=1)
    Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, np.nan)
    return Z.T @ Z / (len(X) - 1)


def adjust_style(X, style="raw"):
    """Remove each respondent's mean rating ("centred"), then also their SD ("standardised")."""
    if style == "raw":
        return X
    X = X - X.mean(axis=1, keepdims=True)
    if style == "centred":
        return X
    if style == "standardised":
        return X / X.std(axis=1, keepdims=True)
    raise ValueError(f"unknown response-style adjustment: {style}")


def pool(X, cap, rng):
    return X[rng.choice(len(X), min(len(X), cap), replace=False)]


def eligible(country, min_n):
    n = pd.Series(country).value_counts()
    return [c for c, k in n.items() if k >= min_n]


def patterns(X, country, study, rng):
    def absolute(Z):
        return np.nan_to_num(np.abs(upper(corr(Z))))    # a constant item carries no association

    names, refs, ys = eligible(country, study["min_n"]), [], []
    for c in names:
        refs.append(absolute(pool(X[country != c], study["pool_cap"], rng)))
        own = X[country == c]
        ys.append(np.column_stack([absolute(pool(own, study["subsample"], rng)) for _ in range(study["draws"])]))
    return Patterns(names, np.column_stack(refs), np.stack(ys, axis=1))


def r2(y, X):
    """In-sample R2 of each column of y on X plus an intercept."""
    X = np.column_stack([np.ones(len(y)), X])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - res.var(axis=0) / y.var(axis=0)


def decompose(p, S):
    """Fit and gains per country, averaged over subsamples."""
    rows = []
    for k, c in enumerate(p.countries):
        y, r = p.y[:, k], p.ref[:, [k]]
        wording, shared, full = (r2(y, D).mean() for D in (S, r, np.hstack([S, r])))
        rows.append(dict(country=c, r2_wording=wording, r2_shared=shared, r2_full=full,
                         reference_gain=full - wording, wording_gain=full - shared))
    return pd.DataFrame(rows)
