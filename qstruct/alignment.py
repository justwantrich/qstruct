"""Raw and residual alignment, Equations (5), (11)-(12), and component congruence, Equations (13)-(15)."""
import json

import numpy as np

from .data import upper
from .decomposition import corr, eligible, pool


def load_respondents(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return np.array([r["answers"] for r in rows], float)


def alignment(u, v, S):
    """Correlation of two patterns before and after removing the linear effect of content S."""
    D = np.column_stack([np.ones(len(S)), S])

    def residual(a):
        return a - D @ np.linalg.lstsq(D, a, rcond=None)[0]

    return np.corrcoef(u, v)[0, 1], np.corrcoef(residual(u), residual(v))[0, 1]


def human_alignment(p, S):
    """Mean over subsamples, then countries."""
    C, B = p.y.shape[1:]
    a = np.array([[alignment(p.y[:, c, b], p.ref[:, c], S) for b in range(B)] for c in range(C)])
    return a.mean(axis=1).mean(axis=0)


def model_alignment(X_model, X_human, S, cap, rng):
    """Model pattern against all countries pooled; pairs with a constant model item are omitted."""
    u, v = np.abs(upper(corr(X_model))), np.abs(upper(corr(pool(X_human, cap, rng))))
    ok = np.isfinite(u)
    return alignment(u[ok], v[ok], S[ok])


def loadings(X, k):
    R = np.nan_to_num(corr(X), nan=0.0)
    np.fill_diagonal(R, 1.0)
    w, V = np.linalg.eigh(R)
    top = np.argsort(w)[::-1][:k]
    return V[:, top] * np.sqrt(np.clip(w[top], 0, None))


def congruence(L, H):
    """Mean Tucker congruence after orthogonal Procrustes rotation of L towards H."""
    U, _, Vt = np.linalg.svd(L.T @ H)
    L = L @ U @ Vt
    return float(np.mean((L * H).sum(0) / (np.linalg.norm(L, axis=0) * np.linalg.norm(H, axis=0))))


def country_congruence(X, country, k, study, rng):
    """Full country samples against their other-country pools."""
    return {c: congruence(loadings(X[country == c], k), loadings(pool(X[country != c], study["pool_cap"], rng), k))
            for c in eligible(country, study["min_n"])}
