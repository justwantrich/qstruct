"""Configuration, generic cleaning rules and input files."""
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd


def load_config(path):
    path = Path(path).resolve()
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    cfg["paths"] = {k: (path.parent / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


def clean(raw, items, lo, hi, country="country", drop_countries=()):
    """Complete, in-range, non-constant response profiles with a two-letter country code.

    Archive-specific network and validity checks are applied before this step and are not included.
    """
    X = raw[items].apply(pd.to_numeric, errors="coerce")
    code = raw[country].astype(str).str.strip().str.upper()
    ok = X.notna().all(axis=1) & X.ge(lo).all(axis=1) & X.le(hi).all(axis=1) & X.nunique(axis=1).gt(1)
    ok &= code.str.fullmatch("[A-Z]{2}") & ~code.isin(drop_countries)
    return X[ok].astype(np.int8).assign(country=code[ok]).reset_index(drop=True)


def item_table(cfg, inst):
    return pd.read_csv(cfg["paths"]["items"] / f"{inst}_items.csv", keep_default_na=False)


def responses(cfg, inst):
    """Response matrix (respondents x items) and country codes."""
    stem = cfg["paths"]["items"] / f"{inst}_clean"
    if stem.with_suffix(".csv").exists():
        df = pd.read_csv(stem.with_suffix(".csv"), keep_default_na=False)     # "NA" is a country code
    else:
        df = pd.read_pickle(stem.with_suffix(".pkl"))
    return df[list(item_table(cfg, inst).item_id)].to_numpy(float), df["country"].to_numpy()


def upper(M):
    """Entries above the diagonal, in a fixed item-pair order."""
    return M[np.triu_indices(len(M), 1)]


def content(cfg, inst):
    """Text measures T (pairs x measures) and the scoring key (pairs x 1, or None).

    Missing pair ratings take the measure's observed mean; constant measures are dropped.
    """
    def read(name):
        f = cfg["paths"]["measures"] / f"S_{name}_{inst}.npy"
        if not f.exists():
            return None
        u = upper(np.load(f)).astype(float)
        u = np.where(np.isnan(u), np.nanmean(u), u)
        return u if u.std() > 0 else None

    text = [read(m) for m in cfg["study"]["text_measures"]]
    missing = [m for m, u in zip(cfg["study"]["text_measures"], text) if u is None]
    if missing:
        print(f"{inst}: text measures absent or constant: {missing}")
    key = read(cfg["study"]["key"])
    return np.column_stack([u for u in text if u is not None]), None if key is None else key[:, None]
