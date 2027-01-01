"""python -m qstruct STEP --config FILE [--instruments A B] [--style raw|centred|standardised]"""
import argparse

import numpy as np
import pandas as pd

from . import alignment as al
from . import decomposition as de
from . import measurement_error as me
from .data import content, load_config, responses


def full(T, key):
    return T if key is None else np.hstack([T, key])


def main():
    ap = argparse.ArgumentParser(prog="qstruct", description=__doc__)
    ap.add_argument("step", choices=["decompose", "measurement-error", "alignment"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--instruments", nargs="+")
    ap.add_argument("--style", default="raw", choices=["raw", "centred", "standardised"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    study, insts = cfg["study"], a.instruments or cfg["study"]["instruments"]

    rng, tables = np.random.default_rng(study["seed"]), []
    for inst in insts:
        X, country = responses(cfg, inst)
        T, key = content(cfg, inst)
        p = de.patterns(de.adjust_style(X, a.style), country, study, rng)
        if a.step == "decompose":
            t = de.decompose(p, full(T, key))
        elif a.step == "measurement-error":
            t = me.check(p, T, key, cfg["measurement_error"])
        else:
            k, rows = cfg["components"][inst], []
            raw, res = al.human_alignment(p, full(T, key))
            phi = np.mean(list(al.country_congruence(X, country, k, study, rng).values()))
            rows.append(dict(source="human", raw=raw, residual=res, congruence=phi))
            target = al.loadings(de.pool(X, study["pool_cap"], rng), k)
            for m in cfg["alignment"]["models"]:
                f = cfg["paths"]["respondents"] / f"{m}_{inst}.jsonl"
                if not f.exists():
                    continue
                Y = al.load_respondents(f)
                raw, res = al.model_alignment(Y, X, full(T, key), study["pool_cap"], rng)
                phi = al.congruence(al.loadings(Y, k), target) if m in cfg["alignment"]["best_of"] else np.nan
                rows.append(dict(source=m, raw=raw, residual=res, congruence=phi))
            t = pd.DataFrame(rows)
        t.insert(0, "instrument", inst)
        tables.append(t)
        print(t.to_string(index=False), flush=True)
    cfg["paths"]["output"].mkdir(parents=True, exist_ok=True)
    suffix = "" if a.style == "raw" else f"_{a.style}"
    pd.concat(tables).to_csv(cfg["paths"]["output"] / f"{a.step}{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
