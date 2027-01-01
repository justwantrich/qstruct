"""Write synthetic inputs for config/example.toml. Nothing here comes from real respondents or questionnaires."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(root=Path(__file__).resolve().parents[1] / "demo", beyond_wording=0.5, seed=0):
    """beyond_wording scales structure that countries share but the text measures do not see."""
    root, rng = Path(root), np.random.default_rng(seed)
    for d in ("items", "measures", "respondents"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for inst, p, k in (("DEMO_A", 18, 3), ("DEMO_B", 12, 2)):
        scale = np.arange(p) % k
        W = np.zeros((p, k))
        W[np.arange(p), scale] = rng.uniform(.5, .9, p)                      # seen in wording
        G = beyond_wording * rng.normal(size=(p, 2))                         # shared, not seen in wording

        def answer(n, L):
            latent = rng.normal(size=(n, L.shape[1])) @ L.T + rng.normal(size=(n, p))
            return np.clip(np.round(3 + latent), 1, 5).astype(int)

        ids = [f"q{i + 1}" for i in range(p)]
        pd.DataFrame(dict(item_id=ids)).to_csv(root / "items" / f"{inst}_items.csv", index=False)
        parts = [pd.DataFrame(answer(600, np.hstack([W, G, rng.normal(0, .15, (p, 2))])), columns=ids).assign(country=c)
                 for c in ("AA", "BB", "CC", "DD")]
        pd.concat(parts).to_csv(root / "items" / f"{inst}_clean.csv", index=False)
        for m in range(1, 5):
            E = rng.normal(0, .3, (p, p))
            np.save(root / "measures" / f"S_text{m}_{inst}.npy", W @ W.T + (E + E.T) / 2)
        np.save(root / "measures" / f"S_key_{inst}.npy", (scale[:, None] == scale[None, :]).astype(float))
        with (root / "respondents" / f"demo-model_{inst}.jsonl").open("w") as fh:
            for i, row in enumerate(answer(300, W)):
                fh.write(json.dumps(dict(id=i, answers=row.tolist())) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
