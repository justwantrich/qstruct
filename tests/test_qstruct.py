"""Checks on synthetic inputs only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
import make_demo  # noqa: E402
from qstruct import alignment as al, decomposition as de, measurement_error as me  # noqa: E402
from qstruct.data import clean, content, load_config, responses  # noqa: E402


def setup(root, **kw):
    make_demo.main(root, **kw)
    cfg = load_config(ROOT / "config/example.toml")
    cfg["paths"] = {k: Path(root) / k for k in cfg["paths"]}
    X, country = responses(cfg, "DEMO_A")
    return cfg, X, country, de.patterns(X, country, cfg["study"], np.random.default_rng(0)), *content(cfg, "DEMO_A")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return setup(tmp_path_factory.mktemp("demo"))


def test_cleaning():
    raw = pd.DataFrame({"a": [1, 3, 9, None, 2], "b": [2, 3, 1, 1, 4], "country": ["us", "US", "US", "US", "XX"]})
    assert clean(raw, ["a", "b"], 1, 5, drop_countries=["XX"]).values.tolist() == [[1, 2, "US"]]


def test_style_adjustment(demo):
    Z = de.adjust_style(demo[1], "standardised")
    assert np.allclose(Z.mean(1), 0) and np.allclose(Z.std(1), 1)


def test_components_are_standardised_and_uncorrelated(demo):
    F = me.components(demo[4])
    assert F.shape[1] == 2
    assert np.allclose(F.mean(0), 0) and np.allclose(F.T @ F / len(F), np.eye(2))


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6])
def test_simulated_text_matches_calibration(demo, rho):
    """Simulated moments equal loadings'loadings + sigma_j sigma_k rho."""
    F = me.components(demo[4])
    L, s = me.calibrate_text(demo[4], F)
    big = np.tile(F, (2000, 1))
    got = np.cov(me.simulate_text(big, L, s, rho, np.random.default_rng(1)), rowvar=False)
    err = np.outer(s, s) * rho
    np.fill_diagonal(err, s ** 2)
    assert np.allclose(got, L.T @ L + err, atol=.02)
    assert np.allclose(np.diag(L.T @ L) + s ** 2, 1)


def test_fast_gain_equals_refitted_models(demo):
    *_, p, T, key = demo
    S = np.hstack([T, key])
    assert np.isclose(me.mean_reference_gain(p.y, S, p.ref), de.decompose(p, S).reference_gain.mean())


def test_simulation_is_seeded(demo):
    *_, p, T, key = demo
    a, b = (me.null_gains(p, T, key, .3, 5, 3) for _ in range(2))
    assert np.array_equal(a, b)


def test_gain_beyond_wording_is_detected(demo):
    cfg, *_, p, T, key = demo
    t = me.check(p, T, key, {**cfg["measurement_error"], "n_sims": 100})
    assert list(t.error_correlation) == [0, .3, .6, .3] and t.scoring_key.iloc[-1] == "key removed"
    assert t.exceeds_p95.all()


def test_alignment_removes_content(demo):
    S = demo[4]
    noise = np.random.default_rng(0).normal(size=(2, len(S)))
    u, v = S.sum(1) * 3 + noise
    raw, res = al.alignment(u, v, S)
    assert raw > .5 and abs(res) < .35


def test_congruence_ignores_rotation(demo):
    H = al.loadings(demo[1], 3)
    Q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    assert np.isclose(al.congruence(H @ Q, H), 1)
