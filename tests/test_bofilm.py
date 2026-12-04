import numpy as np
import pytest
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from bofilm.acquisition import expected_improvement, lower_confidence_bound
from bofilm.gp import GP, matern52
from bofilm.loop import run_bo, run_lhs, run_random
from bofilm.objectives import BRANIN, HARTMANN6, branin_embedded, get, thinfilm


def _data(n=25, d=3, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.sin(6 * X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2] + noise * rng.standard_normal(n)
    return X, y


# --- GP against scikit-learn ------------------------------------------------------------------

def test_matern52_matches_sklearn():
    X, _ = _data()
    ls = np.array([0.2, 0.5, 1.3])
    ours = matern52(X, X[:7], ls, 2.5)
    ref = (ConstantKernel(2.5) * Matern(length_scale=ls, nu=2.5))(X, X[:7])
    assert np.allclose(ours, ref, atol=1e-12)


def test_posterior_matches_sklearn_with_fixed_hyperparameters():
    X, y = _data()
    ls, s2, sn2 = np.array([0.3, 0.6, 1.1]), 1.7, 0.02
    gp = GP().fit(X, y, params=np.log(np.r_[ls, s2, sn2]))
    kern = ConstantKernel(s2) * Matern(length_scale=ls, nu=2.5)
    sk = GaussianProcessRegressor(kern, alpha=sn2 + 1e-8, optimizer=None, normalize_y=True).fit(X, y)
    Xs = np.random.default_rng(1).random((50, 3))
    m, v = gp.predict(Xs)
    ms, ss = sk.predict(Xs, return_std=True)
    assert np.allclose(m, ms, atol=1e-6)
    assert np.allclose(np.sqrt(v), ss, atol=1e-6)


def test_nll_matches_sklearn_log_marginal_likelihood():
    X, y = _data()
    p = np.log(np.r_[0.3, 0.6, 1.1, 1.7, 0.02])
    gp = GP().fit(X, y, params=p)
    kern = ConstantKernel(1.7) * Matern(length_scale=[0.3, 0.6, 1.1], nu=2.5) + WhiteKernel(0.02 + 1e-8)
    sk = GaussianProcessRegressor(kern, alpha=0.0, optimizer=None, normalize_y=True).fit(X, y)
    assert gp.nll_value == pytest.approx(-sk.log_marginal_likelihood_value_, abs=1e-6)


def test_nll_gradient_matches_finite_differences():
    X, y = _data()
    ys = (y - y.mean()) / y.std()
    for fixed in (None, 1e-3):
        gp = GP(noise=fixed)
        p = np.log(np.array([0.3, 0.6, 1.1, 1.7] + ([0.02] if fixed is None else [])))
        _, g = gp.nll(p, X, ys)
        h = 1e-6
        fd = [(gp.nll(p + h * e, X, ys, grad=False) - gp.nll(p - h * e, X, ys, grad=False)) / (2 * h)
              for e in np.eye(len(p))]
        assert np.allclose(g, fd, rtol=1e-5, atol=1e-6)


def test_fitted_likelihood_at_least_as_good_as_sklearn():
    # Same model, same bounds. sklearn's optimiser restarts 5 times; ours 3 + a fixed start.
    X, y = _data(n=30)
    gp = GP(n_restarts=4).fit(X, y, np.random.default_rng(0))
    kern = (ConstantKernel(1.0, (1e-3, 1e2)) * Matern([0.3] * 3, (1e-2, 1e1), nu=2.5)
            + WhiteKernel(1e-2, (1e-6, 1.0)))
    sk = GaussianProcessRegressor(kern, alpha=1e-8, normalize_y=True, n_restarts_optimizer=5,
                                  random_state=0).fit(X, y)
    assert gp.nll_value <= -sk.log_marginal_likelihood_value_ + 1e-3


# --- acquisition ------------------------------------------------------------------------------

def test_expected_improvement_matches_monte_carlo():
    rng = np.random.default_rng(2)
    for mean, sd, best in [(0.0, 1.0, 0.5), (1.0, 0.3, 0.8), (-2.0, 0.1, -1.0)]:
        f = mean + sd * rng.standard_normal(400_000)
        mc = np.maximum(best - f, 0).mean()
        assert expected_improvement(mean, sd**2, best) == pytest.approx(mc, abs=3e-3)


def test_expected_improvement_with_zero_variance():
    assert expected_improvement(1.0, 0.0, 0.5) == 0.0
    assert expected_improvement(0.2, 0.0, 0.5) == pytest.approx(0.3)


def test_lcb_is_two_sigma_bound_by_default():
    assert lower_confidence_bound(1.0, 0.25) == pytest.approx(1.0 - 2 * 0.5)
    assert norm.cdf(-2) < 0.025


# --- objectives -------------------------------------------------------------------------------

def test_known_minima():
    assert BRANIN(np.array(BRANIN.x_min))[0] == pytest.approx(0.397887, abs=1e-5)
    assert HARTMANN6(np.array(HARTMANN6.x_min))[0] == pytest.approx(-3.32237, abs=1e-4)
    o = branin_embedded(6)
    assert o(np.array(o.x_min))[0] == pytest.approx(0.397887, abs=1e-5)


def test_thinfilm_minimum_is_interior_and_not_beaten_by_sampling():
    o = thinfilm()
    assert all(0.05 < v < 0.95 for v in o.x_min)
    U = np.random.default_rng(3).random((200_000, 4))
    assert o(U).min() >= o.f_min - 1e-9
    assert get("thinfilm").f_min == o.f_min


# --- loops ------------------------------------------------------------------------------------

def test_loops_return_curves_of_budget_length():
    o = BRANIN
    r = run_bo(o, budget=8, n_init=5, noise_sd=0.1, seed=0, n_cand=200)
    assert len(r["regret_rec"]) == 8 and len(r["z"]) == 3
    assert all(a >= b - 1e-12 for a, b in zip(r["regret_best"], r["regret_best"][1:]))
    assert len(run_random(o, 8, 0.1, 0)["regret_rec"]) == 8
    assert len(run_lhs(o, 8, 0.1, 0)["regret_best"]) == 8


def test_ei_and_ucb_share_the_initial_design():
    a = run_bo(BRANIN, budget=6, n_init=5, noise_sd=0.0, seed=4, acq="ei", n_cand=200)
    b = run_bo(BRANIN, budget=6, n_init=5, noise_sd=0.0, seed=4, acq="ucb", n_cand=200)
    assert np.allclose(np.array(a["X"])[:5], np.array(b["X"])[:5])


def test_confirmation_round_spends_the_budget_and_picks_a_candidate():
    from bofilm.loop import confirm, run_bo_confirm, run_bo_replicated
    o = thinfilm()
    X = np.random.default_rng(6).random((15, 4))
    f = o(X)
    y = f + 0.1 * np.random.default_rng(7).standard_normal(15)
    r = confirm(o, X, y, f, 0.1, seed=0, k=3, r=3)
    assert r["final_regret"] in r["candidate_regrets"] and len(r["candidate_regrets"]) == 3
    # with no noise the round must pick the best of its candidates
    r0 = confirm(o, X, f, f, 0.0, seed=0, k=3, r=3)
    assert r0["final_regret"] == min(r0["candidate_regrets"])
    assert "final_regret" in run_bo_confirm(o, 14, 8, 0.1, 0, k=2, r=2)
    assert "final_regret" in run_bo_replicated(o, 12, 8, 0.1, 0, reps=2)
