"""Losses with a canonical link (KLLoss, BernoulliLoss) are fit by Newton
iteration on the kernel system (`krrr/solvers/newton.py`).

The checks that don't go through the Newton code's own algebra:
  * the optimality condition ℓ'_r(η_r) + 2nλ γ_r = 0 holds on every augmented
    row, with η computed from a freshly built kernel matrix over all rows;
  * BernoulliLoss on OutcomeRegNormSq with a binary outcome is kernel logistic
    regression, and matches a direct L-BFGS fit of it;
  * the random-feature fit matches L-BFGS on the primal objective;
  * under SquaredLoss the Newton path reproduces the closed-form solvers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.optimize

from rieszreg import BernoulliLoss, KLLoss, OutcomeRegNormSq, SquaredLoss

from krrr import TSM, Gaussian, KernelRieszRegressor
from krrr.solvers import get_solver
from krrr.solvers.newton import counterfactual_slope, solve_newton_dual, solve_newton_rff

LAMBDAS = [1e-1, 1e-2, 1e-3]


def _augmented(df, estimand, y=None):
    """The training augmentation and a resolved kernel, as `fit` builds them."""
    est = KernelRieszRegressor(estimand=estimand, lambda_grid=[1.0], validation_fraction=0.0)
    est.fit(df, y)
    feats = df[list(est.estimand_.feature_keys)].to_numpy(dtype=float)
    aug = est.estimand_.augment(feats, ys=None if y is None else np.asarray(y, dtype=float))
    return aug, Gaussian(length_scale=0.3).fit_data(aug.features), est.base_score_


@pytest.fixture
def binary_outcome_data():
    rng = np.random.default_rng(2)
    n = 150
    x = rng.uniform(-1, 1, n)
    p = 1 / (1 + np.exp(-(2 * np.sin(3 * x))))
    y = rng.binomial(1, p).astype(float)
    return pd.DataFrame({"x": x}), y


def test_counterfactual_slope_identifies_canonical_links():
    from rieszreg import BoundedSquaredLoss

    assert counterfactual_slope(SquaredLoss()) == pytest.approx(2.0)
    assert counterfactual_slope(KLLoss()) == pytest.approx(1.0)
    assert counterfactual_slope(BernoulliLoss()) == pytest.approx(1.0)
    assert counterfactual_slope(BoundedSquaredLoss(lo=-1.0, hi=10.0)) is None


@pytest.mark.parametrize("inner", ["direct", "nystrom_cg"])
def test_squared_loss_newton_matches_closed_form(binary_ate_data, inner):
    df, _, _ = binary_ate_data
    aug, kernel, _ = _augmented(df, TSM(level=1))
    kw = {"n_landmarks": aug.features.shape[0]} if inner == "nystrom_cg" else {}
    closed, _ = get_solver(inner)(aug, kernel, LAMBDAS, **kw)
    newton, _ = solve_newton_dual(
        aug, kernel, LAMBDAS, loss=SquaredLoss(), base_score=0.0, inner=inner,
        n_landmarks=aug.features.shape[0],
    )
    for c, nt in zip(closed, newton):
        np.testing.assert_allclose(nt.gamma, c.gamma, rtol=1e-6, atol=1e-8)
        assert nt.extra["newton_converged"]


def test_squared_loss_newton_rff_matches_closed_form(binary_ate_data):
    df, _, _ = binary_ate_data
    aug, kernel, _ = _augmented(df, TSM(level=1))
    closed, _ = get_solver("rff")(aug, kernel, LAMBDAS, n_features=128)
    newton, _ = solve_newton_rff(aug, kernel, LAMBDAS, loss=SquaredLoss(), base_score=0.0, n_features=128)
    for c, nt in zip(closed, newton):
        np.testing.assert_allclose(nt.weights, c.weights, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("inner", ["direct", "nystrom_cg"])
@pytest.mark.parametrize(
    "loss, case",
    [(KLLoss(), "tsm"), (BernoulliLoss(), "outcome"), (KLLoss(), "outcome")],
)
def test_optimality_condition_holds_on_every_row(binary_ate_data, binary_outcome_data, loss, case, inner):
    if case == "tsm":
        df, _, _ = binary_ate_data
        aug, kernel, _ = _augmented(df, TSM(level=1))
        base_score = 0.0
    else:
        df, y = binary_outcome_data
        aug, kernel, _ = _augmented(df, OutcomeRegNormSq(), y)
        base_score = float(loss.alpha_to_eta(y.mean()))
    results, _ = solve_newton_dual(
        aug, kernel, LAMBDAS, loss=loss, base_score=base_score, inner=inner,
        n_landmarks=aug.features.shape[0],
    )
    K = kernel(aug.features, aug.features)
    K[np.diag_indices_from(K)] += 1e-10 * aug.is_original  # the solvers' jitter on K_oo
    for lam, res in zip(LAMBDAS, results):
        assert res.extra["newton_converged"]
        eta = base_score + K @ res.gamma
        grad = loss.aug_grad_eta(aug.is_original, aug.potential_deriv_coef, eta)
        residual = grad + 2 * aug.n_rows * lam * res.gamma
        assert np.max(np.abs(residual)) < 1e-6 * max(1.0, np.max(np.abs(grad)))


def test_bernoulli_outcome_regression_is_kernel_logistic_regression(binary_outcome_data):
    """Riesz regression of OutcomeRegNormSq under BernoulliLoss minimizes
    the mean log loss + λ‖f‖², i.e. kernel logistic regression."""
    df, y = binary_outcome_data
    lam = 1e-2
    krr = KernelRieszRegressor(
        estimand=OutcomeRegNormSq(), loss=BernoulliLoss(), kernel=Gaussian(length_scale=0.3),
        lambda_grid=[lam], solver="direct", validation_fraction=0.0,
    ).fit(df, y)

    x = df[["x"]].to_numpy()
    K = Gaussian(length_scale=0.3).fit_data(x)(x, x)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(y)))  # f = L θ, ‖f‖² = ‖θ‖²
    b = np.log(y.mean() / (1 - y.mean()))

    def objective(theta):
        eta = b + L @ theta
        p = 1 / (1 + np.exp(-eta))
        value = np.mean(np.logaddexp(0, eta) - y * eta) + lam * theta @ theta
        return value, L.T @ (p - y) / len(y) + 2 * lam * theta

    opt = scipy.optimize.minimize(objective, np.zeros(len(y)), jac=True, method="L-BFGS-B",
                                  options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 10_000})
    expected = 1 / (1 + np.exp(-(b + L @ opt.x)))
    np.testing.assert_allclose(krr.predict(df), expected, atol=1e-5)


def test_rff_newton_matches_lbfgs_on_primal(binary_ate_data):
    df, _, _ = binary_ate_data
    aug, kernel, _ = _augmented(df, TSM(level=1))
    loss, lam, n_feat = KLLoss(), 1e-2, 64
    (res,), _ = solve_newton_rff(aug, kernel, [lam], loss=loss, base_score=0.0, n_features=n_feat)
    Phi = res.feature_map(aug.features)
    D, C, n = aug.is_original, aug.potential_deriv_coef, aug.n_rows

    def objective(w):
        eta = Phi @ w
        value = np.sum(loss.aug_loss_eta(D, C, eta)) / n + lam * w @ w
        return value, Phi.T @ loss.aug_grad_eta(D, C, eta) / n + 2 * lam * w

    opt = scipy.optimize.minimize(objective, np.zeros(n_feat), jac=True, method="L-BFGS-B",
                                  options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 10_000})
    np.testing.assert_allclose(res.weights, opt.x, atol=1e-5)


@pytest.mark.parametrize("solver", ["direct", "nystrom_cg", "rff"])
def test_kl_tsm_fits_end_to_end(binary_ate_data, solver):
    df, _, pi = binary_ate_data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krr = KernelRieszRegressor(
            estimand=TSM(level=1), loss=KLLoss(), solver=solver,
            validation_fraction=0.25, random_state=0,
        ).fit(df)
    alpha = krr.predict(df)
    assert np.all(np.isfinite(alpha)) and np.all(alpha > 0)
    treated = df["a"].to_numpy() == 1
    # Loose: α̂ tracks 1/π on treated rows (true α ranges over about 1 to 8).
    assert np.corrcoef(alpha[treated], 1 / pi[treated])[0, 1] > 0.8


@pytest.mark.parametrize("solver", ["direct", "rff"])
def test_best_score_is_riesz_loss_with_nonzero_base_score(binary_outcome_data, solver):
    df, y = binary_outcome_data
    krr = KernelRieszRegressor(
        estimand=OutcomeRegNormSq(), loss=BernoulliLoss(), solver=solver,
        lambda_grid=[1e-3, 1e-2, 1e-1], validation_fraction=0.0,
    ).fit(df.iloc[:100], y[:100], eval_set=df.iloc[100:], eval_y=y[100:])
    assert krr.base_score_ != 0.0
    np.testing.assert_allclose(krr.best_score_, krr.riesz_loss(df.iloc[100:], y[100:]), rtol=1e-10)


def test_predict_path_matches_single_lambda_fits(binary_ate_data):
    """Warm starts along the λ path reach the same fit as a cold start."""
    df, _, _ = binary_ate_data
    kw = {"estimand": TSM(level=1), "loss": KLLoss(), "solver": "direct", "validation_fraction": 0.0}
    path = KernelRieszRegressor(lambda_grid=LAMBDAS, **kw).fit(df).predict_path(df)
    for j, lam in enumerate(LAMBDAS):
        single = KernelRieszRegressor(lambda_grid=[lam], **kw).fit(df).predict(df)
        np.testing.assert_allclose(np.asarray(path)[:, j], single, rtol=1e-6)


def test_save_load_round_trip_kl(binary_ate_data, tmp_path):
    df, _, _ = binary_ate_data
    krr = KernelRieszRegressor(estimand=TSM(level=1), loss=KLLoss(), lambda_grid=LAMBDAS).fit(df)
    krr.save(tmp_path / "m")
    loaded = KernelRieszRegressor.load(tmp_path / "m")
    assert isinstance(loaded.loss_, KLLoss)
    np.testing.assert_array_equal(loaded.predict(df), krr.predict(df))


def test_unconverged_newton_warns_and_is_diagnosed(binary_ate_data, monkeypatch):
    from krrr.solvers import newton

    monkeypatch.setattr(newton, "NEWTON_MAX_ITER", 0)
    df, _, _ = binary_ate_data
    with pytest.warns(RuntimeWarning, match="Newton iteration did not converge"):
        krr = KernelRieszRegressor(
            estimand=TSM(level=1), loss=KLLoss(), lambda_grid=[1e-3], validation_fraction=0.0,
        ).fit(df)
    assert any("Newton iteration did not converge" in w for w in krr.diagnose(df).extra_warnings)
