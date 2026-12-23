"""Quickstart: TSM under KLLoss, compared with SquaredLoss.

The TSM's Riesz representer 1{a = level} / π(level | x) is a density ratio,
so it is positive. KLLoss fits α = exp(η) and keeps α̂ > 0; the kernel
backend solves it by Newton iteration on the kernel system. SquaredLoss puts
no sign constraint on α̂.

Run from the repo root: `.venv/bin/python examples/tsm_kl_quickstart.py`
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from krrr import TSM, KernelRieszRegressor, KLLoss, SquaredLoss


def main() -> None:
    rng = np.random.default_rng(0)
    n = 1500
    x = rng.uniform(0, 1, n)
    pi = 1 / (1 + np.exp(-(-0.02 * x - x ** 2 + 4 * np.log(x + 0.3) + 1.5)))
    a = rng.binomial(1, pi).astype(float)
    df = pd.DataFrame({"a": a, "x": x})
    treated = a == 1
    truth = 1 / pi[treated]

    for loss in (SquaredLoss(), KLLoss()):
        krr = KernelRieszRegressor(
            estimand=TSM(level=1, treatment="a", covariates=("x",)),
            loss=loss,
            validation_fraction=0.25,
            random_state=0,
        ).fit(df)
        alpha_hat = krr.predict(df)[treated]
        rmse = np.sqrt(np.mean((alpha_hat - truth) ** 2))
        print(f"{type(loss).__name__:12s} λ = {krr.lambda_:.3g}   "
              f"min α̂ = {alpha_hat.min():6.3f}   RMSE vs 1/π on treated rows = {rmse:.3f}")


if __name__ == "__main__":
    main()
