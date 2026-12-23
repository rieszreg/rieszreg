"""KernelRidgeBackend supports the losses with a canonical link (SquaredLoss,
KLLoss, BernoulliLoss); BoundedSquaredLoss raises."""

from __future__ import annotations

import numpy as np
import pytest

from rieszreg import (
    ATE,
    BoundedSquaredLoss,
    SquaredLoss,
    TSM,
)

from krrr import KernelRieszRegressor


def test_non_canonical_link_raises_at_fit(binary_ate_data):
    """BoundedSquaredLoss's link isn't canonical: fit raises NotImplementedError."""
    df, _, _ = binary_ate_data
    krr = KernelRieszRegressor(
        estimand=TSM(level=1),
        loss=BoundedSquaredLoss(lo=-1.0, hi=10.0),
        lambda_grid=np.logspace(-3, 0, 4),
        validation_fraction=0.25,
    )
    with pytest.raises(NotImplementedError, match="canonical link"):
        krr.fit(df)


def test_squared_loss_default(binary_ate_data):
    """No `loss=` defaults to SquaredLoss and fits cleanly."""
    df, _, _ = binary_ate_data
    krr = KernelRieszRegressor(
        estimand=ATE(),
        lambda_grid=np.logspace(-3, 0, 4),
        validation_fraction=0.25,
    ).fit(df)
    assert isinstance(krr.loss_, SquaredLoss)
