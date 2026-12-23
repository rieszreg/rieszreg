"""Newton solvers for losses with a canonical link (`KLLoss`, `BernoulliLoss`).

The fit minimizes, over η = b + f with f in the RKHS,

    J(f) = (1/n) Σ_r ℓ_r(η(p_r)) + λ ‖f‖²_H,
    ℓ_r(η) = D_r · h̃(g(η)) + C_r · h'(g(η)),

the same objective the squared-loss solvers solve in closed form. A link g is
canonical when h'(g(η)) is affine in η, say s·η + const. Then a counterfactual
row (D_r = 0) enters J linearly, with gradient s·C_r for every η. Writing
f = Σ_r γ_r k(·, p_r), the optimality condition ℓ'_r(η_r) + 2nλ γ_r = 0 gives
those rows in closed form, as in the squared-loss solvers:

    γ_c = −s C_c / (2nλ).

Only the observed rows (D_r = 1) need iterating. With γ_c fixed there, the
γ_o-dependent part of n·J is

    F(γ_o) = Σ_o ℓ_o(η_o) + nλ γ_oᵀ K_oo γ_o,
    η_o = b + K_oo γ_o + K_oc γ_c,

because the counterfactual rows' linear loss term cancels the K_oc cross term
of the penalty. F is convex. A Newton step solves, with W the diagonal of the
observed rows' Hessians ℓ''_o(η_o) and μ = 2nλ,

    (W K_oo + μ I) Δ = −(ℓ'_o(η_o) + μ γ_o),

and a backtracking line search on F guards it. Under `SquaredLoss` (s = 2,
W = 2I) this is the closed-form system, reached in one step.

The λ path runs from the largest λ down. Each λ starts from the better of
the solution at the previous λ and the minimizer of the second-order
expansion around the constant fit η = b. W changes at every step, so the one
eigendecomposition the squared-loss "direct" solver shares across λ is
replaced by a Cholesky factorization per Newton step.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import scipy.linalg
from scipy.sparse.linalg import LinearOperator, cg

from rieszreg import AugmentedDataset
from rieszreg.losses import Loss

from ..kernels import Kernel
from . import OBlockSystem, SolveResult

# Stop when the optimality residual, relative to the loss gradient, is below
# this in max norm (see `_newton`).
NEWTON_TOL = 1e-9
NEWTON_MAX_ITER = 100
_LINE_SEARCH_MAX_HALVINGS = 40
_ARMIJO = 1e-4
_SLOPE_PROBE = np.linspace(-3.0, 3.0, 13)


def counterfactual_slope(loss: Loss) -> float | None:
    """The constant gradient s of a counterfactual row's loss per unit C, or
    ``None`` if it is not constant in η (the link isn't canonical).

    Probes ``aug_grad_eta`` with D = 0, C = 1 over a grid of η, so it works for
    custom losses too. `SquaredLoss` gives 2, `KLLoss` and `BernoulliLoss` 1.
    """
    n = _SLOPE_PROBE.shape[0]
    g = np.asarray(loss.aug_grad_eta(np.zeros(n), np.ones(n), _SLOPE_PROBE), dtype=float)
    if not np.all(np.isfinite(g)):
        return None
    s = float(np.median(g))
    if np.max(np.abs(g - s)) > 1e-6 * (1.0 + abs(s)):
        return None
    return s


def _newton(
    objective: Callable[[np.ndarray], float],
    gradient_and_step: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, float, int]],
    x: np.ndarray,
) -> tuple[np.ndarray, int, bool, int]:
    """Damped Newton on a convex objective.

    ``gradient_and_step(x)`` returns (∇, Δ, residual, cg_info): the gradient
    of the objective at x, the Newton step, the relative optimality residual
    and the inner CG status (0 when exact). The iteration stops once the
    residual is at most `NEWTON_TOL`. The Newton decrement is no stopping rule
    here: it measures the residual in the kernel's norm, and K_oo is often so
    ill-conditioned (κ ~ 1e12) that a tiny decrement leaves residuals ~1e-4.

    A backtracking line search guards each step. Once the predicted decrease
    is below the objective's rounding error the line search can't tell steps
    apart, and the full step is taken: Newton converges quadratically there.

    Returns (x, iterations, converged, cg_info of the last step).
    """
    f = objective(x)
    cg_info = 0
    for it in range(NEWTON_MAX_ITER + 1):
        grad, step, residual, cg_info = gradient_and_step(x)
        if residual <= NEWTON_TOL:
            return x, it, True, cg_info
        slope = float(grad @ step)  # directional derivative, minus the squared Newton decrement
        if it == NEWTON_MAX_ITER or not slope < 0:
            break
        if -slope <= 1e-12 * (1.0 + abs(f)):
            x = x + step
            f = objective(x)
            continue
        t = 1.0
        for _ in range(_LINE_SEARCH_MAX_HALVINGS):
            x_new = x + t * step
            f_new = objective(x_new)
            if np.isfinite(f_new) and f_new <= f + _ARMIJO * t * slope:
                break
            t *= 0.5
        else:
            break  # no decrease along the step: report non-convergence
        x, f = x_new, f_new
    return x, it, False, cg_info


def _nystrom_preconditioner(K_mm: np.ndarray, sK_nm: np.ndarray, mu: float):
    """P ≈ (S K S + μ I)⁻¹ from the Nyström approximation
    S K S ≈ (S K_nm) K_mm⁻¹ (S K_nm)ᵀ, by Sherman-Morrison-Woodbury as in
    `nystrom_cg._make_preconditioner`. With large weights W the inner matrix
    μ K_mm + K_mn W K_nm can lose positive definiteness to rounding; a jitter
    scaled to its diagonal restores it. It only changes the preconditioner,
    so CG still solves the exact system."""
    inner = mu * K_mm + sK_nm.T @ sK_nm
    scale = float(np.mean(np.diag(inner)))
    for rel_jitter in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        try:
            jittered = inner + rel_jitter * scale * np.eye(inner.shape[0])
            chol = scipy.linalg.cho_factor(jittered, lower=True)
            break
        except np.linalg.LinAlgError:
            continue
    else:
        return lambda v: v / mu

    def apply(v: np.ndarray) -> np.ndarray:
        u = scipy.linalg.cho_solve(chol, sK_nm.T @ v)
        return (v - sK_nm @ u) / mu

    return apply


def solve_newton_dual(
    aug: AugmentedDataset,
    kernel: Kernel,
    lambdas: Sequence[float],
    *,
    loss: Loss,
    base_score: float,
    aug_valid: AugmentedDataset | None = None,
    inner: str = "direct",
    n_landmarks: int | None = None,
    cg_tol: float = 1e-6,
    cg_max_iter: int = 200,
    random_state: int = 0,
    jitter: float = 1e-10,
) -> tuple[list[SolveResult], np.ndarray | None]:
    """Newton path over `lambdas` on the dual (representer) system.

    ``inner="direct"`` solves each Newton step by Cholesky; ``"nystrom_cg"``
    by CG preconditioned with a Nyström approximation of W^{1/2} K_oo W^{1/2}.
    """
    slope_c = counterfactual_slope(loss)
    if slope_c is None:
        raise ValueError(f"{type(loss).__name__} does not have a canonical link.")
    system = OBlockSystem(aug, kernel, aug_valid, jitter)
    K = system.K_tilde
    n_o, n = system.n_o, aug.n_rows
    ones_o = np.ones(n_o)
    C_o = system.pdc_o

    if inner == "nystrom_cg":
        rng = np.random.default_rng(random_state)
        if n_landmarks is None:
            n_landmarks = max(50, int(np.sqrt(n_o)) * 4)
        n_landmarks = min(n_landmarks, n_o)
        landmark_idx = rng.choice(n_o, size=n_landmarks, replace=False)
        K_nm = K[:, landmark_idx]
        K_mm = K_nm[landmark_idx] + 1e-8 * np.eye(n_landmarks)
    elif inner != "direct":
        raise ValueError(f"Unknown inner solver: {inner!r}")

    def newton_step(w: np.ndarray, r: np.ndarray, mu: float) -> tuple[np.ndarray, int]:
        """Δ = −(W K + μ I)⁻¹ r, via (W K + μ I)⁻¹ = [I − S A⁻¹ S K] / μ with
        S = W^{1/2}, A = S K S + μ I (symmetric positive definite)."""
        s = np.sqrt(w)
        sKr = s * (K @ r)
        if inner == "direct":
            A = (s[:, None] * K) * s[None, :]
            A[np.diag_indices(n_o)] += mu
            u = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, lower=True), sKr)
            info = 0
        else:
            precond = _nystrom_preconditioner(K_mm, s[:, None] * K_nm, mu)
            op = LinearOperator((n_o, n_o), matvec=lambda v: s * (K @ (s * v)) + mu * v, dtype=float)
            Mop = LinearOperator((n_o, n_o), matvec=precond, dtype=float)
            u, info = cg(op, sKr, M=Mop, rtol=cg_tol, maxiter=cg_max_iter)
        return -(r - s * u) / mu, int(info)

    order = np.argsort(np.asarray(lambdas, dtype=float))[::-1]  # largest λ first
    results: list[SolveResult | None] = [None] * len(lambdas)
    val_losses = np.full(len(lambdas), np.nan)
    gamma = np.zeros(n_o)
    for i in order:
        lam = float(lambdas[i])
        mu = 2.0 * n * lam
        offset = base_score - (slope_c / mu) * system.K_oc_pdc_c  # b + K_oc γ_c

        def objective(g_o, offset=offset, mu=mu):
            Kg = K @ g_o
            return float(np.sum(loss.aug_loss_eta(ones_o, C_o, offset + Kg)) + 0.5 * mu * (g_o @ Kg))

        def gradient_and_step(g_o, offset=offset, mu=mu):
            Kg = K @ g_o
            eta = offset + Kg
            g = loss.aug_grad_eta(ones_o, C_o, eta)
            r = g + mu * g_o  # optimality residual; the counterfactual rows' is 0
            w = loss.aug_hess_eta(ones_o, C_o, eta, 0.0)
            step, info = newton_step(w, r, mu)
            residual = np.max(np.abs(r)) / (1.0 + np.max(np.abs(g)))
            return K @ r, step, residual, info  # ∇F = K r

        # Starting point. γ_o = 0 is a poor one: η_o is then b + K_oc γ_c, the
        # counterfactual block alone, which can be far out in the tail of the
        # link (α = e^η overflows for KLLoss at small λ). Instead take the
        # minimizer of the second-order expansion of ℓ_o around the constant
        # fit η_o = b, one weighted kernel ridge solve; keep the solution at
        # the previous λ when its objective is lower.
        eta_b = np.full(n_o, base_score)
        w_b = loss.aug_hess_eta(ones_o, C_o, eta_b, 0.0)
        r_b = loss.aug_grad_eta(ones_o, C_o, eta_b) + w_b * (offset - base_score)
        gamma_quad, _ = newton_step(w_b, r_b, mu)
        candidates = [gamma_quad] if i == order[0] else [gamma_quad, gamma]
        f_start = np.array([objective(c) for c in candidates])
        f_start[~np.isfinite(f_start)] = np.inf
        gamma = candidates[int(np.argmin(f_start))]

        gamma, n_iter, converged, cg_info = _newton(objective, gradient_and_step, gamma)

        gamma_full = np.empty(aug.features.shape[0])
        gamma_full[system.o_mask] = gamma
        gamma_full[~system.o_mask] = -slope_c * system.pdc_c / mu
        extra = {
            "lambda": lam, "n_rows": n, "n_o": n_o, "n_c": system.n_c,
            "newton_iter": int(n_iter), "newton_converged": bool(converged),
        }
        if inner == "nystrom_cg":
            extra.update(cg_info=cg_info, n_landmarks=int(n_landmarks))
        results[i] = SolveResult(kind="dual", support=aug.features, gamma=gamma_full, extra=extra)
        if aug_valid is not None:
            eta_v = base_score + system.K_vo @ gamma - (slope_c / mu) * system.K_vc_pdc_c
            val_losses[i] = aug_valid.mean_loss(loss, loss.link_to_alpha(eta_v))

    return results, (val_losses if aug_valid is not None else None)


def solve_newton_rff(
    aug: AugmentedDataset,
    kernel: Kernel,
    lambdas: Sequence[float],
    *,
    loss: Loss,
    base_score: float,
    aug_valid: AugmentedDataset | None = None,
    n_features: int = 1024,
    random_state: int = 0,
) -> tuple[list[SolveResult], np.ndarray | None]:
    """Newton path over `lambdas` in the random-feature primal, η = b + Φ w.

    Minimizes Σ_r ℓ_r(η_r) + nλ ‖w‖². Each step solves
    (Φ_oᵀ W Φ_o + 2nλ I) Δ = −(Φᵀ ℓ'(η) + 2nλ w), a D × D system; forming
    Φ_oᵀ W Φ_o costs O(n_o D²) per step, where the squared-loss solver forms
    Φ_oᵀ Φ_o once for the whole λ path.
    """
    if counterfactual_slope(loss) is None:
        raise ValueError(f"{type(loss).__name__} does not have a canonical link.")
    feat_map = kernel.random_features(aug.features.shape[1], n_features, np.random.default_rng(random_state))
    Phi = feat_map(aug.features)
    D, C = aug.is_original, aug.potential_deriv_coef
    o = D > 0
    Phi_o, C_o, ones_o = Phi[o], C[o], np.ones(int(o.sum()))
    n = aug.n_rows
    Phi_v = feat_map(aug_valid.features) if aug_valid is not None else None
    eye = np.eye(n_features)

    order = np.argsort(np.asarray(lambdas, dtype=float))[::-1]
    results: list[SolveResult | None] = [None] * len(lambdas)
    val_losses = np.full(len(lambdas), np.nan)
    w = np.zeros(n_features)
    for i in order:
        lam = float(lambdas[i])
        mu = 2.0 * n * lam

        def objective(w_, mu=mu):
            return float(np.sum(loss.aug_loss_eta(D, C, base_score + Phi @ w_)) + 0.5 * mu * (w_ @ w_))

        def gradient_and_step(w_, mu=mu):
            eta = base_score + Phi @ w_
            loss_grad = Phi.T @ loss.aug_grad_eta(D, C, eta)
            grad = loss_grad + mu * w_
            h = loss.aug_hess_eta(ones_o, C_o, eta[o], 0.0)
            H = Phi_o.T @ (h[:, None] * Phi_o) + mu * eye
            residual = np.max(np.abs(grad)) / (1.0 + np.max(np.abs(loss_grad)))
            return grad, -scipy.linalg.solve(H, grad, assume_a="pos"), residual, 0

        w, n_iter, converged, _ = _newton(objective, gradient_and_step, w)
        results[i] = SolveResult(
            kind="primal",
            weights=w.copy(),
            feature_map=feat_map,
            extra={
                "lambda": lam, "n_features": n_features,
                "newton_iter": int(n_iter), "newton_converged": bool(converged),
            },
        )
        if Phi_v is not None:
            val_losses[i] = aug_valid.mean_loss(loss, loss.link_to_alpha(base_score + Phi_v @ w))

    return results, (val_losses if aug_valid is not None else None)
