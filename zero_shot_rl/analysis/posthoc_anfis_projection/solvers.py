"""Pure math of the post-hoc ANFIS projection (docs/posthoc-anfis-projection/stage-a-plan.md §2).

Everything here is numpy (float64) except the ANFIS feature map and the exact physical gradient, which go
through ``zero_shot_rl.latent.anfis``. No file, GPU or environment access, so each function is unit-testable.

Parameter layout: ``theta [K * p]`` is rule-major, ``theta[p*k:p*k+p] = (W_k (p - 1 slopes), b_k)``, the column
order of ``zero_shot_rl.latent.anfis.rule_basis``; ``p = params_per_rule`` defaults to the 4-sensor 5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from zero_shot_rl.analysis.posthoc_anfis_projection import config as C
from zero_shot_rl.latent.anfis import ANFIS

# ---------------------------------------------------------------------------------------------
# Shared basis and the latent map M
# ---------------------------------------------------------------------------------------------


def quantile_model(sensors: torch.Tensor, anfis_config: Optional[Mapping] = None) -> ANFIS:
    """The shared fixed-membership ANFIS: quantile-initialized once on ``sensors [N, 4]`` and then frozen (float64)."""
    model = ANFIS(**(C.ANFIS_CONFIG if anfis_config is None else anfis_config))
    model.init_from_data(sensors.float())
    return model.double().eval()


def design_matrix(model: ANFIS, x: torch.Tensor) -> torch.Tensor:
    """Phi(x) [N, 180] with ``model(x) == Phi @ theta``; differentiable in ``x`` (``rule_basis`` is not)."""
    xn = model.normalize(x)
    w = model.firing_weights(x)
    x1 = torch.cat([xn, torch.ones_like(xn[:, :1])], dim=1)
    return (w.unsqueeze(2) * x1.unsqueeze(1)).reshape(x.shape[0], -1)


def feature_matrix(model: ANFIS, sensors: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return design_matrix(model, sensors.to(torch.float64)).numpy()


def mapping_matrix(backward: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """M = B^T Phi / N [d_z, 180]."""
    if backward.shape[0] != phi.shape[0]:
        raise ValueError(f"{backward.shape[0]} backward rows but {phi.shape[0]} feature rows")
    return backward.T @ phi / phi.shape[0]


def scale_fix(theta: np.ndarray, m: np.ndarray, radius: float = C.Z_NORM) -> np.ndarray:
    """theta~ = radius / ||M theta|| * theta, so that ||M theta~|| = radius."""
    norm = float(np.linalg.norm(m @ theta))
    if norm <= 0.0:
        raise ValueError("M theta = 0 cannot be scale-fixed")
    return theta * (radius / norm)


def latent_of(theta: np.ndarray, m: np.ndarray, radius: float = C.Z_NORM) -> np.ndarray:
    """z(theta) = radius * M theta / ||M theta||."""
    u = m @ theta
    return radius * u / np.linalg.norm(u)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def sphere_samples(n: int, dim: int, seed: int, radius: float = C.Z_NORM) -> np.ndarray:
    """``n`` seeded vectors uniform on the sphere of the given radius."""
    g = np.random.default_rng(seed).standard_normal((n, dim))
    return radius * g / np.linalg.norm(g, axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------
# Primary solver: dimensionless Ridge and the norm-budget trust region
# ---------------------------------------------------------------------------------------------


class RidgePath:
    """Ridge solutions ``(M^T M + alpha sigma_max^2 I)^-1 M^T z`` for one ``(M, z)`` from a single SVD."""

    def __init__(self, m: np.ndarray, z: np.ndarray):
        if m.shape[0] > m.shape[1]:
            raise ValueError("RidgePath needs M with at most as many rows as columns")
        self.m, self.z = m, z
        u, self.s, self.vt = np.linalg.svd(m, full_matrices=False)
        self.c = u.T @ z
        self.smax2 = float(self.s[0] ** 2)

    def _coeff(self, alpha: float) -> np.ndarray:
        return self.s / (self.s**2 + alpha * self.smax2) * self.c

    def theta(self, alpha: float) -> np.ndarray:
        """Unscaled Ridge solution."""
        return self.vt.T @ self._coeff(alpha)

    def fixed_norm(self, alpha: float) -> float:
        """||theta~(alpha)||_2 of the scale-fixed solution, without forming theta."""
        coeff = self._coeff(alpha)
        return C.Z_NORM * float(np.linalg.norm(coeff) / np.linalg.norm(self.s * coeff))

    def cosine(self, alpha: float) -> float:
        coeff = self._coeff(alpha)
        mc = self.s * coeff
        return float(mc @ self.c / (np.linalg.norm(mc) * np.linalg.norm(self.c)))

    def solution(self, alpha: float) -> np.ndarray:
        """Scale-fixed theta~(alpha) with ||M theta~|| = sqrt(d_z)."""
        return scale_fix(self.theta(alpha), self.m)


@dataclass(frozen=True)
class TrustRegion:
    """``theta~(rho)``: the Ridge-path solution of cos-maximal fidelity inside ``||theta~|| <= rho``.

    ``binding`` is False when the unregularized solution already fits the budget (``alpha`` is then the lower
    search bound); ``feasible`` is False when even the strongest regularization exceeds ``rho``.
    """

    theta: np.ndarray
    alpha: float
    norm: float
    cosine: float
    binding: bool
    feasible: bool


def trust_region(path: RidgePath, rho: float, alpha_lo: float = 1e-12, alpha_hi: float = 1e6, iters: int = 200) -> TrustRegion:
    """Monotone bisection on log alpha: ``||theta~(alpha)||`` decreases in alpha, so the smallest alpha within budget wins."""
    if path.fixed_norm(alpha_lo) <= rho:
        alpha, binding, feasible = alpha_lo, False, True
    elif path.fixed_norm(alpha_hi) > rho:
        alpha, binding, feasible = alpha_hi, True, False
    else:
        lo, hi = math.log(alpha_lo), math.log(alpha_hi)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if path.fixed_norm(math.exp(mid)) > rho:
                lo = mid
            else:
                hi = mid
        alpha, binding, feasible = math.exp(hi), True, True
    theta = path.solution(alpha)
    return TrustRegion(theta, alpha, float(np.linalg.norm(theta)), path.cosine(alpha), binding, feasible)


# ---------------------------------------------------------------------------------------------
# Secondary solvers: column-standardized Elastic-Net and rule-level group lasso
# ---------------------------------------------------------------------------------------------


def standardize_columns(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit-norm columns ``Mn = M / norms`` (zero columns are left at zero)."""
    norms = np.linalg.norm(m, axis=0)
    return m / np.where(norms > 0, norms, 1.0), norms


def elastic_net(mn: np.ndarray, z: np.ndarray, l1: float, l2: float, w0: Optional[np.ndarray] = None, tol: float = C.EN_TOL, max_iter: int = 20000) -> np.ndarray:
    """Cyclic coordinate descent for ``1/2 ||z - Mn w||^2 + l1 ||w||_1 + l2/2 ||w||^2`` (no 1/(2N) factor, no intercept).

    ``Mn`` has unit-norm columns, so each coordinate update is ``soft(rho_j, l1) / (1 + l2)``. Stops when no
    coordinate moves more than ``tol``.
    """
    gram, corr = mn.T @ mn, mn.T @ z
    w = np.zeros(mn.shape[1]) if w0 is None else w0.copy()
    for _ in range(max_iter):
        biggest = 0.0
        for j in range(mn.shape[1]):
            rho = corr[j] - gram[j] @ w + gram[j, j] * w[j]
            new = math.copysign(max(abs(rho) - l1, 0.0), rho) / (gram[j, j] + l2)
            if new != w[j]:
                biggest = max(biggest, abs(new - w[j]))
                w[j] = new
        if biggest < tol:
            break
    return w


def group_lasso(mn: np.ndarray, z: np.ndarray, l1: float, l2: float, group_size: int = C.PARAMS_PER_RULE, w0: Optional[np.ndarray] = None, tol: float = C.EN_TOL, max_iter: int = 50000) -> np.ndarray:
    """FISTA for ``1/2 ||z - Mn w||^2 + l1 sum_g ||w_g||_2 + l2/2 ||w||^2`` over contiguous groups (one per rule)."""
    n = mn.shape[1]
    lip = float(np.linalg.norm(mn, 2) ** 2) + l2
    w = np.zeros(n) if w0 is None else w0.copy()
    y, t = w.copy(), 1.0
    for _ in range(max_iter):
        v = (y - (mn.T @ (mn @ y - z) + l2 * y) / lip).reshape(-1, group_size)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        new = (v * np.maximum(1.0 - (l1 / lip) / np.maximum(norms, 1e-300), 0.0)).reshape(-1)
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = new + (t - 1.0) / t_new * (new - w)
        done = float(np.max(np.abs(new - w))) < tol
        w, t = new, t_new
        if done:
            break
    return w


def sparse_path(m: np.ndarray, z: np.ndarray, betas: Sequence[float], kind: str = "elastic_net", lambda2: float = C.EN_LAMBDA2, group_size: int = C.PARAMS_PER_RULE) -> dict:
    """Scale-fixed ``theta~`` for each dimensionless ``beta = lambda_1 / lambda_1,max`` (warm start, strongest first).

    The design is the column-standardized ``Mn``, so ``lambda_1,max`` is ``||Mn^T z||_inf`` (elastic net) or
    ``max_g ||Mn_g^T z||_2`` (group lasso) and ``lambda_2 = lambda2 * sigma_max^2(Mn)``. Returns ``{beta: theta~}``
    in the original parameterization (``theta = w / column norms``).
    """
    if kind not in ("elastic_net", "group_lasso"):
        raise ValueError(f"kind must be elastic_net or group_lasso, got {kind!r}")
    mn, norms = standardize_columns(m)
    corr = mn.T @ z
    if kind == "elastic_net":
        l1_max = float(np.max(np.abs(corr)))
    else:
        l1_max = float(np.max(np.linalg.norm(corr.reshape(-1, group_size), axis=1)))
    l2 = lambda2 * float(np.linalg.norm(mn, 2) ** 2)
    solve = elastic_net if kind == "elastic_net" else partial(group_lasso, group_size=group_size)
    out, w = {}, None
    for beta in sorted(betas, reverse=True):
        w = solve(mn, z, beta * l1_max, l2, w0=w)
        theta = np.where(norms > 0, w / np.where(norms > 0, norms, 1.0), 0.0)
        out[beta] = scale_fix(theta, m)
    return out


# ---------------------------------------------------------------------------------------------
# Fidelity metrics
# ---------------------------------------------------------------------------------------------


def pearson_r2(pred: np.ndarray, true: np.ndarray) -> float:
    if np.std(pred) == 0 or np.std(true) == 0:
        return 0.0
    return float(np.corrcoef(pred, true)[0, 1] ** 2)


class OracleR2:
    """Pearson r^2 ceiling of the OLS projection of a target reward onto span(Phi); one QR serves every target."""

    def __init__(self, phi: np.ndarray):
        self.q, _ = np.linalg.qr(phi)

    def __call__(self, true: np.ndarray) -> float:
        return pearson_r2(self.q @ (self.q.T @ true), true)


def oracle_r2(phi: np.ndarray, true: np.ndarray) -> float:
    return OracleR2(phi)(true)


def mean_offset_norm(pred: np.ndarray, true: np.ndarray, backward_mean: np.ndarray) -> float:
    """Size of the z shift caused by the additive offset ``mean(pred) - mean(true)``: ``|offset| * ||E[B]||``."""
    return float(abs(np.mean(pred) - np.mean(true)) * np.linalg.norm(backward_mean))


def retention(j_proj: np.ndarray, j_base: np.ndarray) -> float:
    """Ratio of mean returns J(z_proj) / J(z_base)."""
    return float(np.mean(j_proj) / np.mean(j_base))


# ---------------------------------------------------------------------------------------------
# Exact expected physical gradient (View B)
# ---------------------------------------------------------------------------------------------


def expected_physical_gradient(model: ANFIS, sensors: torch.Tensor, theta: np.ndarray, standardize: bool = True) -> np.ndarray:
    """``g_d = E_ref[d r_theta / d x_d]`` [D] by autograd through the full map (memberships, softmax firing,
    input normalization and the consequent slopes), with ``r`` first scaled to unit variance on ``sensors``."""
    x = sensors.detach().to(torch.float64).clone().requires_grad_(True)
    r = design_matrix(model, x) @ torch.as_tensor(theta, dtype=torch.float64)
    (grad,) = torch.autograd.grad(r.sum(), x)
    g = grad.mean(0)
    if standardize:
        g = g / r.detach().std(unbiased=False)
    return g.numpy()


# ---------------------------------------------------------------------------------------------
# RQ2B: aligned scores, rule transplant and controls
# ---------------------------------------------------------------------------------------------


def rule_dictionary(m: np.ndarray, theta: np.ndarray, params_per_rule: int = C.PARAMS_PER_RULE) -> np.ndarray:
    """``u^(k) = M[:, rule k] theta[rule k]`` [K, d_z]; the rows sum to ``M theta``."""
    k = theta.shape[0] // params_per_rule
    return np.einsum("dkp,kp->kd", m.reshape(m.shape[0], k, params_per_rule), theta.reshape(k, params_per_rule))


def aligned_scores(du_rules: np.ndarray, du: np.ndarray) -> np.ndarray:
    """``s_k = <du^(k), du> / ||du||``; they sum to ``||du||``."""
    return du_rules @ du / np.linalg.norm(du)


def top_k_rules(scores: np.ndarray, k: int) -> np.ndarray:
    return np.sort(np.argsort(-scores, kind="stable")[:k])


def transplant(theta_source: np.ndarray, theta_target: np.ndarray, rules: Sequence[int], params_per_rule: int = C.PARAMS_PER_RULE) -> np.ndarray:
    """``theta_source`` with the parameter blocks of ``rules`` taken from ``theta_target`` (both scale-fixed)."""
    out = theta_source.copy().reshape(-1, params_per_rule)
    idx = np.asarray(rules, dtype=int)
    out[idx] = theta_target.reshape(-1, params_per_rule)[idx]
    return out.reshape(-1)


def uniform_subsets(n_rules: int, k: int, n: int, rng: np.random.Generator) -> List[np.ndarray]:
    """``n`` distinct uniform random ``k``-subsets."""
    seen, out = set(), []
    while len(out) < n:
        subset = tuple(sorted(rng.choice(n_rules, size=k, replace=False).tolist()))
        if subset not in seen:
            seen.add(subset)
            out.append(np.array(subset))
    return out


def mass_matched_subsets(scores: np.ndarray, k: int, n: int, rng: np.random.Generator, tol: float = C.MASS_TOLERANCE, max_tries: int = 50000) -> Tuple[List[np.ndarray], np.ndarray]:
    """``n`` random ``k``-subsets other than the top-``k`` set whose summed score is within ``tol`` (relative) of the
    top-``k`` mass. If fewer than ``n`` qualify the closest ones fill in; the returned relative errors say which."""
    top = tuple(top_k_rules(scores, k).tolist())
    target = float(scores[list(top)].sum())
    draws = np.sort(np.argsort(rng.random((max_tries, scores.shape[0])), axis=1)[:, :k], axis=1)
    draws = np.unique(draws, axis=0)
    draws = draws[[tuple(row) != top for row in draws.tolist()]]
    err = np.abs(scores[draws].sum(1) - target) / max(abs(target), 1e-12)
    inside = np.flatnonzero(err <= tol)
    if inside.size >= n:
        pick = rng.choice(inside, size=n, replace=False)
    else:
        pick = np.argsort(err, kind="stable")[:n]
    return [draws[i] for i in pick], err[pick]


@dataclass(frozen=True)
class SvdControl:
    """Non-rule control: ``du`` projected on the top-``m`` left singular vectors of M, scaled by ``t``."""

    z: np.ndarray
    m: int
    t: float
    cosine: float


def svd_control(m: np.ndarray, u_source: np.ndarray, du: np.ndarray, z_target: np.ndarray, target_cos: float, grid: int = 400) -> SvdControl:
    """Smallest top-singular group ``m`` whose scaled projection of ``du`` reaches ``cos(z, z_target) == target_cos``.

    ``z = u_source + t P_m du``; ``t in [0, 1]`` is found by bisection on the first grid crossing, so the cosine
    matches ``target_cos`` to numerical precision. ``m = 50`` with ``t = 1`` is the target itself.
    """
    left = np.linalg.svd(m, full_matrices=False)[0]

    def cos_at(p: np.ndarray, t: float) -> float:
        return cosine(u_source + t * p, z_target)

    if cos_at(du, 0.0) >= target_cos:
        return SvdControl(latent_of_vector(u_source), 0, 0.0, cos_at(du, 0.0))
    for k in range(1, left.shape[1] + 1):
        p = left[:, :k] @ (left[:, :k].T @ du)
        ts = np.linspace(0.0, 1.0, grid + 1)
        hit = [i for i, t in enumerate(ts) if cos_at(p, t) >= target_cos]
        if not hit:
            continue
        lo, hi = ts[hit[0] - 1], ts[hit[0]]
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cos_at(p, mid) < target_cos else (lo, mid)
        return SvdControl(latent_of_vector(u_source + hi * p), k, float(hi), cos_at(p, hi))
    raise RuntimeError("target cosine unreachable; du may not point from u_source to z_target")


def latent_of_vector(u: np.ndarray, radius: float = C.Z_NORM) -> np.ndarray:
    return radius * u / np.linalg.norm(u)


def recovery_fraction(j_x: np.ndarray, j_source: np.ndarray, j_target: np.ndarray) -> float:
    """``(J_x - J_source) / (J_target - J_source)`` of mean returns."""
    return float((np.mean(j_x) - np.mean(j_source)) / (np.mean(j_target) - np.mean(j_source)))


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def paired_bootstrap(fn: Callable[..., float], *arrays: np.ndarray, n_boot: int = C.N_BOOT, seed: int = C.BOOT_SEED, ci: float = C.CI) -> Tuple[float, float, float]:
    """``(fn(*arrays), lo, hi)``: percentile CI of ``fn`` over resamples of the shared rows (axis 0) of all ``arrays``."""
    n = arrays[0].shape[0]
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("paired bootstrap arrays need the same length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    stats = np.array([fn(*(a[i] for a in arrays)) for i in idx])
    lo, hi = np.percentile(stats, [50 * (1 - ci), 50 * (1 + ci)])
    return float(fn(*arrays)), float(lo), float(hi)


def mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a) - np.mean(b))


def ci_excludes_zero(lo: float, hi: float) -> bool:
    return lo > 0.0 or hi < 0.0


def mean_sensor_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """1D Wasserstein distance averaged over the sensor columns of ``a [n, D]`` and ``b [m, D]``."""
    return float(np.mean([wasserstein_distance(a[:, d], b[:, d]) for d in range(a.shape[1])]))


# ---------------------------------------------------------------------------------------------
# RQ3 geometry: geodesic normal charts of the latent sphere
# ---------------------------------------------------------------------------------------------


def plane_basis(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Orthonormal basis [2, d_z] of ``span{z1, z2}`` (Gram-Schmidt)."""
    e1 = z1 / np.linalg.norm(z1)
    e2 = z2 - (z2 @ e1) * e1
    n2 = np.linalg.norm(e2)
    if n2 < 1e-9 * np.linalg.norm(z2):
        raise ValueError("z1 and z2 are collinear; no unique plane")
    return np.stack([e1, e2 / n2])


def principal_angle_deg(b1: np.ndarray, b2: np.ndarray) -> float:
    """Largest principal angle between two planes given by orthonormal bases [2, d_z]."""
    smin = float(np.clip(np.linalg.svd(b1 @ b2.T, compute_uv=False).min(), -1.0, 1.0))
    return math.degrees(math.acos(smin))


@dataclass(frozen=True)
class GeodesicChart:
    """Geodesic normal chart of the latent sphere: ``z(a, b) = exp_mu(radius (a e1 + b e2))`` with ``a, b`` in radians."""

    mu: np.ndarray
    basis: np.ndarray
    r_max: float

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.mu))


def geodesic_chart(hats: np.ndarray, a: int, b: int, prefer: int, radius: float = C.Z_NORM) -> GeodesicChart:
    """Chart centered at the spherical midpoint of ``hats[a]`` and ``hats[b]`` (rows on the sphere), ``e1`` toward ``hats[b]``.

    ``e2`` is ``log_mu(hats[prefer])`` orthogonalized against ``e1``; if that is degenerate, the first principal
    direction of the remaining centroid logs. ``r_max = min(1.2 * widest centroid angle, 0.95 pi)``.
    """
    mid = hats[a] + hats[b]
    if np.linalg.norm(mid) < 1e-9 * radius:
        raise ValueError("antipodal centroids have no midpoint")
    mu = radius * mid / np.linalg.norm(mid)
    logs = np.stack([sphere_log(mu, h) for h in hats])
    e1 = logs[b] / np.linalg.norm(logs[b])
    resid = logs - np.outer(logs @ e1, e1)
    if np.linalg.norm(resid[prefer]) > 1e-6 * radius:
        e2 = resid[prefer] / np.linalg.norm(resid[prefer])
    else:
        vt = np.linalg.svd(resid, full_matrices=False)[2]
        if np.linalg.norm(resid) < 1e-6 * radius:
            raise ValueError("centroids are geodesically collinear; no unique chart")
        e2 = vt[0]
    r_max = min(1.2 * float(np.linalg.norm(logs, axis=1).max()) / radius, 0.95 * math.pi)
    return GeodesicChart(mu, np.stack([e1, e2]), r_max)


def chart_grid(chart: GeodesicChart, n: int = C.GRID) -> Tuple[np.ndarray, np.ndarray]:
    """``(coords [n*n, 2], z [n*n, d_z])``: every grid point lies exactly on the sphere."""
    axis = np.linspace(-chart.r_max, chart.r_max, n)
    a, b = np.meshgrid(axis, axis, indexing="ij")
    coords = np.stack([a.ravel(), b.ravel()], axis=1)
    return coords, np.stack([sphere_exp(chart.mu, chart.radius * c @ chart.basis) for c in coords])


def chart_coordinates(z: np.ndarray, chart: GeodesicChart) -> Tuple[np.ndarray, np.ndarray]:
    """``(coords [n, 2], off_chart [n])`` of latents ``z [n, d_z]``: radians in the chart and the residual tangent length (z units)."""
    logs = np.stack([sphere_log(chart.mu, row) for row in np.atleast_2d(z)])
    coords = logs @ chart.basis.T / chart.radius
    return coords, np.linalg.norm(logs - chart.radius * coords @ chart.basis, axis=1)


def sphere_residual(z: np.ndarray, radius: float = C.Z_NORM) -> np.ndarray:
    """``||z|| - radius``: how far a point sits off the sphere the latents live on."""
    return np.linalg.norm(z, axis=-1) - radius


def sphere_log(mu: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Tangent vector at ``mu`` pointing to ``z`` (same sphere radius, geodesic length ``radius * angle``)."""
    radius = float(np.linalg.norm(mu))
    c = np.clip(mu @ z / (radius * np.linalg.norm(z)), -1.0, 1.0)
    v = z * (radius / np.linalg.norm(z)) - c * mu
    n = np.linalg.norm(v)
    return np.zeros_like(mu) if n < 1e-12 else v * (radius * math.acos(c) / n)


def sphere_exp(mu: np.ndarray, v: np.ndarray) -> np.ndarray:
    radius = float(np.linalg.norm(mu))
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return mu.copy()
    angle = n / radius
    return math.cos(angle) * mu + math.sin(angle) * radius * v / n


def karcher_mean(zs: np.ndarray, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Riemannian mean of latents on their common sphere (radius = mean norm), by log/exp fixed-point iteration."""
    radius = float(np.mean(np.linalg.norm(zs, axis=1)))
    mu = radius * zs.mean(0) / np.linalg.norm(zs.mean(0))
    for _ in range(iters):
        step = np.mean([sphere_log(mu, z * radius / np.linalg.norm(z)) for z in zs], axis=0)
        mu = sphere_exp(mu, step)
        if np.linalg.norm(step) < tol:
            break
    return mu


# ---------------------------------------------------------------------------------------------
# Pre-registered verdicts (§5)
# ---------------------------------------------------------------------------------------------


def rq1_verdict(cos_med: float, cos_null_p95: float, r2_med: float, r2_null_p95: float, retention_med: float, retention_ci_lo: float) -> str:
    """Confirmed / Falsified / Inconclusive at the shared budget rho_task (Ridge)."""
    if cos_med <= cos_null_p95 or retention_med < C.RETENTION_FALSIFY:
        return "falsified"
    if r2_med > r2_null_p95 and retention_med >= C.RETENTION_CONFIRM and retention_ci_lo >= C.RETENTION_CI_LOWER:
        return "confirmed"
    return "inconclusive"


def rq2a_verdict(recovery: float) -> str:
    """Share of the gap to the target recovered by the learned-MF rho_task projection."""
    if recovery >= C.REACH_OPTIMIZATION:
        return "optimization_limit"
    if recovery < C.REACH_BASIS:
        return "basis_norm_limit"
    return "mixed"


def shares_reportable(unreached: float, rule_choice: float, total_ci: Tuple[float, float]) -> bool:
    """Percentage shares of the gap are reported only if both terms share a sign and the total gap CI excludes 0."""
    return unreached * rule_choice > 0 and ci_excludes_zero(*total_ci)
