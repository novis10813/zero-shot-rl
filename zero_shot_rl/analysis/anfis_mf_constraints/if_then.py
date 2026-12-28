"""Physical-unit IF-THEN rules of a Gaussian first-order ANFIS on a Cartesian product grid.

Rule k reads `IF x_1 is term AND ... THEN f_k(x) = r_k + sum_d W_kd (x_d - xbar_kd)`, where `xbar_k` is
the firing-weighted mean state of the rule, so `r_k` is the rule's output at the centre of where it fires.
"""

import copy
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_mf_constraints.study import SENSORS, term_names
from zero_shot_rl.latent.anfis import ANFIS, FirstOrderConsequent, rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum


@dataclass(frozen=True)
class SensorTerms:
    """One sensor's terms in stored order, physical units."""

    name: str
    centers: np.ndarray
    sigmas: np.ndarray
    labels: Tuple[str, ...]
    inverted: bool  # stored order is not ascending, so a term index has no fixed meaning


@dataclass(frozen=True)
class Rule:
    index: int
    terms: Tuple[str, ...]
    intercept: float
    slopes: np.ndarray
    xbar: np.ndarray
    q10: np.ndarray
    q90: np.ndarray
    share: float
    dtheta_deg: float


@dataclass(frozen=True)
class RuleTable:
    sensors: Tuple[SensorTerms, ...]
    rules: Tuple[Rule, ...]  # most important first
    temperature: float
    recon_error: float  # table form against the model evaluated in float64
    float32_gap: float  # the model's own float32 forward pass against that float64 value

    @property
    def inverted_sensors(self) -> Tuple[str, ...]:
        return tuple(s.name for s in self.sensors if s.inverted)


def physical_terms(model: ANFIS) -> Tuple[SensorTerms, ...]:
    mean = model.x_mean.double().numpy()
    std = model.x_std.double().numpy()
    out = []
    for i, (name, mem, norm) in enumerate(zip(model.sensor_names, model.memberships, model.input_normalizers)):
        if norm == "symlog_zscore":
            raise ValueError("symlog inputs have no linear physical-unit form")
        loc, scale = (0.0, 1.0) if norm == "none" else (mean[i], std[i])
        centers = mem.centers.detach().double().numpy() * scale + loc
        sigmas = mem.sigma.detach().double().numpy() * scale
        rank = np.argsort(np.argsort(centers, kind="stable"), kind="stable")
        names = term_names(name, len(centers))
        out.append(SensorTerms(
            name, centers, sigmas, tuple(names[r] for r in rank), bool((np.diff(centers) <= 0).any())
        ))
    return tuple(out)


def firing_from_terms(sensors: Sequence[SensorTerms], grid: np.ndarray, x: np.ndarray, temperature: float) -> np.ndarray:
    """Normalised firing `[N, R]` computed from the physical centers and widths alone."""
    log_w = np.zeros((len(x), len(grid)))
    for i, s in enumerate(sensors):
        log_mu = -0.5 * ((x[:, i : i + 1] - s.centers) / s.sigmas) ** 2
        log_w += log_mu[:, grid[:, i]]
    log_w /= temperature
    log_w -= log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    return w / w.sum(axis=1, keepdims=True)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    index = np.searchsorted(cum, np.asarray(qs) * cum[-1])
    return values[order][np.minimum(index, len(values) - 1)]


def _check_supported(model: ANFIS) -> None:
    if not isinstance(model.consequent, FirstOrderConsequent):
        raise ValueError("IF-THEN extraction needs a first-order consequent")
    if (model.rule_mode, model.t_norm, model.normalize_firing) != ("cartesian", "product", True):
        raise ValueError("IF-THEN extraction needs a normalised product-t-norm Cartesian grid")
    if model.out_dim != 1 or model.output_activation != "identity":
        raise ValueError("IF-THEN extraction needs one identity output")


@torch.no_grad()
def build_rule_table(model: ANFIS, sensors: torch.Tensor, backward: torch.Tensor) -> RuleTable:
    """Extract the rules on reference states and check that they rebuild the model's output."""
    _check_supported(model)
    exact = copy.deepcopy(model).double()
    terms = physical_terms(exact)
    grid = exact.rule_indices.numpy()
    x = sensors.double().numpy()

    std = np.array([1.0 if n == "none" else float(s) for n, s in zip(exact.input_normalizers, exact.x_std)])
    mean = np.array([0.0 if n == "none" else float(m) for n, m in zip(exact.input_normalizers, exact.x_mean)])
    weight = exact.consequent.weight.numpy()[:, 0, :]
    bias = exact.consequent.bias.numpy()[:, 0]
    slopes = weight / std

    w = firing_from_terms(terms, grid, x, exact.temperature)
    mass = w.sum(axis=0)
    xbar = (w.T @ x) / mass[:, None]
    intercept = bias + (slopes * (xbar - mean)).sum(axis=1)

    f = intercept + np.stack([(x - xbar[k]) @ slopes[k] for k in range(len(grid))], axis=1)
    y = exact(sensors.double()).numpy()[:, 0]
    recon_error = float(np.abs((w * f).sum(axis=1) - y).max())
    float32_gap = float(np.abs(model(sensors).double().numpy()[:, 0] - y).max())

    u = rule_contributions(exact, sensors.double(), backward.double())
    total = u.sum(0)
    z = latent_from_sum(total)

    rules = []
    for k in range(len(grid)):
        quantiles = np.stack([_weighted_quantiles(x[:, i], w[:, k], (0.1, 0.9)) for i in range(x.shape[1])])
        rules.append(Rule(
            index=k,
            terms=tuple(terms[i].labels[grid[k, i]] for i in range(len(terms))),
            intercept=float(intercept[k]),
            slopes=slopes[k],
            xbar=xbar[k],
            q10=quantiles[:, 0],
            q90=quantiles[:, 1],
            share=float(mass[k] / len(x)),
            dtheta_deg=angle_deg(z, latent_from_sum(total - u[k])),
        ))
    rules.sort(key=lambda r: (-r.dtheta_deg, r.index))
    return RuleTable(terms, tuple(rules), float(exact.temperature), recon_error, float32_gap)


def number(value: float) -> str:
    """Three significant figures, safe inside LaTeX math."""
    text = f"{value:.3g}"
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def consequent_latex(table: RuleTable, rule: Rule) -> str:
    text = number(rule.intercept)
    for sensor, slope, centre in zip(table.sensors, rule.slopes, rule.xbar):
        sign = "-" if slope < 0 else "+"
        shift = f"+ {number(-centre)}" if centre < 0 else f"- {number(centre)}"
        text += rf" {sign} {number(abs(slope))}\,({SENSORS[sensor.name].symbol} {shift})"
    return f"${text}$"


def condition_text(table: RuleTable, rule: Rule) -> str:
    return ", ".join(
        f"${SENSORS[s.name].symbol}$ {term}{' †' if s.inverted else ''}"
        for s, term in zip(table.sensors, rule.terms)
    )


def markdown(table: RuleTable, top: int = 0, ranges: bool = True) -> str:
    """Rules as a MkDocs/Notion table; `top` keeps the most important ones."""
    rules = table.rules[:top] if top else table.rules
    head = ["Rule", "IF", "THEN $f_k$"]
    if ranges:
        head.append("Active range $[q_{10}, q_{90}]$")
    head += ["Share (%)", r"$\Delta\theta_k$ (deg)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rule in rules:
        cells = [str(rule.index), condition_text(table, rule), consequent_latex(table, rule)]
        if ranges:
            cells.append(", ".join(
                f"${SENSORS[s.name].symbol}$ [{lo:.3g}, {hi:.3g}]"
                for s, lo, hi in zip(table.sensors, rule.q10, rule.q90)
            ))
        cells += [f"{100 * rule.share:.1f}", f"{rule.dtheta_deg:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def terms_text(table: RuleTable) -> str:
    """One line per sensor naming each term's physical center and width."""
    lines = []
    for s in table.sensors:
        parts = ", ".join(
            f"{label} $c={number(c)}$ $\\sigma={number(w)}$" for label, c, w in zip(s.labels, s.centers, s.sigmas)
        )
        flag = " † stored order inverted" if s.inverted else ""
        lines.append(f"- ${SENSORS[s.name].symbol}$, {SENSORS[s.name].label}: {parts}{flag}")
    return "\n".join(lines)


def as_record(table: RuleTable) -> dict:
    """Full-precision JSON form; the printed tables are rounded."""
    return {
        "temperature": table.temperature,
        "recon_error": table.recon_error,
        "float32_gap": table.float32_gap,
        "sensors": [
            {"name": s.name, "centers": s.centers.tolist(), "sigmas": s.sigmas.tolist(),
             "labels": list(s.labels), "inverted": s.inverted}
            for s in table.sensors
        ],
        "rules": [
            {"index": r.index, "terms": list(r.terms), "intercept": r.intercept, "slopes": r.slopes.tolist(),
             "xbar": r.xbar.tolist(), "q10": r.q10.tolist(), "q90": r.q90.tolist(), "share": r.share,
             "dtheta_deg": r.dtheta_deg}
            for r in table.rules
        ],
    }
