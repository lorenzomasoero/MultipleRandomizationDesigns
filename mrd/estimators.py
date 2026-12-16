"""Estimators from one observed assignment: type means, Sigma-hat (Theorem 4.4), conservative variance."""
import numpy as np
from scipy.stats import norm
from .design import SMRD, Assignment


def _block(y_obs: np.ndarray, a: Assignment, g: int) -> np.ndarray:
    return y_obs[np.ix_(a.rows(g), a.cols(g))]


def type_estimates(y_obs: np.ndarray, a: Assignment) -> np.ndarray:
    """Yhat_g: average observed outcome over pairs of type g. y_obs has shape (I, J)."""
    return np.array([_block(y_obs, a, g).mean() for g in range(4)])


def sigma_hat(y_obs: np.ndarray, a: Assignment, d: SMRD) -> np.ndarray:
    """Unbiased estimates of Var(Yhat_g), Theorem 4.4 (v5: corrections use J and I)."""
    out = np.empty(4)
    for g in range(4):
        x = _block(y_obs, a, g); Ig, Jg = x.shape
        m, rm, cm = x.mean(), x.mean(1, keepdims=True), x.mean(0, keepdims=True)
        sB, sS, sBS = ((rm - m) ** 2).mean(), ((cm - m) ** 2).mean(), ((x - rm - cm + m) ** 2).mean()
        aB, aS = d.alpha(g)
        main = (aB * sB + aS * sS + aB * aS * sBS) / ((1 - aB) * (1 - aS))
        row_corr = aB / (1 - aB) * (d.J - Jg) / (d.J * (Jg - 1)) * ((x - rm) ** 2).mean()
        col_corr = aS / (1 - aS) * (d.I - Ig) / (d.I * (Ig - 1)) * ((x - cm) ** 2).mean()
        out[g] = main - row_corr - col_corr
    return out


def tau_hat(y_obs: np.ndarray, a: Assignment, beta) -> float:
    return float(np.asarray(beta, float) @ type_estimates(y_obs, a))


def conservative_variance(sig: np.ndarray, beta, bound: str = "young") -> float:
    """Upper bound on Var(tau_hat(beta)) from Sigma-hat.

    young: sum_g b_g^2 S_g + sum_{g<h} |b_g b_h| (S_g + S_h)   (eq. 15, v5). Linear in S,
           hence conservative in expectation in every finite sample.
    cs:    (sum_g |b_g| sqrt(S_g))^2  (Cauchy-Schwarz). Never wider than young, but the
           plug-in is not guaranteed conservative in expectation (sqrt is concave).
    """
    b = np.abs(np.asarray(beta, float))
    if bound == "young":
        return float(np.sum(b ** 2 * sig) + sum(b[g] * b[h] * (sig[g] + sig[h]) for g in range(4) for h in range(g + 1, 4)))
    if bound == "cs":
        return float(np.sum(b * np.sqrt(np.clip(sig, 0, None))) ** 2)
    raise ValueError(bound)


def confidence_interval(y_obs, a: Assignment, d: SMRD, beta, level=0.95, bound="young"):
    t = tau_hat(y_obs, a, beta)
    se = np.sqrt(max(conservative_variance(sigma_hat(y_obs, a, d), beta, bound), 0.0))
    z = norm.ppf(0.5 + level / 2)
    return t - z * se, t + z * se
