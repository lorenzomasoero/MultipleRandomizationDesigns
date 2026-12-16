"""Population quantities: type means, exact covariance of the type estimators (Theorem 4.3).

Theorem 4.3 (v5) in covariance form. With kappa = 2 nu,
    Cov(Yhat_g, Yhat_h) = k^B c^B_gh + k^S c^S_gh + k^B k^S c^BS_gh,
where c^x_gh is the population covariance of the buyer (row), seller (column) or
interaction deviations of types g and h (so zeta^x_gh = 2 c^x_gh), and
    k^B = alpha^B_g if g and h share the buyer side, else -1/(I-1)
    k^S = alpha^S_g if g and h share the seller side, else -1/(J-1).
"""
import numpy as np
from .design import SMRD, BUYER_TREATED, SELLER_TREATED


def type_means(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=(1, 2))


def _deviations(y: np.ndarray):
    m = y.mean(axis=(1, 2), keepdims=True)
    r = y.mean(axis=2, keepdims=True) - m            # buyer deviations, (4, I, 1)
    c = y.mean(axis=1, keepdims=True) - m            # seller deviations, (4, 1, J)
    e = y - y.mean(axis=2, keepdims=True) - y.mean(axis=1, keepdims=True) + m
    return r[:, :, 0], c[:, 0, :], e


def covariance_matrix(y: np.ndarray, d: SMRD) -> np.ndarray:
    """Exact 4x4 covariance matrix of (Yhat_cc, Yhat_ib, Yhat_is, Yhat_tr) under design d."""
    r, c, e = _deviations(y)
    cB, cS = r @ r.T / d.I, c @ c.T / d.J
    cBS = np.einsum("gij,hij->gh", e, e) / (d.I * d.J)
    C = np.empty((4, 4))
    for g in range(4):
        aB, aS = d.alpha(g)
        for h in range(4):
            kB = aB if BUYER_TREATED[g] == BUYER_TREATED[h] else -1 / (d.I - 1)
            kS = aS if SELLER_TREATED[g] == SELLER_TREATED[h] else -1 / (d.J - 1)
            C[g, h] = kB * cB[g, h] + kS * cS[g, h] + kB * kS * cBS[g, h]
    return C


def variance(y: np.ndarray, d: SMRD, beta) -> float:
    b = np.asarray(beta, float)
    return float(b @ covariance_matrix(y, d) @ b)
