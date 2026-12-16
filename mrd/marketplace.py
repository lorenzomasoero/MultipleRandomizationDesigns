"""Creator-advertiser marketplace of Example 2.5 and Section 5 (paper eq. potential-outcomes-local-interference).

Creators i in [I] play the role of buyers (rows), advertisers j in [J] that of sellers (columns).
Profit of pair (i, j) under an assignment w (I x J, entries 0/1), Eq. (2):
    pi_ij(w) = {(1 - r^c_i - r^a_j) m_ij - (r^c_i + r^a_j) eta w_ij}
               * [ J r^c_i (mbar^c_i + eta wbar^c_i) + I r^a_j (mbar^a_j + eta wbar^a_j) ],
with mbar^c_i, wbar^c_i the row means of m and w and mbar^a_j, wbar^a_j the column means.
"""
import numpy as np


def population(I, J, c, a, rng):
    """m_ij ~ Exp(1), r^c_i ~ Unif[0, c], r^a_j ~ Unif[0, a] (Section 5 uses c = a = 1/5)."""
    return rng.exponential(1.0, (I, J)), rng.uniform(0, c, I), rng.uniform(0, a, J)


def profit(m, rc, ra, eta, w, wbar_c=None, wbar_a=None):
    """Eq. (2) for an assignment matrix w; wbar_c (shape I) and wbar_a (shape J) default to the row and column means of w."""
    I, J = m.shape
    w = np.broadcast_to(np.asarray(w, float), (I, J))
    wbar_c = w.mean(1) if wbar_c is None else np.broadcast_to(np.asarray(wbar_c, float), (I,))
    wbar_a = w.mean(0) if wbar_a is None else np.broadcast_to(np.asarray(wbar_a, float), (J,))
    r = rc[:, None] + ra[None, :]
    effort = J * rc[:, None] * (m.mean(1) + eta * wbar_c)[:, None] + I * ra[None, :] * (m.mean(0) + eta * wbar_a)[None, :]
    return ((1 - r) * m - r * eta * w) * effort


def smrd_potential_outcomes(m, rc, ra, eta, I1, J1):
    """(4, I, J) potential outcomes under an SMRD with I1 treated creators and J1 treated advertisers (types cc, ib, is, tr).
    A treated creator has J1 / J of its pairs treated; a treated advertiser has I1 / I."""
    I, J = m.shape
    out = np.empty((4, I, J))
    for g, (b, s) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        out[g] = profit(m, rc, ra, eta, float(b and s), b * J1 / J, s * I1 / I)
    return out


def srd_potential_outcomes(m, rc, ra, eta, I1):
    """(treated, control) outcomes under the creator-randomized design of eq. (srd): I1 creators treated with all advertisers,
    so a treated creator has wbar^c = 1, a control creator wbar^c = 0, and every advertiser has wbar^a = I1 / I."""
    I, J = m.shape
    return profit(m, rc, ra, eta, 1.0, 1.0, I1 / I), profit(m, rc, ra, eta, 0.0, 0.0, I1 / I)


def global_effect(m, rc, ra, eta):
    """Average profit with every pair treated minus average profit with none treated."""
    return profit(m, rc, ra, eta, 1.0).mean() - profit(m, rc, ra, eta, 0.0).mean()
