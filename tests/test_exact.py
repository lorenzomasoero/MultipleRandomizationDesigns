"""Every formula in mrd/ checked against exact enumeration of all assignments.
Run: python3 tests/test_exact.py   (or pytest)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from mrd import SMRD, ESTIMANDS, covariance_matrix, type_means, type_estimates, sigma_hat, conservative_variance
from mrd.exact import exact_moments

DESIGNS = [SMRD(5, 2, 6, 2), SMRD(6, 3, 5, 2), SMRD(4, 2, 7, 3)]


def outcomes(d, seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(4, d.I, d.J)) + 1.5 * rng.normal(size=(4, d.I, 1)) + rng.normal(size=(4, 1, d.J))
    y[3] += 0.5 * y[0]; y[1] += 0.3 * y[2]   # correlated potential outcomes across types
    return y


def cases():
    for k, d in enumerate(DESIGNS):
        yield d, outcomes(d, k)


def test_type_estimates_unbiased():
    for d, y in cases():
        est = exact_moments(y, d, lambda yo, a: type_estimates(yo, a))
        assert np.allclose(est.mean(0), type_means(y))


def test_theorem_4_3_covariance_exact():
    for d, y in cases():
        est = exact_moments(y, d, lambda yo, a: type_estimates(yo, a))
        assert np.allclose(np.cov(est.T, bias=True), covariance_matrix(y, d))


def test_theorem_4_4_sigma_hat_unbiased():
    for d, y in cases():
        est = exact_moments(y, d, lambda yo, a: type_estimates(yo, a))
        sig = exact_moments(y, d, lambda yo, a: sigma_hat(yo, a, d))
        assert np.allclose(sig.mean(0), est.var(0))


def test_young_bound_conservative_in_expectation():
    for d, y in cases():
        C = covariance_matrix(y, d)
        sig = exact_moments(y, d, lambda yo, a: sigma_hat(yo, a, d))
        for beta in ESTIMANDS.values():
            b = np.array(beta, float)
            ev = np.mean([conservative_variance(s, beta, "young") for s in sig])
            assert ev >= b @ C @ b - 1e-12


def test_cs_never_wider_than_young():
    for d, y in cases():
        sig = exact_moments(y, d, lambda yo, a: sigma_hat(yo, a, d))
        for beta in ESTIMANDS.values():
            for s in sig:
                if (s >= 0).all():
                    assert conservative_variance(s, beta, "cs") <= conservative_variance(s, beta, "young") + 1e-12


def test_young_bound_exact_in_expectation():
    """Eq. (15) is linear in Sigma-hat, so E[Young(Sigma-hat)] = Young(Sigma) exactly (Sigma = diag of Theorem 4.3)."""
    for d, y in cases():
        S = np.diag(covariance_matrix(y, d))
        sig = exact_moments(y, d, lambda yo, a: sigma_hat(yo, a, d))
        for beta in ESTIMANDS.values():
            ev = np.mean([conservative_variance(s, beta, "young") for s in sig])
            assert np.isclose(ev, conservative_variance(S, beta, "young"))


def test_young_and_cs_formulas():
    """Both bounds against their printed formulas, and both bound the exact variance when Sigma is known."""
    for d, y in cases():
        C = covariance_matrix(y, d); S = np.diag(C)
        for beta in ESTIMANDS.values():
            b = np.abs(np.array(beta, float))
            young = sum(b[g] ** 2 * S[g] for g in range(4)) + sum(b[g] * b[h] * (S[g] + S[h]) for g in range(4) for h in range(4) if g < h)
            cs = sum(b[g] * np.sqrt(S[g]) for g in range(4)) ** 2
            assert np.isclose(conservative_variance(S, beta, "young"), young)
            assert np.isclose(conservative_variance(S, beta, "cs"), cs)
            v = np.array(beta, float) @ C @ np.array(beta, float)
            assert cs >= v - 1e-12 and young >= cs - 1e-12


def test_confidence_interval():
    """The interval is tau_hat -/+ z sqrt(Young(Sigma-hat)), and at level 0 it collapses to tau_hat."""
    from scipy.stats import norm
    from mrd.estimators import confidence_interval, tau_hat
    for d, y in cases():
        a = d.sample(np.random.default_rng(1)); obs = np.take_along_axis(y, a.types[None], 0)[0]
        for beta in ESTIMANDS.values():
            t = tau_hat(obs, a, beta); se = np.sqrt(max(conservative_variance(sigma_hat(obs, a, d), beta, "young"), 0))
            lo, hi = confidence_interval(obs, a, d, beta, 0.9)
            assert np.isclose(lo, t - norm.ppf(.95) * se) and np.isclose(hi, t + norm.ppf(.95) * se)
            assert np.allclose(confidence_interval(obs, a, d, beta, 0.0), (t, t))


def test_sampler_and_bounds():
    """d.sample treats exactly I1 buyers and J1 sellers, each with probability I1/I and J1/J; designs with fewer
    than two treated or two control units on a side are rejected (Theorem 4.4 divides by I_g - 1 and J_g - 1)."""
    rng = np.random.default_rng(3)
    for d in DESIGNS:
        draws = [d.sample(rng) for _ in range(4000)]
        assert all(a.buyers.sum() == d.I1 and a.sellers.sum() == d.J1 for a in draws)
        pb = np.mean([a.buyers for a in draws], 0); ps = np.mean([a.sellers for a in draws], 0)
        assert np.abs(pb - d.I1 / d.I).max() < 0.03 and np.abs(ps - d.J1 / d.J).max() < 0.03
    for bad in [(5, 1, 6, 2), (5, 4, 6, 2), (5, 2, 6, 1), (5, 2, 6, 5)]:
        try: SMRD(*bad)
        except ValueError: continue
        raise AssertionError(f"SMRD{bad} accepted")


def eq2_by_loops(m, rc, ra, eta, w):
    """Eq. (2), profit line, computed entry by entry as printed (independent of mrd.marketplace.profit)."""
    I, J = m.shape
    out = np.empty((I, J))
    for i in range(I):
        for j in range(J):
            mc = sum(m[i, k] for k in range(J)) / J; wc = sum(w[i, k] for k in range(J)) / J
            ma = sum(m[k, j] for k in range(I)) / I; wa = sum(w[k, j] for k in range(I)) / I
            out[i, j] = ((1 - rc[i] - ra[j]) * m[i, j] - (rc[i] + ra[j]) * eta * w[i, j]) \
                * (J * rc[i] * (mc + eta * wc) + I * ra[j] * (ma + eta * wa))
    return out


def test_marketplace_profit_matches_eq2():
    from mrd.marketplace import population, profit
    rng = np.random.default_rng(4)
    for d in DESIGNS:
        m, rc, ra = population(d.I, d.J, .2, .2, rng)
        for _ in range(3):
            w = (rng.random((d.I, d.J)) < .4).astype(float)
            assert np.allclose(profit(m, rc, ra, 0.7, w), eq2_by_loops(m, rc, ra, 0.7, w))


def test_marketplace_local_interference():
    """Example 2.5: the type-indexed potential outcomes equal Eq. (2) evaluated on the full assignment matrix,
    under the SMRD and under the creator-randomized design."""
    from mrd.marketplace import population, profit, smrd_potential_outcomes, srd_potential_outcomes
    rng = np.random.default_rng(0)
    for d in DESIGNS:
        m, rc, ra = population(d.I, d.J, .2, .2, rng)
        y = smrd_potential_outcomes(m, rc, ra, 0.7, d.I1, d.J1)
        for _ in range(5):
            a = d.sample(rng)
            w = (a.buyers[:, None] & a.sellers[None, :]).astype(float)
            assert np.allclose(profit(m, rc, ra, 0.7, w), np.take_along_axis(y, a.types[None], 0)[0])
        t1, t0 = srd_potential_outcomes(m, rc, ra, 0.7, d.I1)
        b = a.buyers
        assert np.allclose(profit(m, rc, ra, 0.7, np.repeat(b[:, None], d.J, 1).astype(float)), np.where(b[:, None], t1, t0))


if __name__ == "__main__":
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            try: f(); print("PASS", name)
            except AssertionError as e: fails += 1; print("FAIL", name, e)
    sys.exit(fails)
