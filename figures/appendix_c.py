"""Appendix C figures (additive Gaussian model), from the formulas in mrd/ and the parameters in the text.

Model (Appendix C, eq. parametric_ALI), with shared components so that Y(ib) - Y(cc) = H_B etc.:
    Y(cc) = H_0,  Y(ib) = H_0 + H_B,  Y(is) = H_0 + H_S,  Y(tr) = H_1 + H_B + H_S,
    H_l ~ N(p_l mu_l, sigma_l^2) iid over pairs, p_0 = p_1 = 1, p_B = I_T / I, p_S = J_T / J.
Main design: I = 200, J = 150, I_T = 90, J_T = 82, mu = (3, -1, -1, 6), sigma = 1.
Null design: mu_0 = mu_1 = 3, sigma_0 = sigma_1 = 1, mu_B = mu_S = 0, sigma_B = sigma_S = 0, I_1 = 90, J_1 = 85,
with H_1 = H_0 (one draw), so Y(g) = Y(g') for all types and all six contrasts are exactly null.
Each design: one fixed population, 10,000 SMRD re-randomizations.
Variance bound in the spillover panels: Eq. (15) (Young), as stated in the text.

Run from the repository root:  python3 figures/appendix_c.py   (writes paper/figures/*.pdf)
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from mrd import SMRD, ESTIMANDS, covariance_matrix, type_means, type_estimates, sigma_hat, conservative_variance

OUT = ROOT / "paper" / "figures"
N_REP = 10_000
SEED_POP, SEED_DESIGN = 2112, 13495          # population draw, re-randomizations (fixed for reproducibility)
FILL, EMP, POP = "#257de0", "#e0702a", "#191919"   # histogram, empirical quantities, population quantities
TYPE_LABEL = ["cc", "ib", "is", "tr"]
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "pdf.fonttype": 42})


def gaussian_ali(I, J, IT, JT, mu, sigma, rng):
    p = (1.0, IT / I, JT / J, 1.0)
    H0, HB, HS, H1 = (rng.normal(p[k] * mu[k], sigma[k], (I, J)) for k in range(4))
    return np.stack([H0, H0 + HB, H0 + HS, H1 + HB + HS])


def simulate(y, d, rng, n=N_REP):
    est, sig = np.empty((n, 4)), np.empty((n, 4))
    for k in range(n):
        a = d.sample(rng)
        obs = np.take_along_axis(y, a.types[None], 0)[0]
        est[k], sig[k] = type_estimates(obs, a), sigma_hat(obs, a, d)
    return est, sig


def panel_pair(values, center, sd, var_draws, var_true, labels, path):
    """Left: estimator with population value +/- 1.96 sd (black) and empirical 2.5/97.5% quantiles (orange).
    Right: variance estimator with the true variance (black) and the mean of the estimator (orange)."""
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    l.hist(values, bins=50, color=FILL, alpha=.55)
    for x in (center - 1.96 * sd, center, center + 1.96 * sd):
        l.axvline(x, color=POP, lw=1.5)
    for x in np.quantile(values, [.025, .975]):
        l.axvline(x, color=EMP, lw=1.5, ls="--")
    l.set_xlabel(labels[0]); l.set_ylabel("Randomizations")
    r.hist(var_draws, bins=50, color=FILL, alpha=.55)
    r.axvline(var_true, color=POP, lw=1.5)
    r.axvline(var_draws.mean(), color=EMP, lw=1.5, ls="--")
    r.set_xlabel(labels[1])
    lo, hi = min(var_draws.min(), var_true), max(var_draws.max(), var_true)
    r.set_xlim(lo - .05 * (hi - lo), hi + .05 * (hi - lo))
    r.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    for ax in (l, r):
        ax.xaxis.set_major_locator(MaxNLocator(5))
    l.set_title("solid: population; dashed: empirical quantiles", fontsize=8, loc="left")
    r.set_title("solid: true variance; dashed: mean", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(path, metadata={"CreationDate": None}); plt.close(fig)


def main_design():
    d = SMRD(200, 90, 150, 82)
    y = gaussian_ali(200, 150, 90, 82, (3, -1, -1, 6), (1, 1, 1, 1), np.random.default_rng(SEED_POP))
    est, sig = simulate(y, d, np.random.default_rng(SEED_DESIGN))
    m, C = type_means(y), covariance_matrix(y, d)
    names = {0: "ali_cc", 1: "ib", 2: "is", 3: "tr"}
    for g, name in names.items():
        t = TYPE_LABEL[g]
        panel_pair(est[:, g], m[g], np.sqrt(C[g, g]), sig[:, g], C[g, g],
                   (rf"$\hat{{\bar{{Y}}}}_{{{t}}}$", rf"$\hat{{\Sigma}}_{{{t}}}$"), OUT / f"{name}.pdf")
    spill = {"spill_buyer": ("spill_buyer", r"\hat\tau^{B}_{\rm spill}"), "spill_seller": ("spill_seller", r"\hat\tau^{S}_{\rm spill}"),
             "spill_direct": ("direct", r"\hat\tau_{\rm direct}"), "spill_pairs": ("ate", r"\hat\tau_{\rm ATE}")}
    for name, (key, tex) in spill.items():
        b = np.array(ESTIMANDS[key], float)
        bound = np.array([conservative_variance(s, b, "young") for s in sig])
        panel_pair(est @ b, b @ m, np.sqrt(b @ C @ b), bound, b @ C @ b,
                   (rf"${tex}$", rf"$\widehat{{\rm Var}}^{{\rm hi}}({tex})$"), OUT / f"{name}.pdf")


def null_population():
    """Appendix C null design: every type has the same potential outcome (H_B = H_S = 0, H_1 = H_0)."""
    y = gaussian_ali(200, 150, 90, 85, (3, 0, 0, 3), (1, 0, 0, 1), np.random.default_rng(SEED_POP + 1))
    y[3] = y[0]
    return y


def null_design():
    d = SMRD(200, 90, 150, 85)
    y = null_population()
    est, _ = simulate(y, d, np.random.default_rng(SEED_DESIGN + 1))
    C = covariance_matrix(y, d)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    f1, ax1 = plt.subplots(2, 3, figsize=(6.5, 4.2)); ax1 = ax1.ravel()
    f2, ax2 = plt.subplots(2, 3, figsize=(6.5, 4.6), sharey=True); ax2 = ax2.ravel()
    for k, (g, h) in enumerate(pairs):
        lab = f"{TYPE_LABEL[g]},{TYPE_LABEL[h]}"
        tau = est[:, h] - est[:, g]
        sd = np.sqrt(C[g, g] + C[h, h] - 2 * C[g, h])
        pv = 2 * norm.sf(np.abs(tau / sd))
        ax1[k].hist(tau, bins=40, color=FILL, alpha=.8)
        ax1[k].axvline(0, color=POP, lw=1.5)
        ax1[k].set_xlabel(rf"$\hat\tau({lab})$")
        ax1[k].ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax2[k].hist(pv, bins=20, range=(0, 1), color=FILL, alpha=.8)
        ax2[k].axhline(len(pv) / 20, color=POP, lw=1.5, ls="--")
        ax2[k].set_xlabel("p-value"); ax2[k].set_title(rf"$\hat t({lab})$", fontsize=9)
    for ax in (ax1[0], ax1[3], ax2[0], ax2[3]):
        ax.set_ylabel("Randomizations")
    for ax in ax1:
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for f, name in [(f1, "delta_means_null_10000"), (f2, "t_test_pop_null_10000")]:
        f.tight_layout(); f.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None}); plt.close(f)


if __name__ == "__main__":
    main_design()
    null_design()
