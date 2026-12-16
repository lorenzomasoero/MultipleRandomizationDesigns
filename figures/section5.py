"""Section 5 figures (Figs. 1-4) and the numbers quoted in Section 5, from mrd/ and the parameters in the text.

Model: Example 2.5, Eq. (2) as printed (mrd/marketplace.py), eta = 0.8 in every term (the middle of the range where the Fig. 4 claim holds; see checks/section5_window.py); creators i in [I] are the buyers (rows),
advertisers j in [J] the sellers (columns). I = 200, J = 150, m_ij ~ Exp(1), r^c_i, r^a_j ~ Unif[0, 1/5].
SMRD: I_T = 100 creators and J_T = 80 advertisers treated; 10,000 re-randomizations.
Single randomized design (SRD, eq. srd): 50% of creators treated with all advertisers; 10,000 re-randomizations.
Variance bound: Eq. (15) (Young), as stated in the text.

Writes paper/figures/{main_cc_new,main_spill_new,t-stat_new,comparison_new,sign_window_new}.pdf and paper/generated/section5.tex.
sign_window_new.pdf (Appendix D) plots the three population effects against eta, with the range where only the SMRD has the sign of the global effect.
Run from the repository root:  python3 figures/section5.py
"""
import sys, pathlib, importlib.util
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm, probplot
from mrd import SMRD, ESTIMANDS, covariance_matrix, type_means, type_estimates, sigma_hat, conservative_variance
from mrd.marketplace import population, smrd_potential_outcomes, srd_potential_outcomes, global_effect

spec = importlib.util.spec_from_file_location("appendix_c", ROOT / "figures" / "appendix_c.py")
apc = importlib.util.module_from_spec(spec); spec.loader.exec_module(apc)       # shared panel style

I, J, IT, JT, ETA, RATE_MAX, SRD_SHARE = 200, 150, 100, 80, 0.8, 0.2, 0.5
N_REP = apc.N_REP
SEED_POP, SEED_SMRD, SEED_SRD = 5, 2112, 13495
OUT, GEN = ROOT / "paper" / "figures", ROOT / "paper" / "generated"
SRD_COLOR = "#e0a82a"


def tex_minus(v):
    return "\\ensuremath{-}" + v[1:] if v.startswith("-") else v


def sign_change(f):
    """f(eta) = x1 eta - x2 eta^2 exactly (Eq. 2); return the root x1 / x2."""
    y1, y2 = f(1.0), f(2.0)
    x2 = y1 - y2 / 2
    return (y1 + x2) / x2


def main():
    m, rc, ra = population(I, J, RATE_MAX, RATE_MAX, np.random.default_rng(SEED_POP))
    d = SMRD(I, IT, J, JT)
    y = smrd_potential_outcomes(m, rc, ra, ETA, IT, JT)
    mu, C = type_means(y), covariance_matrix(y, d)

    rng = np.random.default_rng(SEED_SMRD); est, sig = np.empty((N_REP, 4)), np.empty((N_REP, 4))
    for k in range(N_REP):
        a = d.sample(rng); obs = np.take_along_axis(y, a.types[None], 0)[0]
        est[k], sig[k] = type_estimates(obs, a), sigma_hat(obs, a, d)

    n1 = int(SRD_SHARE * I); t1, t0 = srd_potential_outcomes(m, rc, ra, ETA, n1)
    rng = np.random.default_rng(SEED_SRD); srd = np.empty(N_REP)
    for k in range(N_REP):
        c = np.zeros(I, bool); c[rng.choice(I, n1, replace=False)] = True
        srd[k] = t1[c].mean() - t0[~c].mean()

    # Fig. 1 and Fig. 2
    apc.panel_pair(est[:, 0], mu[0], np.sqrt(C[0, 0]), sig[:, 0], C[0, 0],
                   (r"$\hat{\bar{Y}}_{cc}$", r"$\hat{\Sigma}_{cc}$"), OUT / "main_cc_new.pdf")
    b = np.array(ESTIMANDS["spill_buyer"], float)
    hi = np.array([conservative_variance(s, b, "young") for s in sig])
    tex = r"\hat\tau^{B}_{\rm spill}"
    apc.panel_pair(est @ b, b @ mu, np.sqrt(b @ C @ b), hi, b @ C @ b,
                   (rf"${tex}$", rf"$\widehat{{\rm Var}}^{{\rm hi}}({tex})$"), OUT / "main_spill_new.pdf")

    # Fig. 3: Studentized statistic and QQ plot
    z = (est @ b) / np.sqrt(hi)
    reject = np.mean(np.abs(z) > norm.ppf(.975))
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    l.hist(z, bins=50, color=apc.FILL, alpha=.55); l.axvline(norm.ppf(.975), color=apc.POP, lw=1.5)
    l.set_xlabel(rf"${tex}/\{{\widehat{{\rm Var}}^{{\rm hi}}({tex})\}}^{{1/2}}$"); l.set_ylabel("Randomizations")
    l.set_title("solid: rejection threshold", fontsize=8, loc="left")
    (q, s), _ = probplot((z - z.mean()) / z.std(), dist="norm")
    r.plot(q, s, color=apc.FILL, lw=3, alpha=.7); r.plot(q, q, color=apc.POP, lw=1, ls="--")
    r.set_xlabel("Normal quantiles"); r.set_ylabel("Sample quantiles")
    for ax in (l, r): ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.tight_layout(); fig.savefig(OUT / "t-stat_new.pdf", metadata={"CreationDate": None}); plt.close(fig)

    # Fig. 4: SRD vs SMRD, with the global effect
    ate = est @ np.array(ESTIMANDS["ate"], float); G = global_effect(m, rc, ra, ETA)
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.hist(srd, bins=50, color=SRD_COLOR, alpha=.6, label=r"$\hat\tau_{\rm SRD}$")
    ax.hist(ate, bins=50, color=apc.FILL, alpha=.55, label=r"$\hat\tau_{\rm ATE}$ (SMRD)")
    ax.axvline(0, color=apc.POP, lw=1.5, ls="-.", label="break even")
    ax.axvline(G, color=apc.POP, lw=1.5, label="global effect")
    ax.set_xlabel("Estimated effect on profit"); ax.set_ylabel("Randomizations"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "comparison_new.pdf", metadata={"CreationDate": None}); plt.close(fig)

    # Population effects as functions of eta: single randomized estimand, SMRD tau_ATE, global effect
    eff_srd = lambda e: (lambda a, b_: a.mean() - b_.mean())(*srd_potential_outcomes(m, rc, ra, e, n1))
    eff_smrd = lambda e: (lambda yy: yy[3].mean() - yy[0].mean())(smrd_potential_outcomes(m, rc, ra, e, IT, JT))
    eff_glob = lambda e: global_effect(m, rc, ra, e)
    eta_srd, eta_smrd, eta_glob = sign_change(eff_srd), sign_change(eff_smrd), sign_change(eff_glob)

    # Fig. D.1: the three population effects against eta; shaded where only the SMRD has the sign of the global effect
    grid = np.linspace(0, 2.5, 251)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.axvspan(eta_srd, eta_smrd, color=apc.FILL, alpha=.12, lw=0)
    ax.axhline(0, color=apc.POP, lw=.8, ls="-.")
    ax.plot(grid, [eff_glob(e) for e in grid], color=apc.POP, lw=1.5, label="global effect")
    ax.plot(grid, [eff_smrd(e) for e in grid], color=apc.FILL, lw=1.5, label=r"$\tau_{\rm ATE}$ (SMRD)")
    ax.plot(grid, [eff_srd(e) for e in grid], color=SRD_COLOR, lw=1.5, label="single randomized estimand")
    ax.axvline(ETA, color=apc.POP, lw=1, ls=":")
    ax.set_xlabel(r"Incentive $\eta$"); ax.set_ylabel("Effect on profit"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "sign_window_new.pdf", metadata={"CreationDate": None}); plt.close(fig)

    # Numbers quoted in Section 5
    p = lambda x: f"{100 * x:.1f}\\%"
    M = {"SfiveEta": f"{ETA:g}", "SfiveReject": p(reject), "SfiveTypeTwo": p(1 - reject),
         "SfiveSRDWrong": p(np.mean(np.sign(srd) != np.sign(G))), "SfiveSMRDRight": p(np.mean(np.sign(ate) == np.sign(G))),
         "SfiveGlobal": f"{G:.1f}", "SfiveSRDMean": f"{srd.mean():.1f}", "SfiveATEMean": f"{ate.mean():.1f}", "SfiveATE": f"{eff_smrd(ETA):.1f}",
         "SfiveEtaLow": f"{eta_srd:.2f}", "SfiveEtaATE": f"{eta_smrd:.2f}", "SfiveEtaGlobal": f"{eta_glob:.2f}"}
    assert eta_srd < ETA < eta_smrd < eta_glob, "the Section 5 text assumes eta_SRD < eta < eta_ATE < eta_global"
    GEN.mkdir(exist_ok=True)
    (GEN / "section5.tex").write_text("% Generated by figures/section5.py. Do not edit.\n"
                                      + "".join(f"\\newcommand{{\\{k}}}{{{tex_minus(v)}}}\n" for k, v in M.items()))
    for k, v in M.items(): print(f"{k} = {v}")


if __name__ == "__main__":
    main()
