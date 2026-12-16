"""Simple Multiple Randomization Designs (SMRDs): design, estimation and inference.

Reference implementation of Section 4 of Masoero et al., "Multiple Randomization
Designs: Estimation and Inference with Interference" (arXiv 2112.13495, v5).

Types are indexed in the paper's order: 0 = cc, 1 = ib, 2 = is, 3 = tr.
Potential outcomes are an array ``y`` of shape (4, I, J): ``y[g, i, j]`` is the
outcome of buyer-seller pair (i, j) under exposure type g.
"""
from .design import SMRD, Assignment, TYPES
from .population import type_means, covariance_matrix, variance
from .estimators import type_estimates, sigma_hat, tau_hat, conservative_variance, confidence_interval
from .exact import enumerate_assignments, exact_moments

ESTIMANDS = {
    "ate": (-1, 0, 0, 1),          # tr - cc
    "spill_buyer": (-1, 1, 0, 0),  # ib - cc
    "spill_seller": (-1, 0, 1, 0), # is - cc
    "direct": (1, -1, -1, 1),      # tr - ib - is + cc
}
