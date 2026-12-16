"""Exact enumeration of all SMRD assignments (small designs only), for tests and checks."""
import itertools
import numpy as np
from .design import SMRD, Assignment


def enumerate_assignments(d: SMRD):
    for bt in itertools.combinations(range(d.I), d.I1):
        b = np.zeros(d.I, bool); b[list(bt)] = True
        for st in itertools.combinations(range(d.J), d.J1):
            s = np.zeros(d.J, bool); s[list(st)] = True
            yield Assignment(b, s)


def observed(y: np.ndarray, a: Assignment) -> np.ndarray:
    """Observed outcome matrix: pair (i, j) reveals y[type_ij, i, j]."""
    t = a.types
    return np.take_along_axis(y, t[None], axis=0)[0]


def exact_moments(y: np.ndarray, d: SMRD, stat):
    """Return the array of stat(y_obs, a) over all assignments (equally likely)."""
    return np.array([stat(observed(y, a), a) for a in enumerate_assignments(d)])
