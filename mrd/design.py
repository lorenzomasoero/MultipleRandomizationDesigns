"""SMRD: complete randomization of I1 of I buyers and, independently, J1 of J sellers.
A pair (i, j) is treated when both its buyer and its seller are treated (paper eq. types)."""
from dataclasses import dataclass
import numpy as np

TYPES = ("cc", "ib", "is", "tr")
BUYER_TREATED = np.array([0, 1, 0, 1])   # type g has a treated buyer
SELLER_TREATED = np.array([0, 0, 1, 1])  # type g has a treated seller


@dataclass(frozen=True)
class Assignment:
    buyers: np.ndarray   # bool, shape (I,)
    sellers: np.ndarray  # bool, shape (J,)

    @property
    def types(self) -> np.ndarray:
        """Integer type matrix, shape (I, J): 0 cc, 1 ib, 2 is, 3 tr."""
        return self.buyers[:, None].astype(int) + 2 * self.sellers[None, :].astype(int)

    def rows(self, g: int) -> np.ndarray:
        return np.flatnonzero(self.buyers == bool(BUYER_TREATED[g]))

    def cols(self, g: int) -> np.ndarray:
        return np.flatnonzero(self.sellers == bool(SELLER_TREATED[g]))


@dataclass(frozen=True)
class SMRD:
    I: int
    I1: int
    J: int
    J1: int

    def __post_init__(self):
        if not (2 <= self.I1 <= self.I - 2 and 2 <= self.J1 <= self.J - 2):
            raise ValueError("need at least two treated and two control buyers and sellers")

    def n_buyers(self, g: int) -> int:
        return self.I1 if BUYER_TREATED[g] else self.I - self.I1

    def n_sellers(self, g: int) -> int:
        return self.J1 if SELLER_TREATED[g] else self.J - self.J1

    def alpha(self, g: int) -> tuple[float, float]:
        """Paper eq. (alpha_weights): alpha^B_g = (I - I_g) / (I_g (I - 1)), same for sellers."""
        Ig, Jg = self.n_buyers(g), self.n_sellers(g)
        return (self.I - Ig) / (Ig * (self.I - 1)), (self.J - Jg) / (Jg * (self.J - 1))

    def sample(self, rng: np.random.Generator) -> Assignment:
        b = np.zeros(self.I, bool); b[rng.choice(self.I, self.I1, replace=False)] = True
        s = np.zeros(self.J, bool); s[rng.choice(self.J, self.J1, replace=False)] = True
        return Assignment(b, s)
