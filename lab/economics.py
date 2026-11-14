"""Logit Bertrand oligopoly: demand, profits, consumer surplus, Nash and monopoly benchmarks.

Demand for product i (Calvano et al. 2020, eq. 1):

    q_i = exp((a_i - p_i) / mu) / ( sum_j exp((a_j - p_j) / mu) + exp(a_0 / mu) )

The outside-good index a_0 may be random with finitely many equally likely or weighted
states (used for the demand-noise experiments). All benchmark quantities are then
expectations over those states.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import minimize, minimize_scalar


@dataclass(frozen=True)
class Market:
    n: int = 2
    a: tuple = ()            # product quality indices, length n (default 2.0 each)
    c: tuple = ()            # marginal costs, length n (default 1.0 each)
    mu: float = 0.25         # horizontal differentiation
    a0_states: tuple = (0.0,)  # outside-good index, one entry per demand state
    a0_probs: tuple = field(default=())

    def __post_init__(self):
        if not self.a:
            object.__setattr__(self, "a", tuple([2.0] * self.n))
        if not self.c:
            object.__setattr__(self, "c", tuple([1.0] * self.n))
        if not self.a0_probs:
            k = len(self.a0_states)
            object.__setattr__(self, "a0_probs", tuple([1.0 / k] * k))
        assert len(self.a) == self.n and len(self.c) == self.n
        assert len(self.a0_probs) == len(self.a0_states)
        assert abs(sum(self.a0_probs) - 1.0) < 1e-12

    # ---- per-state primitives -------------------------------------------------
    def shares(self, p, a0=None):
        """Inside-good market shares at prices p (array of length n) in one demand state."""
        a0 = self.a0_states[0] if a0 is None else a0
        p = np.asarray(p, dtype=float)
        u = (np.asarray(self.a) - p) / self.mu
        u0 = a0 / self.mu
        shift = max(u.max(), u0)             # numerical stability
        e = np.exp(u - shift)
        return e / (e.sum() + np.exp(u0 - shift))

    def outside_share(self, p, a0=None):
        return 1.0 - self.shares(p, a0).sum()

    def consumer_surplus_state(self, p, a0):
        """Logit inclusive value mu * log(sum_j exp((a_j - p_j)/mu) + exp(a_0/mu))."""
        p = np.asarray(p, dtype=float)
        u = np.append((np.asarray(self.a) - p) / self.mu, a0 / self.mu)
        shift = u.max()
        return self.mu * (shift + np.log(np.exp(u - shift).sum()))

    # ---- expectations over demand states --------------------------------------
    def demand(self, p):
        return sum(w * self.shares(p, a0) for a0, w in zip(self.a0_states, self.a0_probs))

    def profits(self, p):
        p = np.asarray(p, dtype=float)
        return (p - np.asarray(self.c)) * self.demand(p)

    def consumer_surplus(self, p):
        return sum(w * self.consumer_surplus_state(p, a0)
                   for a0, w in zip(self.a0_states, self.a0_probs))

    # ---- benchmarks -------------------------------------------------------------
    def best_response(self, i, p):
        """Firm i's continuous one-shot best response to the other prices in p."""
        p = np.array(p, dtype=float)

        def neg(pi):
            q = p.copy()
            q[i] = pi
            return -self.profits(q)[i]

        lo = self.c[i]
        res = minimize_scalar(neg, bounds=(lo, lo + 20 * self.mu + 5), method="bounded",
                              options={"xatol": 1e-12})
        return res.x

    def nash_prices(self, tol=1e-11, max_iter=10_000):
        """Bertrand-Nash prices by best-response iteration (a contraction for logit)."""
        p = np.asarray(self.c, dtype=float) + self.mu
        for _ in range(max_iter):
            new = np.array([self.best_response(i, p) for i in range(self.n)])
            if np.max(np.abs(new - p)) < tol:
                return new
            p = new
        raise RuntimeError("Nash iteration did not converge")

    def monopoly_prices(self):
        """Prices maximising expected joint profit of the n firms."""
        x0 = np.asarray(self.c, dtype=float) + 4 * self.mu
        res = minimize(lambda p: -self.profits(p).sum(), x0, method="Nelder-Mead",
                       options={"xatol": 1e-11, "fatol": 1e-14, "maxiter": 20_000,
                                "maxfev": 20_000})
        return res.x

    def benchmarks(self):
        pn, pm = self.nash_prices(), self.monopoly_prices()
        return {
            "p_nash": pn, "p_mono": pm,
            "pi_nash": self.profits(pn), "pi_mono": self.profits(pm),
            "cs_nash": self.consumer_surplus(pn), "cs_mono": self.consumer_surplus(pm),
        }


def price_grid(p_nash, p_mono, m=15, xi=0.1):
    """m equally spaced prices on [p_N - xi (p_M - p_N), p_M + xi (p_M - p_N)].

    With asymmetric firms the interval runs from the lowest Nash price to the highest
    monopoly price, and all firms share the grid.
    """
    lo, hi = float(np.min(p_nash)), float(np.max(p_mono))
    span = hi - lo
    return np.linspace(lo - xi * span, hi + xi * span, m)


def profit_tables(market: Market, grid):
    """Per-state profits for every joint action.

    Returns PI with shape (K, m**n, n). Joint action index = sum_i a_i * m**i, which is
    also the state index when agents remember last period's prices.
    """
    m, n = len(grid), market.n
    K = len(market.a0_states)
    PI = np.empty((K, m ** n, n))
    c = np.asarray(market.c)
    for idx, acts in enumerate(product(range(m), repeat=n)):
        # itertools varies the last position fastest; we want position 0 fastest
        acts = acts[::-1]
        j = sum(a * m ** i for i, a in enumerate(acts))
        p = grid[list(acts)]
        for k, a0 in enumerate(market.a0_states):
            PI[k, j] = (p - c) * market.shares(p, a0)
    return PI


def consumer_surplus_table(market: Market, grid):
    """Expected consumer surplus for every joint action, shape (m**n,)."""
    m, n = len(grid), market.n
    out = np.empty(m ** n)
    for acts in product(range(m), repeat=n):
        acts = acts[::-1]
        j = sum(a * m ** i for i, a in enumerate(acts))
        out[j] = market.consumer_surplus(grid[list(acts)])
    return out


def decode(j, m, n):
    """Joint action index -> tuple of per-firm action indices."""
    return tuple((j // m ** i) % m for i in range(n))


def profit_gain(pi_bar, pi_nash, pi_mono):
    """Delta = (pi_bar - pi_N) / (pi_M - pi_N), on industry-average profit."""
    return (np.mean(pi_bar) - np.mean(pi_nash)) / (np.mean(pi_mono) - np.mean(pi_nash))
