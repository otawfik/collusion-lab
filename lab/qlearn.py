"""Tabular Q-learning kernel (numba) for the repeated pricing game.

One agent per firm. With memory=1 the state is last period's joint price index
(m**n states); with memory=0 there is a single state, so an agent cannot condition on
anything its rival did. Each period every agent picks a price epsilon-greedily with
epsilon_t = exp(-beta * t), observes its profit, and updates the one visited cell:

    Q(s, a) <- (1 - alpha) Q(s, a) + alpha * [ r + delta * max_a' Q(s', a') ]

Convergence (as in Calvano et al. 2020): every agent's greedy action in every state has
been unchanged for `conv_window` consecutive periods.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


def initial_q(PI, probs, m, n, delta, memory=1):
    """Q_0(s, a_i) = E_{a_-i ~ uniform} pi_i(a_i, a_-i) / (1 - delta), same for every s.

    This is the discounted payoff from playing a_i forever against rivals that
    randomise uniformly, the initialisation used in the paper's baseline.
    """
    exp_pi = np.tensordot(np.asarray(probs), PI, axes=(0, 0))      # (m**n, n)
    n_states = m ** n if memory else 1
    Q = np.empty((n, n_states, m))
    joint = np.arange(m ** n)
    for i in range(n):
        own = (joint // m ** i) % m
        for a in range(m):
            Q[i, :, a] = exp_pi[own == a, i].mean() / (1.0 - delta)
    return Q


@njit(cache=True)
def greedy_tables(Q):
    """argmax and max of Q over actions: (n, S) int and float arrays. Ties -> lowest index."""
    n, S, m = Q.shape
    G = np.empty((n, S), dtype=np.int64)
    V = np.empty((n, S))
    for i in range(n):
        for s in range(S):
            best = 0
            bv = Q[i, s, 0]
            for a in range(1, m):
                if Q[i, s, a] > bv:
                    bv = Q[i, s, a]
                    best = a
            G[i, s] = best
            V[i, s] = bv
    return G, V


@njit(cache=True)
def q_update(Q, G, V, i, s, a, r, s_next, alpha, delta):
    """Apply one Q-learning update in place. Returns True if agent i's greedy action in s changed."""
    m = Q.shape[2]
    new = (1.0 - alpha) * Q[i, s, a] + alpha * (r + delta * V[i, s_next])
    Q[i, s, a] = new
    old_g = G[i, s]
    if a == old_g:
        if new < V[i, s]:          # the greedy cell fell: rescan the row
            best = 0
            bv = Q[i, s, 0]
            for b in range(1, m):
                if Q[i, s, b] > bv:
                    bv = Q[i, s, b]
                    best = b
            G[i, s] = best
            V[i, s] = bv
        else:
            V[i, s] = new
    elif new > V[i, s]:
        G[i, s] = a
        V[i, s] = new
    return G[i, s] != old_g


@njit(cache=True)
def learn(Q, PI, cum_probs, state, t0, max_periods, conv_window, alpha, beta, delta,
          memory, menu_cost, seed, trace, trace_block):
    """Run Q-learning in place on Q, starting at calendar time t0 from `state`.

    PI: (K, m**n, n) per-demand-state profits; cum_probs: cumulative state probabilities.
    menu_cost: subtracted from an agent's reward in any period it changes its own price.
    trace: (B, n) array; block b receives mean per-firm gross profit over periods
           [b*trace_block, (b+1)*trace_block). Pass shape (0, n) to skip.
    Returns (state, periods_run, converged, action_profile) where action_profile is the
    last joint action index.
    """
    np.random.seed(seed)
    n, S, m = Q.shape
    K = PI.shape[0]
    G, V = greedy_tables(Q)
    acts = np.zeros(n, dtype=np.int64)
    prev = np.zeros(n, dtype=np.int64)
    pw = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        pw[i] = pw[i - 1] * m
    joint = state if memory == 1 else 0
    # last own actions (for the menu cost); initial state is a random joint action
    for i in range(n):
        prev[i] = (state // pw[i]) % m
    stable = 0
    converged = False
    n_blocks = trace.shape[0]
    t = 0
    while t < max_periods:
        eps = np.exp(-beta * (t0 + t))
        s = joint if memory == 1 else 0
        j = 0
        for i in range(n):
            if np.random.random() < eps:
                a = np.random.randint(0, m)
            else:
                a = G[i, s]
            acts[i] = a
            j += a * pw[i]
        k = 0
        if K > 1:
            u = np.random.random()
            while cum_probs[k] < u and k < K - 1:
                k += 1
        s_next = j if memory == 1 else 0
        changed = False
        for i in range(n):
            r = PI[k, j, i]
            if menu_cost > 0.0 and acts[i] != prev[i]:
                r -= menu_cost
            if q_update(Q, G, V, i, s, acts[i], r, s_next, alpha, delta):
                changed = True
        if n_blocks > 0:
            b = t // trace_block
            if b < n_blocks:
                for i in range(n):
                    trace[b, i] += PI[k, j, i] / trace_block
        for i in range(n):
            prev[i] = acts[i]
        joint = j
        t += 1
        if changed:
            stable = 0
        else:
            stable += 1
            if stable >= conv_window:
                converged = True
                break
    return joint, t, converged


@njit(parallel=True, cache=True)
def learn_many(Q0, PI, cum_probs, seeds, max_periods, conv_window, alpha, beta, delta,
               memory, menu_cost):
    """Independent sessions in parallel. Returns greedy tables, final joint action, periods, converged."""
    n_sess = seeds.shape[0]
    n, S, m = Q0.shape
    G_out = np.empty((n_sess, n, S), dtype=np.int16)
    last = np.empty(n_sess, dtype=np.int64)
    periods = np.empty(n_sess, dtype=np.int64)
    conv = np.empty(n_sess, dtype=np.bool_)
    n_joint = PI.shape[1]
    for k in prange(n_sess):
        np.random.seed(seeds[k])
        start = np.random.randint(0, n_joint)
        Q = Q0.copy()
        trace = np.zeros((0, n))
        j, t, c = learn(Q, PI, cum_probs, start, 0, max_periods, conv_window, alpha, beta,
                        delta, memory, menu_cost, seeds[k], trace, 1)
        G, V = greedy_tables(Q)
        for i in range(n):
            for s in range(S):
                G_out[k, i, s] = G[i, s]
        last[k] = j
        periods[k] = t
        conv[k] = c
    return G_out, last, periods, conv
