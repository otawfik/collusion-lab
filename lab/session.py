"""Build a pricing environment, run sessions, and evaluate what the agents learned.

Evaluation works on greedy policy tables G[i, s] (agent i's price index in state s), so
the same code scores tabular Q-learners, DQNs and hand-written strategies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .economics import Market, consumer_surplus_table, price_grid, profit_tables
from .qlearn import initial_q, learn_many

# Baseline learning parameters (Calvano et al. 2020, baseline experiment)
ALPHA, BETA, DELTA = 0.15, 4e-6, 0.95
CONV_WINDOW = 100_000


@dataclass
class Config:
    market: Market = field(default_factory=Market)
    m: int = 15
    xi: float = 0.1
    alpha: float = ALPHA
    beta: float = BETA
    delta: float = DELTA
    memory: int = 1               # 1: state = last period's prices; 0: no state
    menu_cost: float = 0.0        # charged to a firm whenever it changes its price
    price_cap: float | None = None  # prices above the cap are removed from the grid
    max_periods: int = 10_000_000   # documented cap on session length
    conv_window: int = CONV_WINDOW
    benchmark_market: Market | None = None  # market used for p_N, p_M and the grid


@dataclass
class Env:
    cfg: Config
    grid: np.ndarray       # available prices (after any cap)
    PI: np.ndarray         # (K, m**n, n) per-demand-state profits
    EPI: np.ndarray        # (m**n, n) expected profits
    CS: np.ndarray         # (m**n,) expected consumer surplus
    bench: dict            # p_nash, p_mono, pi_nash, pi_mono, cs_nash, cs_mono
    BR: np.ndarray         # (n, m**n) static best response of i to rivals' prices in joint j

    @property
    def n(self):
        return self.cfg.market.n

    @property
    def m(self):
        return len(self.grid)


def build_env(cfg: Config) -> Env:
    mk = cfg.market
    bm = cfg.benchmark_market or mk
    bench_src = bm.benchmarks()
    grid = price_grid(bench_src["p_nash"], bench_src["p_mono"], cfg.m, cfg.xi)
    if cfg.price_cap is not None:
        grid = grid[grid <= cfg.price_cap + 1e-12]
        assert len(grid) >= 2, "price cap leaves fewer than two prices"
    bench = mk.benchmarks()       # benchmarks of the market actually in force, uncapped
    PI = profit_tables(mk, grid)
    EPI = np.tensordot(np.asarray(mk.a0_probs), PI, axes=(0, 0))
    CS = consumer_surplus_table(mk, grid)
    return Env(cfg, grid, PI, EPI, CS, bench, static_best_response(EPI, len(grid), mk.n))


def static_best_response(EPI, m, n):
    """BR[i, j]: firm i's one-shot profit-maximising grid price against rivals' prices in j."""
    J = m ** n
    BR = np.empty((n, J), dtype=np.int64)
    joint = np.arange(J)
    for i in range(n):
        own = (joint // m ** i) % m
        base = joint - own * m ** i                       # joint index with a_i = 0
        payoffs = np.stack([EPI[base + a * m ** i, i] for a in range(m)], axis=1)
        BR[i] = payoffs.argmax(axis=1)
    return BR


def run_sessions(env: Env, seeds):
    """Train one independent session per seed. Returns dict with greedy tables and metadata."""
    cfg = env.cfg
    seeds = np.asarray(seeds, dtype=np.int64)
    Q0 = initial_q(env.PI, cfg.market.a0_probs, env.m, env.n, cfg.delta, cfg.memory)
    cum = np.cumsum(cfg.market.a0_probs)
    G, last, periods, conv = learn_many(Q0, env.PI, cum, seeds, cfg.max_periods,
                                        cfg.conv_window, cfg.alpha, cfg.beta, cfg.delta,
                                        cfg.memory, cfg.menu_cost)
    return {"G": G, "last": last, "periods": periods, "converged": conv, "seeds": seeds}


# ----------------------------------------------------------------------------- evaluation
@njit(cache=True)
def _step(G, s, m):
    """Next joint action under greedy play. Memoryless policies have a single state."""
    n, S = G.shape
    j = 0
    pw = 1
    for i in range(n):
        j += G[i, s if S > 1 else 0] * pw
        pw *= m
    return j


@njit(cache=True)
def limit_cycle(G, start, m):
    """Follow greedy play from joint action `start` until it repeats.

    Returns the cycle as an array of joint action indices (length >= 1).
    """
    n, S = G.shape
    J = 1
    for _ in range(n):
        J *= m
    seen = np.full(J, -1, dtype=np.int64)
    path = np.empty(J + 1, dtype=np.int64)
    s = start
    t = 0
    while seen[s] < 0:
        seen[s] = t
        path[t] = s
        s = _step(G, s, m)
        t += 1
    return path[seen[s]:t].copy()


@njit(parallel=True, cache=True)
def _evaluate(G_all, last, EPI, CS, grid):
    n_sess, n, S = G_all.shape
    m = grid.shape[0]
    prof = np.zeros((n_sess, n))
    price = np.zeros((n_sess, n))
    cs = np.zeros(n_sess)
    cyc_len = np.zeros(n_sess, dtype=np.int64)
    change = np.zeros(n_sess)
    for k in prange(n_sess):
        G = G_all[k].astype(np.int64)
        cyc = limit_cycle(G, last[k], m)
        L = cyc.shape[0]
        cyc_len[k] = L
        for t in range(L):
            j = cyc[t]
            jp = cyc[t - 1] if t > 0 else cyc[L - 1]
            cs[k] += CS[j] / L
            pw = 1
            for i in range(n):
                a = (j // pw) % m
                prof[k, i] += EPI[j, i] / L
                price[k, i] += grid[a] / L
                if a != (jp // pw) % m:
                    change[k] += 1.0 / (L * n)
                pw *= m
    return prof, price, cs, cyc_len, change


def evaluate(env: Env, G, last):
    """Long-run outcomes of greedy play: per-session profits, prices, CS, profit gain."""
    prof, price, cs, cyc_len, change = _evaluate(np.asarray(G), np.asarray(last, dtype=np.int64),
                                                 env.EPI, env.CS, env.grid)
    b = env.bench
    pin, pim = b["pi_nash"], b["pi_mono"]
    delta = (prof.mean(axis=1) - pin.mean()) / (pim.mean() - pin.mean())
    delta_firm = (prof - pin) / (pim - pin)
    return {"profit": prof, "price": price, "cs": cs, "cycle_len": cyc_len,
            "change_rate": change, "delta": delta, "delta_firm": delta_firm}


# ----------------------------------------------------------------------- impulse response
@njit(cache=True)
def _irf_one(G, last, EPI, BR, m, deviator, dev_len, horizon, long_h, delta):
    """Counterfactual and deviation paths for one session.

    Greedy play is first run into its limit cycle. At tau = 0 (the first cycle state)
    `deviator` is forced, for dev_len periods, to the static best response to what its
    rivals play in that period; afterwards everyone follows their learned strategy.
    Returns (base_path, dev_path) joint actions for tau = -1 .. horizon-1 (index 0 is the
    pre-deviation period), the deviator's discounted profit difference (deviation minus
    counterfactual) over long_h periods, the first tau >= dev_len at which the deviation
    path is back on the original cycle (-1 if never within long_h), and a flag for a null
    deviation (forced price equals the learned price).
    """
    n, S = G.shape
    cyc = limit_cycle(G, last, m)
    L = cyc.shape[0]
    J = EPI.shape[0]
    on_cycle = np.zeros(J, dtype=np.bool_)
    for t in range(L):
        on_cycle[cyc[t]] = True
    s0 = cyc[L - 1]               # state just before the first cycle element
    base = np.empty(horizon + 1, dtype=np.int64)
    dev = np.empty(horizon + 1, dtype=np.int64)
    base[0] = s0
    dev[0] = s0
    sb = s0
    sd = s0
    pw = 1
    for _ in range(deviator):
        pw *= m
    disc = 1.0
    gain = 0.0
    ret = -1
    null = True
    for tau in range(long_h):
        jb = _step(G, sb, m)
        jd = _step(G, sd, m)
        if tau < dev_len:
            forced = BR[deviator, jd]
            own = (jd // pw) % m
            if forced != own:
                null = False
            jd = jd + (forced - own) * pw
        gain += disc * (EPI[jd, deviator] - EPI[jb, deviator])
        disc *= delta
        if tau < horizon:
            base[tau + 1] = jb
            dev[tau + 1] = jd
        if ret < 0 and tau >= dev_len and on_cycle[jd]:
            ret = tau
        sb = jb
        sd = jd
        if ret >= 0 and tau >= horizon:
            # back on the cycle: remaining difference is a phase shift only; keep summing
            pass
    return base, dev, gain, ret, null


@njit(parallel=True, cache=True)
def _irf_many(G_all, last, EPI, BR, m, deviator, dev_len, horizon, long_h, delta):
    n_sess = G_all.shape[0]
    base = np.empty((n_sess, horizon + 1), dtype=np.int64)
    dev = np.empty((n_sess, horizon + 1), dtype=np.int64)
    gain = np.empty(n_sess)
    ret = np.empty(n_sess, dtype=np.int64)
    null = np.empty(n_sess, dtype=np.bool_)
    for k in prange(n_sess):
        b, d, g, r, z = _irf_one(G_all[k].astype(np.int64), last[k], EPI, BR, m, deviator,
                                 dev_len, horizon, long_h, delta)
        base[k] = b
        dev[k] = d
        gain[k] = g
        ret[k] = r
        null[k] = z
    return base, dev, gain, ret, null


def impulse_response(env: Env, G, last, deviator=0, dev_len=1, horizon=20, long_h=1000):
    """Force one firm to its static best response and trace what follows.

    Returns per-session price paths (sessions, horizon+1, n) for the counterfactual and
    deviation runs plus per-session flags:
      null         forced price equals the learned price (no deviation to test)
      punished     rivals' mean price in the period after the deviation is below their
                   counterfactual price in that period
      unprofitable the deviator's discounted profit over long_h periods is lower than on
                   the counterfactual path
      returned     the deviation path is back on the pre-deviation cycle within `horizon`
    """
    n, m = env.n, env.m
    base, dev, gain, ret, null = _irf_many(np.asarray(G), np.asarray(last, dtype=np.int64),
                                           env.EPI, env.BR, m, deviator, dev_len, horizon,
                                           long_h, env.cfg.delta)
    pw = m ** np.arange(n)
    pb = env.grid[(base[:, :, None] // pw) % m]
    pd_ = env.grid[(dev[:, :, None] // pw) % m]
    rivals = [i for i in range(n) if i != deviator]
    t1 = dev_len + 1                     # first period after the deviation ends
    punished = (pd_[:, t1, rivals].mean(axis=1) < pb[:, t1, rivals].mean(axis=1) - 1e-12) & ~null
    unprofitable = (gain < -1e-12) & ~null
    returned = (ret >= 0) & (ret < horizon) & ~null
    return {"base": pb, "dev": pd_, "gain": gain, "return_time": ret, "null": null,
            "punished": punished, "unprofitable": unprofitable, "returned": returned}


# ---------------------------------------------------------------------- equilibrium check
@njit(cache=True)
def _eq_one(G, last, EPI, m, delta, tol, max_iter):
    """Is each agent's learned strategy a best response to the other agents' strategies?

    With rivals' strategies fixed, agent i faces a finite Markov decision problem: the
    state is last period's joint price, and its own price a moves play to the joint
    action (a, rivals' learned prices in that state). V_opt solves that problem by value
    iteration; V_pol is the value of following the learned strategy instead. Returns,
    per agent, the mean relative loss (V_opt - V_pol) / V_opt over the states of the
    limit cycle, the largest relative loss over all states, and the share of all states
    in which the learned price attains the optimal value.
    """
    n, S = G.shape
    pw = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        pw[i] = pw[i - 1] * m
    nxt = np.empty(S, dtype=np.int64)
    for s in range(S):
        nxt[s] = _step(G, s, m)
    cyc = limit_cycle(G, last, m)
    loss_path = np.empty(n)
    loss_max = np.empty(n)
    share_opt = np.empty(n)
    for i in range(n):
        v_opt = np.zeros(S)
        v_pol = np.zeros(S)
        new = np.empty(S)
        for _ in range(max_iter):
            diff = 0.0
            for s in range(S):
                base = nxt[s] - G[i, s] * pw[i]
                best = -1e300
                for a in range(m):
                    j = base + a * pw[i]
                    v = EPI[j, i] + delta * v_opt[j]
                    if v > best:
                        best = v
                new[s] = best
                d = abs(best - v_opt[s])
                if d > diff:
                    diff = d
            v_opt[:] = new
            if diff < tol:
                break
        for _ in range(max_iter):
            diff = 0.0
            for s in range(S):
                j = nxt[s]
                new[s] = EPI[j, i] + delta * v_pol[j]
                d = abs(new[s] - v_pol[s])
                if d > diff:
                    diff = d
            v_pol[:] = new
            if diff < tol:
                break
        n_opt = 0
        worst = 0.0
        for s in range(S):
            # value of the learned price now and optimal play afterwards
            q_learned = EPI[nxt[s], i] + delta * v_opt[nxt[s]]
            if v_opt[s] - q_learned <= 1e-9:
                n_opt += 1
            rel = (v_opt[s] - v_pol[s]) / v_opt[s]
            if rel > worst:
                worst = rel
        share_opt[i] = n_opt / S
        loss_max[i] = worst
        acc = 0.0
        for t in range(cyc.shape[0]):
            s = cyc[t]
            acc += (v_opt[s] - v_pol[s]) / v_opt[s]
        loss_path[i] = acc / cyc.shape[0]
    return loss_path, loss_max, share_opt


@njit(parallel=True, cache=True)
def _eq_many(G_all, last, EPI, m, delta, tol, max_iter):
    n_sess, n, S = G_all.shape
    loss_path = np.empty((n_sess, n))
    loss_max = np.empty((n_sess, n))
    share_opt = np.empty((n_sess, n))
    for k in prange(n_sess):
        a, b, c = _eq_one(G_all[k].astype(np.int64), last[k], EPI, m, delta, tol, max_iter)
        loss_path[k] = a
        loss_max[k] = b
        share_opt[k] = c
    return loss_path, loss_max, share_opt


def equilibrium_check(env: Env, G, last, tol=1e-12, max_iter=5000, eps=1e-8):
    """Test whether learned strategy profiles are Nash equilibria of the repeated game.

    Strategies are restricted to one-period memory, which is without loss for a best
    response to one-period-memory rivals. Per session:
      loss_path      (sessions, n) relative value lost on the limit cycle by not playing
                     a best response (the paper's "Q-loss", measured on the path)
      nash_on_path   every agent's loss on the path is below eps: no agent can gain by
                     switching to any other strategy, starting from where play has settled
      nash_all       every agent's strategy is optimal from every state (subgame perfect
                     within the one-period-memory class)
      share_optimal  (sessions, n) share of states in which the learned price is optimal
    """
    assert env.cfg.memory == 1, "the equilibrium check needs agents that condition on past prices"
    lp, lm, so = _eq_many(np.asarray(G), np.asarray(last, dtype=np.int64), env.EPI, env.m,
                          env.cfg.delta, tol, max_iter)
    return {"loss_path": lp, "loss_max": lm, "share_optimal": so,
            "nash_on_path": (lp < eps).all(axis=1), "nash_all": (lm < eps).all(axis=1)}
