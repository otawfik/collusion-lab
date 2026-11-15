"""Deep Q-network pricing agents (PyTorch, CPU), many independent sessions per batch.

Each firm in each session owns a small MLP mapping last period's prices to one Q-value
per grid price. Networks never share parameters: the weights carry a leading batch
dimension (sessions x firms) and are applied with batched matrix products, so one
optimiser step updates every network on its own loss. This is only a speed device.

Differences from the tabular agents, all deliberate:
  * inputs are last period's prices scaled so p_N -> 0 and p_M -> 1 (no one-hot state),
    so the network has to generalise across states;
  * experience replay and a periodically synced target network (standard DQN);
  * rewards are rescaled to (pi - pi_N) / (pi_M - pi_N), an affine map that leaves the
    optimal policy unchanged;
  * there is no convergence criterion: training runs a fixed number of periods and the
    final greedy policy is evaluated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class DQNConfig:
    periods: int = 200_000
    beta: float = 3e-5            # epsilon_t = exp(-beta t)
    delta: float = 0.95
    hidden: int = 32
    lr: float = 5e-4
    batch: int = 32
    buffer: int = 20_000
    target_sync: int = 500
    warmup: int = 500
    memory: int = 1               # 0: constant input, the network cannot see past prices
    checkpoints: int = 20
    threads: int = 2


class BatchedMLP:
    """B independent two-hidden-layer MLPs evaluated together."""

    def __init__(self, B, n_in, hidden, n_out, gen):
        def init(fan_in, *shape):
            bound = 1.0 / math.sqrt(fan_in)
            return ((torch.rand(*shape, generator=gen) * 2 - 1) * bound).requires_grad_()

        self.params = [init(n_in, B, n_in, hidden), init(n_in, B, 1, hidden),
                       init(hidden, B, hidden, hidden), init(hidden, B, 1, hidden),
                       init(hidden, B, hidden, n_out), init(hidden, B, 1, n_out)]

    @staticmethod
    def forward(params, x):
        """x: (B, N, n_in) -> (B, N, n_out)."""
        w1, b1, w2, b2, w3, b3 = params
        h = torch.relu(torch.baddbmm(b1, x, w1))
        h = torch.relu(torch.baddbmm(b2, h, w2))
        return torch.baddbmm(b3, h, w3)


def state_features(env, memory=1):
    """(J, n) inputs: every firm's last price scaled so that p_N -> 0 and p_M -> 1."""
    n, m = env.n, env.m
    J = m ** n
    idx = (np.arange(J)[:, None] // m ** np.arange(n)) % m
    lo, hi = env.bench["p_nash"].mean(), env.bench["p_mono"].mean()
    F = (env.grid[idx] - lo) / (hi - lo)
    if not memory:
        F = np.zeros_like(F)
    return torch.tensor(F, dtype=torch.float32)


def greedy_policies(params, F, S, n):
    """Greedy price index of every network in every state: (S, n, J) int16."""
    with torch.no_grad():
        q = BatchedMLP.forward(params, F.unsqueeze(0).expand(S * n, -1, -1))
        return q.argmax(dim=2).reshape(S, n, -1).to(torch.int16).numpy()


def train_dqn(env, n_sessions, seed, cfg: DQNConfig | None = None):
    """Train n_sessions independent DQN markets. Returns final greedy tables and checkpoints."""
    cfg = cfg or DQNConfig()
    torch.set_num_threads(cfg.threads)
    gen = torch.Generator().manual_seed(int(seed))
    S, n, m = n_sessions, env.n, env.m
    J, B = m ** n, n_sessions * env.n
    F = state_features(env, cfg.memory)
    pin, pim = env.bench["pi_nash"].mean(), env.bench["pi_mono"].mean()
    R = torch.tensor((env.EPI - pin) / (pim - pin), dtype=torch.float32)       # (J, n)
    pw = torch.tensor(m ** np.arange(n), dtype=torch.long)
    net = BatchedMLP(B, n, cfg.hidden, m, gen)
    target = [p.detach().clone() for p in net.params]
    opt = torch.optim.Adam(net.params, lr=cfg.lr)
    buf_prev = torch.zeros(S, cfg.buffer, dtype=torch.long)
    buf_cur = torch.zeros(S, cfg.buffer, dtype=torch.long)
    state = torch.randint(0, J, (S,), generator=gen)
    rows = torch.arange(S).unsqueeze(1)
    firm = torch.arange(n).repeat(S)                       # network b belongs to firm b % n
    every = max(1, cfg.periods // cfg.checkpoints)
    ckpt_t, ckpt_G, ckpt_last = [], [], []
    for t in range(cfg.periods):
        eps = math.exp(-cfg.beta * t)
        with torch.no_grad():
            x = F[state].repeat_interleave(n, dim=0).unsqueeze(1)             # (B, 1, n)
            greedy = BatchedMLP.forward(net.params, x).argmax(dim=2).reshape(S, n)
        explore = torch.rand(S, n, generator=gen) < eps
        rand_a = torch.randint(0, m, (S, n), generator=gen)
        acts = torch.where(explore, rand_a, greedy)
        joint = (acts * pw).sum(dim=1)
        slot = t % cfg.buffer
        buf_prev[:, slot] = state
        buf_cur[:, slot] = joint
        state = joint
        if t >= cfg.warmup:
            filled = min(t + 1, cfg.buffer)
            pick = torch.randint(0, filled, (S, cfg.batch), generator=gen)
            jp = buf_prev[rows, pick].repeat_interleave(n, dim=0)             # (B, N)
            jc = buf_cur[rows, pick].repeat_interleave(n, dim=0)
            a = (jc // pw[firm].unsqueeze(1)) % m
            r = R[jc, firm.unsqueeze(1).expand_as(jc)]
            s_in = F[jp] if cfg.memory else torch.zeros(B, cfg.batch, n)
            s_next = F[jc] if cfg.memory else s_in
            q = BatchedMLP.forward(net.params, s_in).gather(2, a.unsqueeze(2)).squeeze(2)
            with torch.no_grad():
                y = r + cfg.delta * BatchedMLP.forward(target, s_next).max(dim=2).values
            loss = torch.nn.functional.smooth_l1_loss(q, y, reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if t % cfg.target_sync == 0:
                target = [p.detach().clone() for p in net.params]
        if (t + 1) % every == 0 or t + 1 == cfg.periods:
            ckpt_t.append(t + 1)
            ckpt_G.append(greedy_policies(net.params, F, S, n))
            ckpt_last.append(state.numpy().copy())
    G = ckpt_G[-1]
    if not cfg.memory:
        ckpt_G = [g[:, :, :1].copy() for g in ckpt_G]
        G = ckpt_G[-1]
    return {"G": G, "last": ckpt_last[-1], "ckpt_t": ckpt_t, "ckpt_G": ckpt_G,
            "ckpt_last": ckpt_last}
