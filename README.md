# collusion-lab

Two pricing algorithms that have never been told about each other, each maximising its
own profit by trial and error, end up charging well above the competitive price and
punishing each other for undercutting. That is the result of Calvano, Calzolari,
Denicolò and Pastorello, "Artificial Intelligence, Algorithmic Pricing, and Collusion"
(*American Economic Review*, 2020). This repository rebuilds their experiment from the
model up, checks it against the numbers the authors presented, and then pushes on it in
five directions.

Every number below is generated from the files in `results/full/`. The full set of
tables, with confidence intervals, is in [docs/tables.md](docs/tables.md).

## What came out

| question | answer here | sessions |
|---|---|---|
| Do Q-learning duopolists price above the competitive level? | Yes. Profit gain Δ = 0.85 (0 = Bertrand-Nash, 1 = monopoly); the authors report 0.85 | 1,000 |
| Is a price cut punished? | In 89% of sessions the rival cuts its price the next period, and in 93% the deviation loses money | 1,000 |
| Are the learned strategies an equilibrium? | No. In 0% of baseline sessions are both strategies best responses to each other; an optimising rival would gain 13% in value. The authors' slides report about half of sessions in equilibrium for a "representative experiment" | 1,000 |
| Does it survive other learning rates and exploration speeds? | Δ stays between 0.66 and 0.89 over a 10 × 7 grid | 100 per cell |
| More firms? | Δ = 0.85, 0.64, 0.55 for 2, 3, 4 firms (authors: 0.85, 0.64, 0.56) | 500, 500, 200 |
| Does a price cap help consumers? | Partly. A cap a quarter of the way to the monopoly price cuts Δ to 0.38, but the firms price exactly at the cap, so consumers are still 14% worse off than under competition | 300 per row |
| Do neural-network agents collude too? | Much less within the budget tested: Δ = 0.41 after 200,000 periods, against 0.73 for tabular agents given the same budget, and the networks' policies were still changing when training stopped | 96 per arm |
| Can it be detected from prices alone? | Not reliably. A classifier scores AUC 1.00 on held-out markets like its training set, then flags 98% of competitive firms that simply best-respond to each other | 240 to 300 per test |

Three of these disagree with the source or are negative results. They are stated in
full in [Where this does not match](#where-this-does-not-match).

## The experiment

Two firms sell differentiated products with logit demand (quality 2, marginal cost 1,
differentiation μ = 0.25, outside good 0). The one-shot Bertrand-Nash price is 1.4729
and the joint-monopoly price is 1.9250. Each firm chooses from 15 prices spanning
slightly more than that range.

Each firm is a tabular Q-learner whose state is last period's pair of prices. It
explores at random with probability exp(−βt) and otherwise plays the price its table
ranks highest. Baseline: learning rate α = 0.15, β = 4 × 10⁻⁶, discount factor 0.95. A
session ends when neither firm's preferred price in any state has changed for 100,000
periods, which takes 1.87 million periods on average.

The outcome measure is the profit gain Δ = (π − π_N) / (π_M − π_N), computed on the
cycle the two frozen strategies settle into. In 37% of baseline sessions that cycle is
longer than one period, and in 36% the two firms end on the same price.

Punishment is tested the way the paper does it: after learning stops, one firm is
forced to its static best response for one period and both strategies are then played
forward.

![Baseline price distribution and impulse response](docs/replication.png)

The right-hand panel is the signature of the result. The rival answers the cut with a
deeper cut, and both climb back to the original price within about ten periods.

### Controls

| agents | Δ | deviation punished | deviation unprofitable |
|---|---|---|---|
| baseline | 0.85 [0.84, 0.85] | 89% | 93% |
| no memory | 0.96 [0.96, 0.97] | 0% | 0% |
| myopic (discount factor 0) | 0.22 [0.21, 0.23] | 25% | 0% |
| no memory, myopic | 0.26 [0.24, 0.27] | 0% | 0% |

Agents that ignore the future price close to the competitive level. Agents that are
patient but cannot see past prices reach prices as high as the baseline with no
punishment behind them: undercutting them is always profitable. High prices alone are
therefore not evidence of a reward-punishment scheme, which is what the detector
section below runs into.

### Learning rate and exploration

The paper's main robustness exercise is a 100 × 100 grid of (α, β) with 1,000 sessions
per cell. This is a 10 × 7 grid with 100 sessions per cell.

![Grid of learning rate and exploration](docs/grid.png)

Profit gain is between 0.66 and 0.89 everywhere. More exploration (smaller β) makes
punishment close to universal. It also makes equilibrium play more common, up to 56% of
sessions in one cell, but never at the baseline's exploration rate. At α = 0.125,
β = 10⁻⁵ sessions take 940,000 periods to converge, against 850,000 quoted by the
authors.

## Extensions

### (a) Number of firms

![Profit gain by number of firms](docs/nfirms.png)

Profit gain falls as firms are added and matches the authors' figures to within 0.01.
With four firms each agent has 50,625 states and sessions take 12.8 million periods.

### (b) Asymmetric costs and a demand shock

![Asymmetric costs](docs/asymmetry.png)

Giving one firm a cost advantage lowers the industry profit gain from 0.85 to 0.73 when
its cost is halved. The high-cost firm gains the most relative to its own competitive
profit (96% above it at the largest asymmetry, against 34% for the efficient firm).

![Demand shock](docs/shock.png)

After the agents converge, demand shifts permanently and learning continues. When
demand falls, 90% of each firm's preferred prices change, profits dip for several
hundred thousand periods, and the firms settle on a profit gain of 0.87 again (0.81 if
exploration is restarted). When demand rises nothing changes at all: no preferred price
moves, and the firms stay at a profit gain of 0.65 when 0.92 is attainable on their
price grid. Realised profits now exceed what the tables expected, so the existing
choices are only reinforced.

### (c) Policy interventions

![Policy interventions](docs/policy.png)

| intervention | Δ | consumer surplus vs competition |
|---|---|---|
| none | 0.86 | −39.7% |
| price cap 25% of the way from p_N to p_M | 0.38 | −14.3% |
| price cap 50% | 0.54 | −20.9% |
| price cap 75% | 0.68 | −27.6% |
| demand noise, a₀ = ±0.4 | 0.72 | −32.9% |
| menu cost 0.05 per price change | 0.73 | −30.4% |

Caps help consumers, but the tightest cap acts as a focal point: both firms sit exactly
on it. Demand noise and menu costs each reduce the profit gain by about 0.13 at their
largest setting, and at that setting punishment becomes less reliable (78% and 66% of
sessions). Consumer surplus and profit are reported gross of the menu cost.

### (d) Neural-network agents

Each firm's Q-table is replaced by a small network (two hidden layers of 32 units,
experience replay, target network) that sees last period's prices as two numbers
instead of a table index.

![DQN learning curves](docs/dqn.png)

| agents | periods | Δ | deviation punished |
|---|---|---|---|
| DQN, one-period memory | 200,000 | 0.41 [0.37, 0.46] | 48% |
| DQN, no memory | 200,000 | 0.26 [0.23, 0.29] | 0% |
| tabular, same budget and exploration | 200,000 | 0.73 [0.72, 0.75] | 72% |
| tabular, to convergence | 1,865,671 | 0.86 [0.84, 0.87] | 92% |

Networks that can see past prices reach higher profits than ones that cannot, and
about half of them learn to answer a price cut. They are well short of the tabular
agents on the same budget. This is not a converged result: 49% of each network's
preferred prices changed in the last 5% of training, and both curves were still moving.
A session takes 23 seconds, which is what limited the budget.

### (e) Detecting it from prices

A gradient-boosted classifier is trained on 200-period price windows to separate agents
that can punish (baseline) from agents that cannot (no memory, with either discount
factor). One set of features uses price levels, the other only dynamics: how often
prices change, how long they stay away from their usual level, whether a cut is
followed by a cut.

![Detector results](docs/detector.png)

| test set | AUC, dynamics features | flagged, positives | flagged, negatives |
|---|---|---|---|
| held-out sessions, same setup | 1.00 | 100% | 0% |
| less random price movement than in training | 0.95 | 89% | 0% |
| more random price movement than in training | 0.86 | 100% | 99% |
| markets under a price cap | 1.00 | 97% | 0% |
| DQN agents | 1.00 | 94% | 0% |
| competitive firms that best-respond to each other | n/a | n/a | 98% |

The last row is the important one. Firms playing the static best response to each
other's last price are competitive by construction, and the detector flags 98% of them.
It has learned to recognise prices that react to each other, which is not the same
thing as collusion. Its threshold also stops working when prices are noisier than in training: it then
flags nearly everything. The "DQN agents" row is labelled by
architecture; against whether each DQN session actually punishes, the AUC is 0.83.

## Where this does not match

**Equilibrium play.** The authors' slides report that in a representative experiment
about half of sessions end with both strategies being best responses, with under 0.1%
of value left on the table otherwise. Here, at the baseline, it is 0 of 1,000 sessions
and 13%. The test solves each firm's best response to the other's frozen strategy
exactly, by value iteration. The share does rise with more exploration and reaches 56% in one grid cell, so the likely explanation is that the
slides' figure is for a much slower exploration rate than the baseline. I could not
confirm which parameters they used.

**Controls.** The slides describe the profit gain as tending to zero without memory or
with myopic agents. Here it is 0.22 to 0.26 for myopic agents and 0.96 for patient
agents without memory. The second is not collusion in the paper's sense, since no
deviation is ever punished, but it is not zero either.

**The reference numbers are second-hand.** They are taken from the slides Vincenzo
Denicolò presented at an FTC hearing, not from the published tables. Sources
and URLs are stored next to each comparison in the result files.

**Scale.** The grid is 70 cells of 100 sessions, not 10,000 cells of 1,000. The DQN
arms have 96 sessions and a fixed budget. Confidence intervals are 95% bootstrap
intervals over sessions and say nothing about parameters that were not varied.

**The detector is trained on simulated agents only.** Nothing here has been run on real
market prices.

## Speed

The learning loop is compiled with numba and runs sessions in parallel. One baseline
session takes 0.09 seconds on one thread (51 ns per period) on an 8-core Apple silicon
laptop. The full results were produced on that laptop while it was heavily loaded with
other work, so the wall times in `results/full/run_meta.json` (7.7 hours for the grid)
are far above what the kernel needs.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux, optional: smaller install
pip install -e ".[dev]"

make test       # unit tests
make check      # every experiment at small scale, compared with results/quick (what CI runs)
make full       # the numbers above, into results/full
make docs       # figures and docs/tables.md from results/full
```

Sessions are seeded, so the tabular results are identical from run to run on one
platform. `lab.check` allows a tolerance across platforms, mainly for PyTorch. The grid
and DQN experiments save as they go and resume if interrupted.

## Layout

```
lab/economics.py      demand, profits, consumer surplus, Nash and monopoly solvers
lab/qlearn.py         Q-learning kernel and convergence test
lab/session.py        session runner, limit cycles, deviation test, best-response test
lab/dqn.py            batched DQN agents
lab/detector.py       price-window features and classifier
lab/experiments/      one module per experiment
lab/reproduce.py      runs them; lab/check.py compares runs; lab/tables.py, lab/plots.py
results/full/         the results reported here, per-session CSVs included
results/quick/        small-scale results that CI reproduces on every push
tests/                unit tests for the economics, the learning rule and each test protocol
```
