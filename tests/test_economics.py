import numpy as np
import pytest

from lab.economics import (Market, consumer_surplus_table, decode, price_grid, profit_gain,
                           profit_tables)


def test_shares_sum_to_one_with_outside_good():
    mk = Market(n=3)
    p = np.array([1.2, 1.7, 2.4])
    q = mk.shares(p)
    assert np.all(q > 0)
    assert q.sum() + mk.outside_share(p) == pytest.approx(1.0, abs=1e-14)


def test_share_formula_by_hand():
    mk = Market()
    p = np.array([1.5, 1.8])
    e = np.exp((2.0 - p) / 0.25)
    expected = e / (e.sum() + np.exp(0.0))
    assert mk.shares(p) == pytest.approx(expected, rel=1e-12)


def test_profit_is_margin_times_quantity():
    mk = Market(c=(1.0, 0.8))
    p = np.array([1.6, 1.4])
    assert mk.profits(p) == pytest.approx((p - np.array([1.0, 0.8])) * mk.shares(p))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_nash_satisfies_first_order_condition(n):
    # logit FOC: p_i - c_i = mu / (1 - q_i)
    mk = Market(n=n)
    p = mk.nash_prices()
    q = mk.shares(p)
    assert p - 1.0 == pytest.approx(mk.mu / (1 - q), abs=1e-7)


def test_nash_has_no_profitable_unilateral_deviation():
    mk = Market(c=(1.0, 0.75))
    p = mk.nash_prices()
    base = mk.profits(p)
    for i in range(2):
        for dev in np.linspace(0.8, 3.0, 2201):
            q = p.copy()
            q[i] = dev
            assert mk.profits(q)[i] <= base[i] + 1e-9


@pytest.mark.parametrize("n", [2, 3])
def test_monopoly_satisfies_first_order_condition(n):
    # joint-profit FOC with logit demand: common markup p - c = mu / q_0
    mk = Market(n=n)
    p = mk.monopoly_prices()
    assert p - 1.0 == pytest.approx(mk.mu / mk.outside_share(p), abs=1e-6)


def test_monopoly_beats_grid_search():
    mk = Market()
    best = mk.profits(mk.monopoly_prices()).sum()
    g = np.linspace(1.0, 3.0, 401)
    grid_best = max(mk.profits(np.array([a, b])).sum() for a in g for b in g)
    assert best >= grid_best - 1e-12


def test_baseline_benchmark_values():
    # values implied by the paper's baseline parameters; the grid end points match the
    # 1.43 ... 1.97 grid shown in the authors' slides
    b = Market().benchmarks()
    assert b["p_nash"] == pytest.approx([1.47293, 1.47293], abs=1e-4)
    assert b["p_mono"] == pytest.approx([1.92498, 1.92498], abs=1e-4)
    assert b["pi_nash"] == pytest.approx([0.22293, 0.22293], abs=1e-4)
    assert b["pi_mono"] == pytest.approx([0.33749, 0.33749], abs=1e-4)
    assert b["pi_mono"][0] > b["pi_nash"][0]
    assert b["cs_nash"] > b["cs_mono"]
    grid = price_grid(b["p_nash"], b["p_mono"])
    assert len(grid) == 15
    assert grid[0] == pytest.approx(1.4277, abs=1e-3)
    assert grid[-1] == pytest.approx(1.9702, abs=1e-3)
    assert np.allclose(np.diff(grid), np.diff(grid)[0])


def test_more_firms_lower_nash_price():
    p = [Market(n=n).nash_prices()[0] for n in (2, 3, 4)]
    assert p[0] > p[1] > p[2]


def test_consumer_surplus_derivative_is_minus_demand():
    # Roy's identity for the logit inclusive value: dCS/dp_i = -q_i
    mk = Market()
    p = np.array([1.6, 1.75])
    h = 1e-6
    for i in range(2):
        up, dn = p.copy(), p.copy()
        up[i] += h
        dn[i] -= h
        slope = (mk.consumer_surplus(up) - mk.consumer_surplus(dn)) / (2 * h)
        assert slope == pytest.approx(-mk.shares(p)[i], abs=1e-7)


def test_consumer_surplus_closed_form_and_limit():
    mk = Market()
    p = np.array([1.5, 1.5])
    expected = 0.25 * np.log(2 * np.exp(0.5 / 0.25) + 1.0)
    assert mk.consumer_surplus(p) == pytest.approx(expected, rel=1e-12)
    # prohibitive prices leave only the outside good: CS -> a_0 = 0
    assert mk.consumer_surplus(np.array([50.0, 50.0])) == pytest.approx(0.0, abs=1e-9)


def test_profit_table_indexing_and_cs_table():
    mk = Market(n=3, c=(1.0, 0.9, 0.8))
    grid = np.linspace(1.3, 2.0, 4)
    PI = profit_tables(mk, grid)
    CS = consumer_surplus_table(mk, grid)
    assert PI.shape == (1, 64, 3)
    for j in (0, 7, 27, 63):
        acts = decode(j, 4, 3)
        p = grid[list(acts)]
        assert PI[0, j] == pytest.approx(mk.profits(p))
        assert CS[j] == pytest.approx(mk.consumer_surplus(p))
    assert decode(1 + 4 * 2 + 16 * 3, 4, 3) == (1, 2, 3)


def test_demand_noise_is_an_expectation():
    mk = Market(a0_states=(-0.2, 0.2))
    p = np.array([1.6, 1.6])
    lo, hi = Market(a0_states=(-0.2,)), Market(a0_states=(0.2,))
    assert mk.profits(p) == pytest.approx(0.5 * (lo.profits(p) + hi.profits(p)))
    assert mk.consumer_surplus(p) == pytest.approx(
        0.5 * (lo.consumer_surplus(p) + hi.consumer_surplus(p)))


def test_profit_gain_normalisation():
    assert profit_gain(0.22, 0.22, 0.34) == pytest.approx(0.0)
    assert profit_gain(0.34, 0.22, 0.34) == pytest.approx(1.0)
    assert profit_gain(0.28, 0.22, 0.34) == pytest.approx(0.5)
