"""The warm start's basin search: relative tolerance, landscape probe, neighbours, memory, anti-cycling.

The cost of a bath fit often has several near-degenerate local minima a few ``delta`` apart along a
soft direction.  In a NiO DFT+DMFT run (Dec 2026) the eg block had up to three, 0.1-7 % apart, the
cheapest one changing with the hybridization; basin hopping never found the neighbours, and the
bath kept whichever basin it was in until it vanished, so the loop cycled.
"""

import numpy as np
import pytest

from rspt2spectra import bath_optimizer as bo
from rspt2spectra.bath_optimizer import get_hyb
from rspt2spectra.fit_options import FitOptions, parse_fit_tokens
from rspt2spectra.hyb_fit import _warm_select
from rspt2spectra.symmetries import trivial_symmetry

W = np.linspace(-1.5, 1.5, 601)
DELTA = 0.02
Z = W + 1j * DELTA
SYM = trivial_symmetry(1)
BOUNDS = [(W[0], W[-1])]


def _band(lo, hi, total=0.03, n=300):
    """A smooth semicircular band on ``[lo, hi]``."""
    eb = np.linspace(lo, hi, n)
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    weight = np.sqrt(np.clip(1 - ((eb - centre) / half) ** 2, 0, None))
    return get_hyb(Z, eb, np.sqrt(total * weight / weight.sum()).reshape(-1, 1))


def _two_peaks(a):
    """Two separated bands; ``a`` weighs the right one.  Fitted with three poles, 2+1 and 1+2 compete."""
    left = _band(-0.55, -0.25, 0.02)
    right = _band(0.25, 0.55, 0.02 * a)
    return left + right


LEFT_HEAVY = np.array([-0.445, -0.354, 0.4])
RIGHT_HEAVY = np.array([-0.4, 0.354, 0.445])


def _setup(hyb):
    z, weight_array, W_mn = bo._varpro_setup(W, DELTA, np.ones_like, 3)
    fg = bo._gap_cost_and_grad(bo._varpro_cost_and_full_grad, z, hyb, weight_array, W_mn, SYM)
    return z, weight_array, W_mn, fg


def _candidates(hyb, seeds, **kwargs):
    return bo.get_v_and_eb_varpro_candidates(W, DELTA, hyb, seeds, BOUNDS, 0.0, None, np.ones_like, SYM, **kwargs)


def _select(hyb, warm_seed, memory=None, tol=0.05, basin_memory=4, prox=0.0):
    """`_warm_select` with the warm seed standing in for the global fit (no random search)."""
    held = bo.get_v_and_eb_varpro_held(W, DELTA, hyb, warm_seed, BOUNDS, 0.0, None, np.ones_like, SYM)
    v, eb, C, cost = held
    global_fit = (eb, v, C, abs(cost), np.sort(warm_seed))
    return _warm_select(
        W,
        DELTA,
        hyb,
        np.sort(warm_seed),
        memory,
        global_fit,
        BOUNDS,
        0.0,
        None,
        np.ones_like,
        SYM,
        W[0],
        W[-1],
        tol,
        basin_memory,
        prox,
    )


def test_the_local_objective_is_the_relative_cost():
    hyb = _band(-0.6, -0.1)
    z, weight_array, W_mn, fg = _setup(hyb)
    eb = np.array([-0.5, -0.35, -0.2])
    raw = bo._varpro_cost_and_full_grad(eb, z, hyb, weight_array, W_mn, SYM)[0]
    assert fg(bo._eb_to_gaps(eb, DELTA))[0] == pytest.approx(raw / bo._zero_model_cost(hyb, weight_array, W_mn))


def test_refinement_converges_to_the_minimum_from_anywhere_in_its_basin():
    # On the raw cost (~1e-4) tol=1e-6 stopped a few delta short along soft directions.
    hyb = _band(-0.6, -0.1)
    ends = [
        c[0]["free"]
        for c in (
            _candidates(hyb, [s], neighbours=False)[0]
            for s in (
                np.array([-0.5, -0.4, -0.3, -0.2]),
                np.array([-0.47, -0.38, -0.31, -0.23]),
                np.array([-0.49, -0.40, -0.29, -0.21]),
            )
        )
    ]
    for end in ends[1:]:
        np.testing.assert_allclose(end, ends[0], atol=1e-4)


def test_landscape_probe_matches_the_curvature_of_the_cost():
    hyb = _band(-0.6, -0.1)
    *_, fg = _setup(hyb)
    candidates, landscape = _candidates(hyb, [np.array([-0.5, -0.4, -0.3, -0.2])])
    e0 = candidates[0]["free"]
    for k in range(len(e0)):
        u = landscape.modes[:, k]
        h = 1e-3
        cost = [fg(bo._eb_to_gaps(e0 + s * h * u, DELTA))[0] for s in (-1, 0, 1)]
        second = (cost[0] - 2 * cost[1] + cost[2]) / h**2
        assert landscape.curvature[k] == pytest.approx(second * DELTA**2 / (2 * cost[1]), rel=2e-2, abs=1e-6)
    assert np.all(np.diff(landscape.curvature) >= 0)


def test_neighbour_search_finds_the_better_basin_beside_the_incumbent():
    # A pole parked above the band is a local minimum; the search finds the one with all four in it.
    hyb = _band(-0.6, -0.1)
    candidates, _ = _candidates(hyb, [np.array([-0.453, -0.35, -0.247, 0.535])])
    assert candidates[0]["free"][-1] > 0
    best = min(candidates, key=lambda c: c["cost"])
    assert best["seed"] is None
    assert np.all(best["free"] < 0)
    assert best["cost"] < 0.8 * candidates[0]["cost"]


def test_a_weak_pole_sliding_along_a_flat_direction_is_one_basin():
    # Moving the parked pole hardly changes the model: those endpoints are one basin, not many.
    hyb = _band(-0.6, -0.1)
    candidates, _ = _candidates(hyb, [np.array([-0.453, -0.35, -0.247, 0.535])])
    assert len(candidates) <= 3


def test_the_search_draws_no_random_numbers():
    hyb = _two_peaks(1.1)
    a, _ = _candidates(hyb, [LEFT_HEAVY, RIGHT_HEAVY])
    b, _ = _candidates(hyb, [LEFT_HEAVY, RIGHT_HEAVY])
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x["eb"], y["eb"])


def test_a_remembered_basin_wins_when_cheaper_by_more_than_the_margin():
    hyb = _two_peaks(1.1)
    memory = {"basins": [LEFT_HEAVY, RIGHT_HEAVY], "departures": [0.0, 0.0]}
    out = _select(hyb, LEFT_HEAVY, memory)
    assert out["status"] == "switched"
    assert out["source"] == "remembered basin"
    assert np.sort(out["fit"][0])[1] > 0  # two poles on the right
    # The chosen basin is remembered first, the one it left after it with one more departure.
    first, second = (np.asarray(b) for b in out["memory"]["basins"][:2])
    assert bo.same_basin(first, RIGHT_HEAVY, DELTA * 10)
    assert bo.same_basin(second, LEFT_HEAVY, DELTA * 10)
    assert out["memory"]["departures"][1] == pytest.approx(0.9)


def test_the_incumbent_is_kept_within_the_margin_and_without_memory():
    hyb = _two_peaks(1.1)
    memory = {"basins": [LEFT_HEAVY, RIGHT_HEAVY], "departures": [0.0, 0.0]}
    assert _select(hyb, LEFT_HEAVY, memory, tol=0.2)["status"] == "refined"
    out = _select(hyb, LEFT_HEAVY, None, basin_memory=0)
    assert out["status"] == "refined"
    assert "memory" not in out


def test_returning_to_a_basin_just_left_needs_a_larger_margin():
    hyb = _two_peaks(1.1)
    fresh = {"basins": [LEFT_HEAVY, RIGHT_HEAVY], "departures": [0.0, 0.0]}
    left_recently = {"basins": [LEFT_HEAVY, RIGHT_HEAVY], "departures": [0.0, 2.0]}
    assert _select(hyb, LEFT_HEAVY, fresh)["status"] == "switched"
    assert _select(hyb, LEFT_HEAVY, left_recently)["status"] == "refined"


def test_a_hybridization_that_flips_the_cheaper_basin_every_call_does_not_make_the_bath_cycle():
    # Each call the other basin is ~6 % cheaper: without memory of departures it would switch every time.
    current, memory, switches = LEFT_HEAVY, None, []
    for call in range(8):
        hyb = _two_peaks(1.1 if call % 2 == 0 else 1 / 1.1)
        memory = memory or {"basins": [LEFT_HEAVY, RIGHT_HEAVY], "departures": [0.0, 0.0]}
        out = _select(hyb, current, memory)
        switches.append(out["status"] == "switched")
        current = np.asarray(out["memory"]["basins"][0])
        memory = out["memory"]
    assert sum(switches) <= 2
    assert not any(switches[-4:])


def test_prox_damps_how_far_the_incumbent_moves():
    hyb = _band(-0.6, -0.1)
    start = _candidates(hyb, [np.array([-0.5, -0.4, -0.3, -0.2])], neighbours=False)[0][0]["free"]
    shifted = _band(-0.55, -0.05)
    free = _candidates(shifted, [start], neighbours=False)[0][0]["free"]
    damped = _candidates(shifted, [start], neighbours=False, prox=0.9)[0][0]["free"]
    assert np.max(np.abs(damped - start)) < 0.5 * np.max(np.abs(free - start))


@pytest.mark.parametrize("prox", [0.25, 0.5, 0.8])
def test_prox_is_the_fraction_of_the_soft_step_held_back(prox):
    # The curvature sets the penalty, so bath_prox means the same in any landscape: along the
    # softest direction the incumbent takes 1 - prox of the step to its basin's minimum.
    hyb = _band(-0.6, -0.1)
    start = _candidates(hyb, [np.array([-0.5, -0.4, -0.3, -0.2])], neighbours=False)[0][0]["free"]
    candidates, landscape = _candidates(_band(-0.58, -0.08), [start], neighbours=False, prox=prox)
    damped, minimum = candidates[0]["free"] - start, candidates[1]["free"] - start
    soft = landscape.modes[:, 0]
    assert (soft @ damped) / (soft @ minimum) == pytest.approx(1 - prox, abs=0.03)


def test_fit_options_read_the_new_words():
    options, rest = parse_fit_tokens(["basin_memory", "2", "bath_prox", "0.05", "keep"])
    assert (options.basin_memory, options.bath_prox, rest) == (2, 0.05, ["keep"])
    with pytest.raises(ValueError):
        FitOptions(basin_memory=-1)
    with pytest.raises(ValueError):
        FitOptions(bath_prox=-0.1)
    with pytest.raises(ValueError, match="below 1"):
        FitOptions(bath_prox=1.0)


def test_prox_is_not_undone_by_its_own_basins_undamped_minimum():
    # The damped incumbent is dearer than its basin's undamped minimum; that must not count as a rival.
    hyb = _band(-0.6, -0.1)
    start = _candidates(hyb, [np.array([-0.5, -0.4, -0.3, -0.2])], neighbours=False)[0][0]["free"]
    shifted = _band(-0.55, -0.05)
    out = _select(shifted, start, None, tol=0.0, prox=0.9)
    assert out["status"] == "refined"
    moved = np.max(np.abs(np.sort(out["fit"][0]) - start))
    free = _select(shifted, start, None, tol=0.0)
    assert moved < 0.5 * np.max(np.abs(np.sort(free["fit"][0]) - start))
