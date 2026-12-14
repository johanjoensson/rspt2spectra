"""Poles that leave the fit window, or keep no residue, must not cost the rest of the fit.

The local minimizer bounds each gap of the ``[first energy, gaps]`` parametrization, not their
cumulative sum, so its top poles can end past the window.  The polish used to repair that by
lowering the leading energy, which slid every pole out of the band (NiO t2g, 14 poles: cost
5.8e-6 before the polish, 4.0e-4 after).
"""

import numpy as np
import pytest

from rspt2spectra import bath_optimizer as bo
from rspt2spectra.bath_optimizer import get_hyb
from rspt2spectra.hyb_fit import fit_block
from rspt2spectra.symmetries import trivial_symmetry

W = np.linspace(-2.5, 2.5, 1001)
DELTA = 0.02
Z = W + 1j * DELTA
SYM = trivial_symmetry(1)
BAND = (-0.9, -0.2)


def _band():
    """A broad, smooth band on BAND: many dense poles with a semicircular weight."""
    eb = np.linspace(*BAND, 300)
    centre, half = np.mean(BAND), 0.5 * (BAND[1] - BAND[0])
    weight = np.sqrt(np.clip(1 - ((eb - centre) / half) ** 2, 0, None))
    v = np.sqrt(0.03 * weight / weight.sum()).reshape(-1, 1)
    return get_hyb(Z, eb, v)


@pytest.fixture(scope="module")
def setup():
    hyb = _band()
    z, weight_array, W_mn = bo._varpro_setup(W, DELTA, np.ones_like, 3)
    fg = bo._gap_cost_and_grad(bo._varpro_cost_and_full_grad, z, hyb, weight_array, W_mn, SYM)
    return hyb, z, weight_array, W_mn, fg


def _finish(setup, eb):
    hyb, z, weight_array, W_mn, fg = setup
    gap_bounds = bo._gap_bounds(W[0], W[-1], len(eb), DELTA)
    gaps = np.diff(np.asarray(eb, dtype=float), prepend=0.0)
    return bo._finish_gap_fit(gaps, z, hyb, 0.0, None, weight_array, W_mn, SYM, gap_bounds, DELTA, fg)


def _in_band_seed(n):
    return np.linspace(BAND[0] + 0.05, BAND[1] - 0.05, n)


def test_pin_into_window_moves_only_the_strays():
    eb = np.array([-1.0, -0.5, 0.0, 3.0, 4.0])
    pinned = bo._gaps_to_eb(bo._pin_into_window(np.diff(eb, prepend=0.0), -2.0, 2.0, 0.1))
    np.testing.assert_allclose(pinned, [-1.0, -0.5, 0.0, 1.9, 2.0])


def test_pin_into_window_keeps_the_separation_on_both_edges():
    eb = np.array([-9.0, -8.0, -1.95, 1.95, 2.5, 7.0])
    pinned = bo._gaps_to_eb(bo._pin_into_window(np.diff(eb, prepend=0.0), -2.0, 2.0, 0.1))
    assert pinned[0] >= -2.0 - 1e-12 and pinned[-1] <= 2.0 + 1e-12
    assert np.all(np.diff(pinned) >= 0.1 - 1e-12)
    # The three low poles are below their floors and stack up at the lower edge; 1.95 must
    # leave room for the two poles above it.
    np.testing.assert_allclose(pinned, [-2.0, -1.9, -1.8, 1.8, 1.9, 2.0])


def test_a_pole_past_the_window_does_not_drag_the_others_out_of_the_band(setup):
    n = 10
    reference = _finish(setup, _in_band_seed(n))
    # The same poles, with the top one thrown far past the window as the local minimizer can.
    stray = np.append(_in_band_seed(n - 1), 6.0)
    v, eb, _, cost = _finish(setup, stray)
    assert eb.max() <= W[-1] + 1e-9
    in_band = (eb >= BAND[0] - 0.1) & (eb <= BAND[1] + 0.1)
    assert np.sum(in_band) >= n - 1, eb
    # No pole without residue survives, and the fit is about as good as a clean start.
    assert bo._dead_poles(v).size == 0
    assert cost <= 1.5 * reference[3]


def test_a_pole_with_no_residue_is_reseated_into_the_band(setup):
    n = 8
    # One pole far from the band but inside the window: it gets ~zero residue.
    seed = np.append(_in_band_seed(n - 1), 1.5)
    hyb, z, weight_array, W_mn, _ = setup
    held = bo._gap_slsqp_polish(
        np.diff(seed, prepend=0.0),
        z,
        hyb,
        0.0,
        None,
        weight_array,
        W_mn,
        SYM,
        bo._gap_bounds(W[0], W[-1], n, DELTA),
        fixed_energies=True,
    )
    assert bo._dead_poles(held[0]).size == 1
    v, eb, _, cost = _finish(setup, seed)
    assert bo._dead_poles(v).size == 0
    assert eb.max() < BAND[1] + 0.1
    assert cost < held[3]


def test_the_global_search_returns_live_in_window_poles_for_a_broad_band(setup):
    hyb = setup[0]
    for n in (12, 16):
        eb, v, _ = fit_block(hyb, W, DELTA, n, 0.0, SYM, None, False, np.ones_like)
        assert len(eb) == n
        assert eb.min() >= W[0] and eb.max() <= W[-1]
        assert bo._dead_poles(v).size == 0, eb


def test_a_quench_past_the_window_is_pinned_back_and_requenched(setup):
    # A quench whose top pole leaves the window has a ~zero residue there; counted as a failure it
    # cost a crowded block most of its starts.  _quench pins it back and quenches again.
    _, _, _, _, fg = setup
    n = 12
    gap_bounds = bo._gap_bounds(W[0], W[-1], n, DELTA)
    x0 = bo._eb_to_gaps(np.linspace(1.6, 2.45, n), DELTA)  # all poles far above the band
    in_window, cost, x = bo._quench(fg, x0, gap_bounds, W[0], W[-1], DELTA)
    assert in_window and np.sum(x) <= W[-1] + 1e-9
    assert np.isfinite(cost) and cost < fg(x0)[0]


def test_the_best_quench_prefers_the_window_then_the_cost():
    inside_dear, inside_cheap, outside = (True, 2.0, "a"), (True, 1.0, "b"), (False, 0.5, "c")
    assert bo._best_quench([inside_dear, outside, inside_cheap]) is inside_cheap
    assert bo._best_quench([outside, (False, 0.7, "d")])[2] == "c"


def test_a_pole_past_a_window_cut_does_not_drag_the_fit_to_the_far_edge():
    # One pole at +0.4 seen through a window cut at E_F (wrapper multishell test, Dec 2026): every
    # quench runs off to the pole, and so does the re-quench after pinning.  Ranked by their cost with
    # a pole past the window, the starts picked a set that polished to two poles at the far edge
    # (relative error 0.29); priced as pinned, the fit keeps the pole at the cut (0.21, as one pole).
    w = np.linspace(-3, 3, 200)
    hyb = (0.16 / (w + 0.05j - 0.4))[:, None, None]
    cut = w <= 0

    def rel_error(n):
        eb, v, C = fit_block(hyb[cut], w[cut], 0.05, n, 0.01, SYM, None, False, np.ones_like)
        model = bo.get_hyb_2(w[cut] + 0.05j, eb[None], v[None], C=C)[0]
        return np.sum(np.abs(hyb[cut] - model) ** 2) / np.sum(np.abs(hyb[cut]) ** 2)

    assert rel_error(2) <= rel_error(1) * (1 + 1e-3)
