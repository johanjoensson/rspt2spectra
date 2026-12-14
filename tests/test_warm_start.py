"""Tests for warm-starting a hybridization fit from a previous bath."""

import numpy as np
import pytest

from rspt2spectra import hyb_fit
from rspt2spectra.bath_optimizer import get_hyb
from rspt2spectra.block_structure import build_block_structure
from rspt2spectra.hyb_fit import _may_move, _warm_choice, fit_block, fit_hyb
from rspt2spectra.symmetries import trivial_symmetry

W = np.linspace(-5, 5, 351)
DELTA = 0.1
Z = W + 1j * DELTA
SYM = trivial_symmetry(1)


def _three_peaks(s):
    """Three peaks fitted by two bath states: which pair to merge is a near tie.

    ``s`` shifts weight from the peak nearest E_F to the outermost one. Around
    s = 1.0 the two-state global minimum flips from ``[-1.20, -0.40]`` to
    ``[-2.00, -1.20]`` while the two costs agree to ~0.1% -- a near-degenerate pair
    of basins like the ones that make a cold refit jump between DMFT iterations.
    """
    eb = np.array([-2.0, -1.2, -0.4])
    v = np.array([0.7 * s, 0.7, 0.7 / s]).reshape(-1, 1)
    return get_hyb(Z, eb, v)


def _fit(s, bath_guess=None, **kwargs):
    info = {}
    eb, _, _ = fit_block(
        _three_peaks(s),
        W,
        DELTA,
        2,
        gamma=0.0,
        sym=SYM,
        comm=None,
        verbose=False,
        weight_fun=np.ones_like,
        bath_guess=bath_guess,
        warm_start_info=info,
        **kwargs,
    )
    return eb, info


@pytest.fixture(scope="module")
def previous():
    eb, info = _fit(0.998)
    assert info["status"] == "cold"
    return eb


def test_cold_refit_jumps_basin_across_a_near_tie(previous):
    # The failure mode the warm start exists for: a tiny change of the hybridization
    # sends a cold fit to a different, almost equally good bath.
    eb, _ = _fit(1.002)
    assert np.max(np.abs(np.sort(eb) - np.sort(previous))) > 0.5


def test_warm_refit_holds_the_energies_across_a_near_tie(previous):
    eb, info = _fit(1.002, bath_guess=previous)
    assert info["status"] == "held"
    # Held: the energies are exactly the previous ones, only the hoppings were re-solved.
    np.testing.assert_allclose(np.sort(eb), np.sort(previous), atol=1e-12)
    # Neither alternative won its margin.
    assert info["cost refined"] >= (1 - 0.05) * info["cost held"]
    assert info["cost global"] >= (1 - 0.05) * info["cost refined"]


def test_a_clearly_better_minimum_replaces_the_warm_fit(previous):
    cold, _ = _fit(1.3)
    eb, info = _fit(1.3, bath_guess=previous)
    assert info["status"] == "replaced"
    assert info["cost global"] < 0.95 * info["cost refined"]
    np.testing.assert_allclose(np.sort(eb), np.sort(cold), atol=1e-6)


@pytest.mark.parametrize(("tol", "s", "status"), [(0.0, 1.002, ("refined", "replaced")), (1.0, 1.3, ("held",))])
def test_the_margin_decides(previous, tol, s, status):
    # tol=0: any strictly cheaper candidate wins. tol=1: the previous energies are always held.
    eb, info = _fit(s, bath_guess=previous, warm_accept_tol=tol)
    assert info["status"] in status
    if tol == 1.0:
        np.testing.assert_allclose(np.sort(eb), np.sort(previous), atol=1e-12)


def test_a_margin_of_one_holds_without_the_other_fits(previous, monkeypatch):
    # warm_tol 1 (the solver line's freeze_bath_energies): held, and neither the refinement nor the
    # global search runs.
    def refuse(*args, **kwargs):
        raise AssertionError("a margin of 1 must not search")

    monkeypatch.setattr(hyb_fit, "get_v_and_eb_varpro_local", refuse)
    monkeypatch.setattr(hyb_fit, "get_v_and_eb_varpro_multistart", refuse)
    eb, info = _fit(1.3, bath_guess=previous, warm_accept_tol=1.0)
    assert info["status"] == "held" and "cost global" not in info
    np.testing.assert_allclose(np.sort(eb), np.sort(previous), atol=1e-12)


def test_a_global_check_searches_without_the_warm_seed(previous, monkeypatch):
    # The warm seed is the cheapest start, and its quench is the refinement itself: a global check
    # has to search the rest of the population.  A plain warm search keeps it.
    populations = []
    real = hyb_fit.get_v_and_eb_varpro_multistart

    def recording(w, delta, hyb, population, *args, **kwargs):
        populations.append(np.array(population))
        return real(w, delta, hyb, population, *args, **kwargs)

    monkeypatch.setattr(hyb_fit, "get_v_and_eb_varpro_multistart", recording)
    warm = np.sort(previous)

    def has_warm_seed(population):
        return any(np.allclose(row, warm) for row in population)

    _fit(1.002, bath_guess=previous, warm_accept_tol=0.0)
    assert has_warm_seed(populations[-1])
    _fit(1.002, bath_guess=previous, warm_accept_tol=0.0, global_check=True)
    assert not has_warm_seed(populations[-1])


def _shifted_peaks(shift):
    """Three equal peaks moved rigidly by ``shift``: what a moving chemical potential does to Delta."""
    return get_hyb(Z, np.array([-2.0, -1.2, -0.4]) + shift, np.full((3, 1), 0.7))


@pytest.mark.parametrize(("tol", "status"), [(0.25, ("held",)), (0.0, ("refined", "replaced"))])
def test_the_energies_follow_the_hybridization_only_past_the_margin(tol, status):
    # A small rigid shift of Delta: within a wide margin the held energies are kept (the bath
    # stays put while Delta settles); with no margin the refinement wins and moves with the shift.
    shift = 0.02
    fit_kwargs = dict(gamma=0.0, sym=SYM, comm=None, verbose=False, weight_fun=np.ones_like)
    before, _, _ = fit_block(_shifted_peaks(0.0), W, DELTA, 2, **fit_kwargs)
    info = {}
    after, _, _ = fit_block(
        _shifted_peaks(shift),
        W,
        DELTA,
        2,
        bath_guess=before,
        warm_accept_tol=tol,
        warm_start_info=info,
        **fit_kwargs,
    )
    assert info["status"] in status
    # With no margin the global fit may edge out the refinement by rounding; both sit on the shift.
    expected = np.sort(before) + (0.0 if info["status"] == "held" else shift)
    np.testing.assert_allclose(np.sort(after), expected, atol=1e-4)


def _candidate(cost):
    return (np.array([cost]), None, None, cost, cost)


@pytest.mark.parametrize(
    ("held", "refined", "global_", "status"),
    [
        (1.00, 0.97, 0.95, "held"),  # neither wins 5 %
        (1.00, 0.90, 0.88, "refined"),  # refined wins against held; global not against refined
        (1.00, 0.97, 0.90, "replaced"),  # global wins against refined, though refined lost to held
        (1.00, 0.90, 0.80, "replaced"),
    ],
)
def test_the_held_first_rule(held, refined, global_, status):
    got, choice = _warm_choice(_candidate(held), _candidate(refined), _candidate(global_), 0.05)
    assert got == status
    assert choice[3] == {"held": held, "refined": refined, "replaced": global_}[status]


def test_a_guess_with_another_state_count_only_seeds_the_global_fit(previous):
    cold, _ = _fit(1.002)
    eb, info = _fit(1.002, bath_guess=previous[:1])
    assert info["status"] == "state count changed"
    assert "cost warm" not in info
    np.testing.assert_allclose(np.sort(eb), np.sort(cold), atol=1e-6)


def test_fit_hyb_reports_one_outcome_per_inequivalent_block(previous):
    hyb = _three_peaks(1.002)
    bs = build_block_structure(hyb, mat=np.zeros(hyb.shape[1:]), tol=1e-6, w=W)
    info = []
    ebs, _, _ = fit_hyb(
        W,
        DELTA,
        hyb,
        2,
        bs,
        gamma=0.0,
        verbose=False,
        ebs_guess=[previous],
        warm_start_info=info,
    )
    assert len(info) == len(bs.inequivalent_blocks) == 1
    assert info[0]["status"] == "held"
    np.testing.assert_allclose(np.sort(ebs[0]), np.sort(previous), atol=1e-12)


# --- may the energies move at all: the hybridization's own motion against the refinement's kick -------


def _full_fit(s, **kwargs):
    eb, v, C = fit_block(
        _three_peaks(s), W, DELTA, 2, gamma=0.0, sym=SYM, comm=None, verbose=False, weight_fun=np.ones_like, **kwargs
    )
    return eb, v, C


@pytest.fixture(scope="module")
def previous_fit():
    return _full_fit(0.998)


def _refuse_global(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the energies may not move: no global search")

    monkeypatch.setattr(hyb_fit, "get_v_and_eb_varpro_multistart", refuse)


def test_a_hybridization_that_did_not_move_holds_even_past_the_margin(previous_fit, monkeypatch):
    # s = 1.3 changes the peaks a lot, but the stored fit *is* this hybridization's held fit: no motion.
    eb_prev, _, _ = previous_fit
    held_now = _full_fit(1.3, bath_guess=eb_prev, warm_accept_tol=1.0)
    _refuse_global(monkeypatch)
    eb, info = _fit(1.3, bath_guess=eb_prev, previous_model=held_now)
    assert info["status"] == "held" and info["motion"] < 1e-8 and info["inject"] > 0
    np.testing.assert_allclose(np.sort(eb), np.sort(eb_prev), atol=1e-12)


def test_a_hybridization_that_moved_lets_the_energies_follow(previous_fit):
    # The stored fit is of s = 0.998; the hybridization is now s = 1.3: it moved by itself.
    eb_prev, _, _ = previous_fit
    _, info = _fit(1.3, bath_guess=eb_prev, previous_model=previous_fit)
    assert info["gate"] == "open" and 3.0 * info["motion"] >= info["inject"]
    assert info["status"] in ("refined", "replaced")


def test_a_closed_gate_holds_whatever_moved(previous_fit, monkeypatch):
    eb_prev, _, _ = previous_fit
    _refuse_global(monkeypatch)
    eb, info = _fit(1.3, bath_guess=eb_prev, previous_model=previous_fit, move_gate=False)
    assert info["status"] == "held" and info["gate"] == "closed"
    np.testing.assert_allclose(np.sort(eb), np.sort(eb_prev), atol=1e-12)


def test_the_move_rule_is_the_ratio():
    w = np.linspace(-1, 1, 101)
    hyb = get_hyb(w + 1j * DELTA, np.array([-0.5, 0.5]), np.full((2, 1), 0.5))

    def fit(e):
        return (np.full((2, 1, 1), 0.5), np.array(e), np.zeros((1, 1)), 0.0)

    held, refined = fit([-0.5, 0.5]), fit([-0.45, 0.5])
    # previous == held: no motion, no move.  previous == refined: motion == inject, a move.
    at_held = (np.array([-0.5, 0.5]), np.full((2, 1, 1), 0.5), np.zeros((1, 1)))
    at_refined = (np.array([-0.45, 0.5]), np.full((2, 1, 1), 0.5), np.zeros((1, 1)))
    moves, m = _may_move(w, DELTA, hyb, np.ones_like, held, refined, at_held, True)
    assert not moves and m["motion"] == 0.0
    moves, m = _may_move(w, DELTA, hyb, np.ones_like, held, refined, at_refined, True)
    assert moves and np.isclose(m["motion"], m["inject"])
    moves, _ = _may_move(w, DELTA, hyb, np.ones_like, held, refined, None, False)
    assert not moves


def test_the_allocation_curve_survives_counts_the_window_cannot_hold():
    # A window of 0.1 at a separation of 0.02 holds at most 6 poles: the curve must not break past that
    # (a cold start on a narrow, occupied-only window at eim 0.02 crashed here, NiO Dec 2026).
    w = np.linspace(-0.1, 0.0, 201)
    hyb = get_hyb(w + 1j * 0.02, np.array([-0.07, -0.03]), np.full((2, 1), 0.3))
    curve = hyb_fit.allocation_error_curve(hyb, w, np.ones_like, 0.02, SYM, 12)
    assert curve.shape == (12,) and np.all(np.isfinite(curve))
    assert np.all(np.diff(curve) <= 0)


# --- a hold on a new DFT potential is still checked against a full global search ---------------------


def _unocc_peak():
    """A weak peak below E_F and a strong one above it, for a single bath state: the held state below
    E_F is a local minimum, the global one sits above E_F."""
    return get_hyb(Z, np.array([-1.0, 2.0]), np.array([[0.4], [1.0]]))


def _one_state(hyb, bath_guess, **kwargs):
    info = {}
    eb, _, _ = fit_block(
        hyb,
        W,
        DELTA,
        1,
        gamma=0.0,
        sym=SYM,
        comm=None,
        verbose=False,
        weight_fun=np.ones_like,
        bath_guess=bath_guess,
        warm_start_info=info,
        **kwargs,
    )
    return eb, info


def test_a_held_fit_misses_a_basin_above_the_fermi_level_unless_checked():
    eb, info = _one_state(_unocc_peak(), np.array([-1.0]), move_gate=False)
    assert info["status"] == "held" and np.all(eb < 0) and "cost global" not in info


def test_the_global_check_finds_the_basin_above_the_fermi_level():
    eb, info = _one_state(_unocc_peak(), np.array([-1.0]), move_gate=False, global_check=True)
    assert info["status"] == "replaced" and np.any(eb > 0)
    assert info["cost global"] < 0.95 * info["cost refined"]


def test_the_global_check_keeps_a_hold_that_is_already_the_best_basin():
    hyb = get_hyb(Z, np.array([-1.0]), np.array([[0.7]]))
    eb, info = _one_state(hyb, np.array([-1.0]), move_gate=False, global_check=True)
    assert info["status"] == "held" and np.isfinite(info["cost global"])
    np.testing.assert_allclose(eb, [-1.0], atol=1e-12)


def test_the_global_check_never_lets_the_refined_basin_through():
    # A global fit that only reaches the refined fit (or less than the margin below it) keeps held.
    held = (np.full((2, 1, 1), 0.5), np.array([-0.5, 0.5]), np.zeros((1, 1)), 1.0)
    refined = (np.full((2, 1, 1), 0.5), np.array([-0.45, 0.5]), np.zeros((1, 1)), 0.5)
    near = (np.full((2, 1, 1), 0.5), np.array([-0.44, 0.5]), np.zeros((1, 1)), 0.49)
    far = (np.full((2, 1, 1), 0.5), np.array([1.5, 2.5]), np.zeros((1, 1)), 0.2)
    assert hyb_fit._held_choice(held, refined, near, 0.05)[0] == "held"
    status, choice = hyb_fit._held_choice(held, refined, far, 0.05)
    assert status == "replaced" and choice[3] == 0.2


def test_a_margin_of_one_holds_without_a_global_check(monkeypatch):
    _refuse_global(monkeypatch)
    eb, info = _one_state(_unocc_peak(), np.array([-1.0]), global_check=True, warm_accept_tol=1.0)
    assert info["status"] == "held" and "cost global" not in info
    np.testing.assert_allclose(eb, [-1.0], atol=1e-12)
