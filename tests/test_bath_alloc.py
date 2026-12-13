"""``bath_alloc measured``: the pool goes where it lowers the relative fit error most.

Sharing the pool by hybridization weight starved NiO's t2g block (broad and weak, 7 levels
against eg's 15): the number of poles a band needs is set by its width over the broadening.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import rspt2spectra.hyb_fit as hf
from rspt2spectra.bath_optimizer import get_hyb
from rspt2spectra.fit_options import FitOptions, parse_fit_tokens
from rspt2spectra.h0 import bath_fit_fingerprint
from rspt2spectra.hyb_fit import _split_pool, allocation_error_curve, get_state_per_inequivalent_block
from rspt2spectra.symmetries import trivial_symmetry

W = np.linspace(-2.5, 2.5, 1001)
DELTA = 0.02
Z = W + 1j * DELTA


def _band(lo, hi, weight):
    """-Im of a smooth semicircular band of total weight ``weight`` on [lo, hi]."""
    eb = np.linspace(lo, hi, 300)
    shape = np.sqrt(np.clip(1 - ((eb - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2, 0, None))
    return get_hyb(Z, eb, np.sqrt(weight * shape / shape.sum()).reshape(-1, 1))[:, 0, 0]


def _two_families(narrow_heavy, wide_light):
    """Orbitals 0-1: a narrow, heavy band (eg-like); orbitals 2-4: a wide, light one (t2g-like)."""
    hyb = np.zeros((len(W), 5, 5), complex)
    for o in (0, 1):
        hyb[:, o, o] = narrow_heavy
    for o in (2, 3, 4):
        hyb[:, o, o] = wide_light
    blocks = [[o] for o in range(5)]
    identical = [[0, 1], [], [2, 3, 4], [], []]
    empty = [[] for _ in blocks]
    structure = SimpleNamespace(
        blocks=blocks,
        identical_blocks=identical,
        transposed_blocks=empty,
        particle_hole_blocks=empty,
        particle_hole_transposed_blocks=empty,
        inequivalent_blocks=[0, 2],
    )
    return structure, hyb


@pytest.fixture(scope="module")
def nio_like():
    return _two_families(_band(-0.6, -0.15, 0.08), _band(-0.9, -0.2, 0.03))


def _split(nio_like, **kwargs):
    structure, hyb = nio_like
    return get_state_per_inequivalent_block(structure, 8, hyb, W, np.ones_like, DELTA, **kwargs)


def test_the_broad_weak_block_gets_more_levels_than_the_weight_split_gives(nio_like):
    by_weight = _split(nio_like)
    report = {}
    measured = _split(nio_like, mode="measured", report=report)
    assert by_weight[0] > by_weight[1], "the weight split favours the heavy block"
    assert measured[1] > by_weight[1]
    assert 2 * measured[0] + 3 * measured[1] <= 8 * 5, "the pool is not exceeded"
    assert report["mode"] == "measured" and set(report["blocks"]) == {0, 1}


def test_weight_mode_is_the_default_of_the_low_level_split(nio_like):
    np.testing.assert_array_equal(_split(nio_like), _split(nio_like, mode="weight"))


def test_a_near_optimal_previous_split_is_kept_and_a_poor_one_is_not(nio_like):
    best = _split(nio_like, mode="measured")
    near = [best[0] + 1, best[1] - 1] if best[1] > 1 else [best[0] - 1, best[1] + 1]
    report = {}
    kept = _split(nio_like, mode="measured", previous=near, keep_tol=0.5, report=report)
    np.testing.assert_array_equal(kept, near)
    assert report["kept previous"]
    poor = _split(nio_like, mode="measured", previous=[19, 1], keep_tol=0.05)
    np.testing.assert_array_equal(poor, best)


def test_a_single_hybridizing_block_has_nothing_to_split():
    structure, hyb = _two_families(_band(-0.6, -0.15, 0.08), np.zeros(len(W), complex))
    report = {}
    measured = get_state_per_inequivalent_block(
        structure, 8, hyb, W, np.ones_like, DELTA, mode="measured", report=report
    )
    # The pool counts the hybridizing orbitals only: 8 levels of the two-orbital family.
    np.testing.assert_array_equal(measured, [8, 0])
    assert report == {}, "no proxy fits are run"


def test_the_error_curve_is_relative_and_does_not_increase():
    hyb = _band(-0.9, -0.2, 0.03)[:, None, None]
    curve = allocation_error_curve(hyb, W, np.ones_like, DELTA, trivial_symmetry(1), 12)
    assert curve.shape == (12,)
    assert np.all(np.diff(curve) <= 0)
    assert 0 < curve[-1] < curve[0] <= 1
    # Scaling the hybridization leaves the relative error alone.
    scaled = allocation_error_curve(4 * hyb, W, np.ones_like, DELTA, trivial_symmetry(1), 12)
    np.testing.assert_allclose(scaled, curve, rtol=1e-3, atol=1e-6)


def test_split_pool_is_the_exact_optimum():
    rng = np.random.default_rng(3)
    curves = [np.minimum.accumulate(rng.uniform(0, 1, 9)), np.minimum.accumulate(rng.uniform(0, 1, 7))]
    curves[0][3:] *= 0.1  # a drop after a flat stretch: a greedy split misses it
    orbitals, pool = [3, 2], 24
    levels = _split_pool(curves, orbitals, pool)
    best = min(
        (orbitals[0] * curves[0][a - 1] + orbitals[1] * curves[1][b - 1], (a, b))
        for a, b in itertools.product(range(1, 10), range(1, 8))
        if orbitals[0] * a + orbitals[1] * b <= pool
    )
    np.testing.assert_array_equal(levels, best[1])
    assert _split_pool(curves, orbitals, 4) is None, "the pool cannot give both their floor"


def test_bath_alloc_is_a_fit_option_and_part_of_the_fingerprint():
    assert FitOptions().bath_alloc == "measured"
    options, unused = parse_fit_tokens(["linked_chain", "bath_alloc", "weight", "fit_unocc"])
    assert options.bath_alloc == "weight" and unused == []
    with pytest.raises(ValueError, match="bath_alloc"):
        parse_fit_tokens(["bath_alloc", "even"])
    basis = SimpleNamespace(fingerprint="basis")
    assert bath_fit_fingerprint(basis, W, DELTA, 10, FitOptions()) != bath_fit_fingerprint(basis, W, DELTA, 10, options)


def test_alloc_tol_is_a_fit_option_with_a_wide_default():
    assert FitOptions().alloc_tol == 0.25
    options, unused = parse_fit_tokens(["alloc_tol", "0.4", "warm_tol", "0.05"])
    assert options.alloc_tol == 0.4 and options.warm_tol == 0.05 and unused == []
    with pytest.raises(ValueError, match="alloc_tol"):
        FitOptions(alloc_tol=1.5)
    # Hysteresis, like warm_tol: a stored fit is not refitted because it changed.
    basis = SimpleNamespace(fingerprint="basis")
    assert bath_fit_fingerprint(basis, W, DELTA, 10, FitOptions()) == bath_fit_fingerprint(basis, W, DELTA, 10, options)


def test_the_split_keeps_the_previous_counts_by_alloc_tol_not_warm_tol(nio_like, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(hf, "get_state_per_inequivalent_block", spy)
    structure, hyb = nio_like
    guess = [np.linspace(-0.5, -0.2, 6), np.linspace(-0.8, -0.3, 10)]  # one per inequivalent block
    with pytest.raises(Stop):
        hf.fit_hyb(
            W, DELTA, hyb, 8, structure, 0.01, verbose=False, ebs_guess=guess, warm_accept_tol=0.05, alloc_tol=0.3
        )
    assert seen["keep_tol"] == 0.3
    assert list(seen["previous"]) == [6, 10]


def test_a_noisy_near_tie_keeps_the_previous_split_at_the_default_margin(nio_like):
    best = [int(n) for n in _split(nio_like, mode="measured")]
    # One level moved from one family to the other (2 and 3 orbitals, pool 8 * 5 = 40).  The measured
    # error is flat near its optimum, so this neighbour is within the default margin and is kept.
    near = [best[0] - 1, best[1] + 1] if 2 * (best[0] - 1) + 3 * (best[1] + 1) <= 40 else [best[0] + 1, best[1] - 1]
    report = {}
    kept = _split(nio_like, mode="measured", previous=near, keep_tol=FitOptions().alloc_tol, report=report)
    assert report["kept previous"]
    assert [int(n) for n in kept] == near
    # About 8 % worse here: the old coupling to warm_tol 0.05 would have changed it (a cold fit).
    _split(nio_like, mode="measured", previous=near, keep_tol=0.05, report=report)
    assert not report["kept previous"]
