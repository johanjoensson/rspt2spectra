"""
Fit a discrete bath to a real-frequency hybridization function.

`fit_hyb` distributes a pool of bath states over the inequivalent blocks of
the hybridization function and fits each block with `fit_block`: bath-energy
guesses are seeded from the peaks of the hybridization spectrum, then
optimized with the VARPRO basin-hopping search in
:mod:`rspt2spectra.bath_optimizer`. When an MPI communicator is passed, each
rank fits from its own seeds and the lowest-cost fit is kept.
"""

import functools
from dataclasses import replace

try:
    from mpi4py import MPI
except (
    ImportError,
    RuntimeError,
):  # pragma: no cover - MPI is optional; serial fits work without it
    MPI = None
import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.signal import find_peaks, peak_widths

from .bath_optimizer import (
    SEARCH_TOL,
    _eb_to_gaps,
    _gap_bounds,
    _gap_cost_and_grad,
    _gaps_to_eb,
    _local_minimizer_kwargs,
    _max_bath_states,
    _pin_into_window,
    _varpro_cost_and_full_grad,
    _varpro_setup,
    _zero_model_cost,
    free_window,
    get_hyb_2,
    get_v_and_eb_varpro_basin_hopping,
    get_v_and_eb_varpro_held,
    get_v_and_eb_varpro_local,
    max_bath_states,
)
from .fit_options import DEFAULT_ALLOC_TOL, DEFAULT_HYB_TOL
from .symmetries import (
    DEFAULT_SYMMETRY_TOL,
    describe,
    detect_block_symmetry,
    trivial_symmetry,
)

# Default warm-start hysteresis for `fit_block`: the previous bath energies are held (hoppings
# re-solved) unless a local refinement is this much (relatively) cheaper, and the global minimum
# replaces the bath only if it is this much cheaper than the refinement.
DEFAULT_WARM_ACCEPT_TOL = 0.05

_LINE_WIDTH = 72

PARTICLE_HOLE_WINDOW_FRACTION = 1.0 / 3.0
"""Smallest share of the fit window that must be symmetric about the Fermi level.

Enforcing particle-hole symmetry confines the bath to that symmetric part, so a
strongly lopsided window would trade a much worse fit for the symmetry.  One
third admits the ordinary ``--fit-unocc`` case (an RSPt mesh such as
``[-6, 3]``) while rejecting windows that barely cross the Fermi level.
"""


def _rule(title="", char="="):
    """Return a horizontal rule, optionally with a centered title."""
    if not title:
        return char * _LINE_WIDTH
    label = f" {title} "
    pad = max(_LINE_WIDTH - len(label), 2)
    left = pad // 2
    return char * left + label + char * (pad - left)


def _fmt_floats(values, fmt="{: .3f}"):
    """Format a sequence of numbers as a compact, comma-separated string."""
    values = np.real(np.atleast_1d(np.asarray(values, dtype=complex)))
    if values.size == 0:
        return "(none)"
    return ", ".join(fmt.format(v) for v in values)


def _print_block_structure(block_structure):
    """Print a compact table of the block partition and equivalences."""
    rows = [
        ("Blocks", block_structure.blocks),
        ("Inequivalent", block_structure.inequivalent_blocks),
        ("Identical", block_structure.identical_blocks),
        ("Transposed", block_structure.transposed_blocks),
        ("Particle-hole", block_structure.particle_hole_blocks),
        ("Particle-hole + transposed", block_structure.particle_hole_transposed_blocks),
    ]
    width = max(len(label) for label, _ in rows)
    print("Block structure")
    for label, value in rows:
        print(f"  {label:<{width}} : {value}")


def _print_symmetries(block_structure, syms):
    """Print the symmetry detected for each inequivalent block."""
    print("Detected symmetries")
    width = max(len(str(block_structure.blocks[ib])) for ib in block_structure.inequivalent_blocks)
    for sym, block_i in zip(syms, block_structure.inequivalent_blocks, strict=True):
        print(f"  {block_structure.blocks[block_i]!s:<{width}} : {describe(sym)}")


def _print_allocation(block_structure, report):
    """Print the ``bath_alloc measured`` split: each block's relative error at and around its count."""
    if report.get("mode") != "measured":
        return
    kept = " (kept the previous split)" if report["kept previous"] else ""
    print(f"Bath allocation (measured, pool {report['pool']} bath orbitals){kept}")
    print("  relative fit error estimate at n-1 / n / n+1 pole levels")
    for i, (n, curve) in report["blocks"].items():
        cells = []
        for m in (n - 1, n, n + 1):
            cells.append(f"{curve[m - 1]:.4f}" if 1 <= m <= len(curve) else "   -  ")
        orbitals = block_structure.blocks[block_structure.inequivalent_blocks[i]]
        print(f"  {orbitals!s:<12} n = {n:>3}  :  {' / '.join(cells)}")


def _print_peaks(positions, left, right, scores):
    """Print the detected hybridization peaks and their seeding scores."""
    if len(positions) == 0:
        print("Peaks: none found (falling back to uniform guesses)")
        return
    print(f"Peaks ({len(positions)})")
    print(f"  {'position':>9}  {'interval':>18}  {'score':>6}")
    for p, l, r, s in zip(positions, left, right, scores):
        print(f"  {p:>9.3f}  [{l:>7.3f}, {r:>7.3f}]  {s:>6.3f}")


def v_opt(a, b, _):
    """MPI reduction: pick the lower-cost of two (eb, v, C, cost) fits."""
    return a if abs(a[-1]) <= abs(b[-1]) else b


@functools.cache
def _get_v_opt_op():
    """Create the lowest-cost-fit MPI reduction op once and reuse it."""
    return MPI.Op.Create(v_opt, commute=True)


#: A block whose hybridization weight is below this fraction of the strongest block's counts as not
#: hybridizing: it neither gets bath states nor enlarges the pool.  This keeps a core shell (2p next to
#: 3d) from drawing states away from the valence shell.  ``0`` restores "any positive weight counts".
#: The fit takes it from :attr:`FitOptions.hyb_tol`; this is its default.
HYB_WEIGHT_REL_TOL = DEFAULT_HYB_TOL


def hybridization_weight(hyb, w, weight_fun=np.ones_like):
    """Return the weight of a hybridization function: ``integral of -Im tr hyb(w) * weight_fun(w) dw``.

    ``hyb`` has the frequency first.  This is what the bath-state allocation compares between
    blocks, so a caller deciding which orbitals hybridize should measure with it, on the fit
    window, too.
    """
    trace = np.einsum("wii->w", hyb)
    return float(sp.integrate.simpson(-np.imag(trace) * weight_fun(w), x=w))


def fit_hyb(
    w,
    delta,
    hyb,
    bath_states_per_orbital,
    block_structure,
    gamma,
    x_lim=None,
    verbose=True,
    comm=None,
    weight_fun=np.ones_like,
    ebs_guess=None,
    regularization=None,
    optimize_bath_energies=True,
    enforce_symmetry=True,
    symmetry_tol=DEFAULT_SYMMETRY_TOL,
    warm_accept_tol=DEFAULT_WARM_ACCEPT_TOL,
    warm_start_info=None,
    hyb_weight_rel_tol=HYB_WEIGHT_REL_TOL,
    bath_alloc="measured",
    alloc_tol=DEFAULT_ALLOC_TOL,
    previous_models=None,
    move_gates=None,
    global_checks=None,
):
    """Fit bath energies and hoppings to the hybridization function.

    Parameters
    ----------
    w : (M,) np.ndarray
        Real frequency mesh.
    delta : float
        All quantities are evaluated ``i*delta`` above the real axis.
    hyb : (M, n_orb, n_orb) np.ndarray
        Hybridization function, in the (block-diagonalized) fitting basis.
    bath_states_per_orbital : int
        Average number of bath orbitals per impurity orbital; distributed over the blocks
        by `get_state_per_inequivalent_block`.
    block_structure : BlockStructure
        Block partition of the hybridization function.
    gamma : float
        Regularization strength for the hopping parameters.
    x_lim : tuple of float, optional
        ``(w_min, w_max)``; fit only frequencies inside this window.
    verbose : bool, default True
        Print fit progress and results.
    comm : MPI communicator, optional
        When given, each rank fits from different seeds and the lowest-cost
        fit is kept on all ranks.
    weight_fun : callable, default ``np.ones_like``
        Energy-dependent fit weight, ``weight_fun(w) -> (M,) array``.
    ebs_guess : list of (n_b,) np.ndarray, optional
        Bath-energy seed per inequivalent block (e.g. from a previous fit). Only the
        energies are seeded; the hoppings are always solved for. With
        ``optimize_bath_energies`` on this is a warm start: see ``warm_accept_tol``.
    regularization : {"L1", "L2", "none", None}
        Regularization type for the hopping parameters.
    optimize_bath_energies : bool, default True
        ``False`` freezes the bath energies at ``ebs_guess`` and solves only the
        hoppings (least squares). ``ebs_guess`` is then required.
    enforce_symmetry : bool, default True
        Detect the symmetries of each block and constrain the fitted model to
        satisfy them exactly (see :mod:`rspt2spectra.symmetries`).  ``False``
        fits every block unconstrained.
    symmetry_tol : float
        Relative tolerance for accepting a symmetry; see
        :data:`rspt2spectra.symmetries.DEFAULT_SYMMETRY_TOL`.
    warm_accept_tol : float, default DEFAULT_WARM_ACCEPT_TOL
        Warm-start hysteresis.  The energies of ``ebs_guess`` are held (only the hoppings
        re-solved) unless refining them locally lowers the cost by more than this relative
        margin; the global search replaces the bath only if it beats the refinement by more
        than the margin.  See :func:`fit_block`.
    warm_start_info : list, optional
        When given, one dict per inequivalent block is appended, in block order,
        describing the warm-start outcome (see :func:`fit_block`).
    hyb_weight_rel_tol : float
        Blocks weaker than this fraction of the strongest do not hybridize (see :data:`HYB_WEIGHT_REL_TOL`).
    bath_alloc : {"measured", "weight"}
        How the pool of bath states is shared between the blocks (see
        `get_state_per_inequivalent_block`).  Under ``measured`` the pole counts of ``ebs_guess``
        are kept unless another split is better by more than ``alloc_tol``.
    alloc_tol : float, default DEFAULT_ALLOC_TOL
        Relative margin by which a new split must beat the warm-start bath's (see
        :data:`rspt2spectra.fit_options.DEFAULT_ALLOC_TOL`).  Separate from ``warm_accept_tol``: a
        changed count costs the block its warm start, a far larger step than a basin switch.
    previous_models : list of (eb, v, C) or None, optional
        Per inequivalent block, the stored fit ``ebs_guess`` came from (energies translated like
        ``ebs_guess``, hoppings and constant as stored).  With it a block's energies move only if the
        hybridization moved enough by itself (see :func:`fit_block`).
    move_gates : list of bool, optional
        Per inequivalent block, whether the energies may move at all this fit (default: yes).
    global_checks : list of bool, optional
        Per inequivalent block, whether a held fit is still checked against a full global search
        (default: no).  The caller sets it on a new DFT potential; see :func:`fit_block`.

    Returns
    -------
    ebs_star : list of (n_b,) np.ndarray
        Fitted bath energies per inequivalent block.
    vs_star : list of (n_b, n_block, n_block) np.ndarray
        Fitted hopping matrices per inequivalent block.
    Cs_star : list of (n_block, n_block) np.ndarray
        Fitted constant (Hermitian) hybridization offset per block.
    """
    n_blocks = len(block_structure.inequivalent_blocks)
    if bath_states_per_orbital == 0:
        return (
            [np.array([], dtype=float) for _ in range(n_blocks)],
            [
                np.empty(
                    (
                        0,
                        len(block_structure.blocks[ib]),
                        len(block_structure.blocks[ib]),
                    ),
                    dtype=complex,
                )
                for ib in block_structure.inequivalent_blocks
            ],
            [
                np.zeros(
                    (len(block_structure.blocks[ib]), len(block_structure.blocks[ib])),
                    dtype=complex,
                )
                for ib in block_structure.inequivalent_blocks
            ],
        )
    mask = np.logical_and(x_lim[0] <= w, w < x_lim[1]) if x_lim is not None else np.ones(len(w), bool)

    if verbose:
        print(_rule("Hybridization fit"))
        _print_block_structure(block_structure)

    ebs_star = [np.empty((0,), dtype=float) for _ in block_structure.inequivalent_blocks]
    vs_star = [
        np.empty(
            (0, len(block_structure.blocks[ib]), len(block_structure.blocks[ib])),
            dtype=complex,
        )
        for ib in block_structure.inequivalent_blocks
    ]
    Cs_star = [
        np.zeros(
            (len(block_structure.blocks[ib]), len(block_structure.blocks[ib])),
            dtype=complex,
        )
        for ib in block_structure.inequivalent_blocks
    ]
    # Detect symmetries first: the state allocation caps each block at what fits
    # in the window, and a particle-hole symmetric bath is mirrored, so the cap
    # depends on the symmetry.
    syms = _detect_symmetries(
        w,
        hyb,
        mask,
        block_structure,
        delta,
        enforce_symmetry=enforce_symmetry,
        symmetry_tol=symmetry_tol,
        optimize_bath_energies=optimize_bath_energies,
        ebs_guess=ebs_guess,
    )
    # Pole levels of the warm-start bath, counted the way `fit_block` counts its guess.
    previous_levels = None
    if ebs_guess is not None and optimize_bath_energies:
        previous_levels = [len(np.unique(np.asarray(e, dtype=float))) or None for e in ebs_guess]
    # warm_accept_tol 1 holds the bath: keep its pole split too.
    keep_split = 1.0 if previous_levels is not None and warm_accept_tol >= 1 else alloc_tol
    allocation = {}

    def _allocate():
        return get_state_per_inequivalent_block(
            block_structure,
            bath_states_per_orbital,
            hyb[mask, :, :],
            w[mask],
            weight_fun,
            delta,
            syms=syms,
            rel_tol=hyb_weight_rel_tol,
            mode=bath_alloc,
            previous=previous_levels,
            keep_tol=keep_split,
            report=allocation,
        )

    # The measured split runs local fits: do it once and hand every rank the same counts.
    if comm is None:
        states_per_inequivalent_block = _allocate()
    else:
        states_per_inequivalent_block, allocation = comm.bcast(
            (_allocate(), allocation) if comm.rank == 0 else None, root=0
        )
    # An odd state count on a mirrored bath needs one unpaired pole at E_F.
    # `zero_pole` is deliberately not set here: `fit_block` is the only place that
    # knows the final state count, after its own window cap, and deriving it in
    # two places would let them disagree. A frozen bath is the exception -- its
    # pole set comes from the caller, so `_detect_symmetries` settles it there.
    if verbose:
        _print_symmetries(block_structure, syms)
        _print_allocation(block_structure, allocation)

    # Do the fit
    for inequivalent_block_i, block_i in enumerate(block_structure.inequivalent_blocks):
        block_info = {"status": "no bath states"}
        if warm_start_info is not None:
            warm_start_info.append(block_info)
        if states_per_inequivalent_block[inequivalent_block_i] == 0:
            if verbose:
                print()
                print(
                    _rule(
                        f"Orbitals {block_structure.blocks[block_i]}  ·  no bath states "
                        f"(weight below hyb_tol {hyb_weight_rel_tol:g} of the strongest block)",
                        "-",
                    )
                )
            continue
        block = block_structure.blocks[block_i]
        if verbose:
            n_states = states_per_inequivalent_block[inequivalent_block_i]
            print()
            print(_rule(f"Orbitals {block}  ·  {n_states} bath states", "-"))
        idx = np.ix_(range(hyb.shape[0]), block, block)
        block_hyb = hyb[idx]
        sym = syms[inequivalent_block_i]

        bath_guess = None
        if ebs_guess is not None:
            bath_guess = np.unique(np.asarray(ebs_guess[inequivalent_block_i], dtype=float))
            if sym.particle_hole:
                # Only the positive half of a mirrored bath is parametrized; an
                # unpaired pole at E_F is carried by `sym.zero_pole`, not here.
                bath_guess = _positive_half(bath_guess, delta)

        if not optimize_bath_energies and bath_guess is None:
            raise ValueError(
                "fit_hyb(optimize_bath_energies=False) needs ebs_guess for every hybridizing "
                f"block; block {block_i} has none"
            )

        block_eb_star, block_vs_star, block_C_star = fit_block(
            block_hyb[mask, :, :],
            w[mask],
            delta,
            states_per_inequivalent_block[inequivalent_block_i],
            gamma=gamma,
            sym=sym,
            comm=comm,
            verbose=verbose,
            weight_fun=weight_fun,
            bath_guess=bath_guess,
            regularization=regularization,
            use_bounds=True,
            optimize_bath_energies=optimize_bath_energies,
            warm_accept_tol=warm_accept_tol,
            warm_start_info=block_info,
            previous_model=None if previous_models is None else previous_models[inequivalent_block_i],
            move_gate=True if move_gates is None else move_gates[inequivalent_block_i],
            global_check=False if global_checks is None else global_checks[inequivalent_block_i],
        )
        # Remove states with negligible hopping.  On a mirrored bath the two
        # members of a pair are dropped together, so pruning cannot leave behind
        # an asymmetric bath.
        bath_mask = np.linalg.norm(block_vs_star, axis=(1, 2)) > 1e-10
        if sym.particle_hole:
            bath_mask = bath_mask & bath_mask[::-1]
        block_vs_star = block_vs_star[bath_mask]
        block_eb_star = block_eb_star[bath_mask]

        vs_star[inequivalent_block_i] = block_vs_star
        ebs_star[inequivalent_block_i] = block_eb_star
        Cs_star[inequivalent_block_i] = block_C_star
    if verbose:
        print(_rule(), flush=True)

    return ebs_star, vs_star, Cs_star


def _detect_symmetries(
    w,
    hyb,
    mask,
    block_structure,
    delta,
    enforce_symmetry,
    symmetry_tol,
    optimize_bath_energies,
    ebs_guess,
):
    """Detect the symmetry of every inequivalent block.

    Orbital symmetries are measured on the fitted window -- a symmetry only has
    to hold where the model is asked to reproduce the data -- while particle-hole
    symmetry is measured on the full mesh, since it cannot be seen at all on a
    one-sided window.

    Particle-hole symmetry is *enforced* only when it is also usable:

    * the fit window must reach above the Fermi level, otherwise the mirrored
      poles would sit outside the region being fitted;
    * a frozen bath must already be mirror symmetric, since folding the frozen
      energies onto their mirror partners would change the energies the caller
      asked to keep fixed.

    In both cases the symmetry is still reported, so the verbose log says it was
    detected and why it was not used.
    """
    syms = []
    for block_i in block_structure.inequivalent_blocks:
        block = block_structure.blocks[block_i]
        idx = np.ix_(range(hyb.shape[0]), block, block)
        block_hyb = hyb[idx]
        if not enforce_symmetry:
            syms.append(trivial_symmetry(len(block)))
            continue
        allow_ph, ph_reason = _particle_hole_window(w[mask], delta)
        sym = detect_block_symmetry(
            w[mask],
            block_hyb[mask],
            tol=symmetry_tol,
            allow_particle_hole=allow_ph,
            ph_data=(w, block_hyb),
        )
        if sym.particle_hole and not optimize_bath_energies:
            guess = np.asarray(ebs_guess[len(syms)], dtype=float) if ebs_guess is not None else None
            mirrored, zero_pole = _frozen_bath_is_mirrored(guess, delta)
            if not mirrored:
                sym = _skip_particle_hole(sym, "frozen bath is not mirror symmetric")
            else:
                sym = replace(sym, zero_pole=zero_pole)
        if not allow_ph and "particle_hole_skipped" in sym.report:
            sym = _skip_particle_hole(sym, f"detected, but {ph_reason}")
        syms.append(sym)
    return syms


def _skip_particle_hole(sym, reason):
    """Return ``sym`` with particle-hole enforcement dropped and the reason recorded."""
    return replace(
        sym,
        particle_hole=False,
        zero_pole=False,
        report={**sym.report, "particle_hole_skipped": reason},
    )


def _positive_half(energies, delta):
    """Return the positive half of a mirrored bath: ``|e|``, without a pole at E_F.

    A pole at the Fermi level is its own mirror partner and is carried by
    ``sym.zero_pole``; folding it in with ``abs`` would make `expand_eb` emit a
    spurious ``-0, 0`` pair.
    """
    energies = np.asarray(energies, dtype=float).ravel()
    return np.unique(np.abs(energies[np.abs(energies) >= 0.5 * delta]))


def _frozen_bath_is_mirrored(energies, delta):
    """Report whether a frozen bath can be mirrored without changing it.

    Freezing means the caller's energies come back untouched, so particle-hole
    symmetry may only be enforced on a frozen bath when folding it onto the
    positive half and mirroring it back reproduces the original set exactly --
    not merely when it looks symmetric.  A guess with an odd count, a duplicated
    magnitude, or an unaccounted pole at E_F would otherwise be silently altered.

    Parameters
    ----------
    energies : array_like or None
        The bath energies to freeze.
    delta : float
        Broadening; sets the scale on which two energies count as equal and on
        which a pole counts as sitting at the Fermi level.

    Returns
    -------
    mirrored : bool
        Whether the set survives the round trip unchanged.
    zero_pole : bool
        Whether it contains an unpaired pole at the Fermi level.
    """
    if energies is None:
        return False, False
    energies = np.sort(np.asarray(energies, dtype=float).ravel())
    if energies.size == 0:
        return True, False
    zero_pole = bool(np.any(np.abs(energies) < 0.5 * delta))
    half = _positive_half(energies, delta)
    if half.size == 0:
        # Nothing but a pole at E_F: there is no pair to mirror, and the gap
        # parametrization has no free energy to work with.
        return False, False
    rebuilt = np.concatenate([-half[::-1], np.zeros(1) if zero_pole else np.zeros(0), half])
    if rebuilt.shape != energies.shape:
        return False, False
    return bool(np.allclose(rebuilt, energies, atol=0.1 * delta)), zero_pole


def _particle_hole_window(w_fit, delta):
    """Whether a fit window can host a mirrored bath, and why not when it cannot.

    Mirroring puts a partner at ``-e`` for every pole at ``+e``, so the bath is
    confined to the largest sub-window symmetric about the Fermi level.  It is not
    enough for that sub-window to be non-empty: a window like ``[-5, 0.05]``
    reaches above E_F yet would squeeze every bath state into ``|e| <= 0.05``
    while the hybridization extends to ``-5``, which fits the data far worse than
    an unconstrained bath would.  The symmetric part must therefore be both wide
    enough to hold a separated pair and a meaningful share of the window.
    """
    if w_fit.size == 0:
        return False, "the fit window is empty"
    w_min, w_max = float(w_fit[0]), float(w_fit[-1])
    half = min(w_max, -w_min)
    if half <= 0:
        return False, "the fit window does not straddle the Fermi level"
    if half < delta:
        return (
            False,
            f"the symmetric part of the fit window ({half:.3g}) is narrower than delta",
        )
    if half < PARTICLE_HOLE_WINDOW_FRACTION * max(w_max, -w_min):
        return (
            False,
            f"the fit window is too lopsided about the Fermi level (symmetric part {half:.3g})",
        )
    return True, ""


def get_state_per_inequivalent_block(
    block_structure,
    bath_states_per_orbital,
    hyb,
    w,
    weight_fun,
    delta,
    syms=None,
    rel_tol=HYB_WEIGHT_REL_TOL,
    mode="weight",
    previous=None,
    keep_tol=0.0,
    report=None,
):
    """Distribute a pool of bath states across the inequivalent blocks.

    The user parameter ``bath_states_per_orbital`` (B) is the average number of bath
    orbitals per hybridizing impurity orbital: the pool is ``B * n_orbitals`` bath
    orbitals.  A pole level of an n-orbital block costs n bath orbitals per copy, so
    a block family (the block and its equivalent copies) pays its orbital count per
    level.  ``mode`` says how the pool is shared (:data:`FitOptions.bath_alloc`):

    * ``"weight"``: in proportion to the hybridization weight (equivalent copies
      included).  With equal weight per orbital every block gets ``B`` pole levels,
      whatever its size, so the bath size does not depend on how finely the orbitals
      are partitioned.  The number of poles a band needs is set by its width over the
      broadening, not by its weight, though, so a broad, weak band is starved (NiO
      t2g: 7 levels over 0.68 Ry, eg 15 over 0.46 Ry, relative errors 0.31 and 0.16).
    * ``"measured"``: so as to minimize ``sum_i n_orbitals_i * r_i(n_i)``, with
      ``r_i(n)`` the relative fit error of block ``i`` with ``n`` levels estimated by
      :func:`allocation_error_curve` (at most :data:`MEASURED_MAX_LEVELS_PER_B` times
      ``B`` levels are explored per block).  The split is exact (:func:`_split_pool`).
      ``previous`` (levels per inequivalent block, ``None`` where unknown) is kept
      unless the best split's objective is lower by more than the relative margin
      ``keep_tol``.  With a single hybridizing block there is nothing to split.
      ``report``, a dict, receives the curves and the outcome.

    Two guards make the split sensible:

    * **Coverage.** Every block that hybridizes at all gets at least one pole
      level, so a weak block is never silently dropped by the weighting/rounding.
      A pole level of an n-orbital block is a full-rank residue and costs n bath
      orbitals, so this floor is one state, not n.
    * **Window cap.** No block is asked to fit more states than can reasonably
      sit inside the frequency window separated by ``delta`` (see
      `rspt2spectra.bath_optimizer.max_bath_states`); an over-large share is capped,
      not fitted out of the window.  A particle-hole symmetric block only varies
      the positive half of its bath, so its cap is set by the half-window.

    Only blocks whose weight exceeds ``rel_tol`` times the largest one count as hybridizing
    (see :data:`HYB_WEIGHT_REL_TOL`); the pool is ``B`` times the number of their orbitals.

    ``syms`` are the per-block symmetries from `_detect_symmetries`; passing
    ``None`` caps every block as if it were unconstrained.

    The result is a rough guide -- rounding, coverage and cap mean the bath need not
    have exactly ``B * n_orbitals`` orbitals.  Blocks with no hybridization weight get zero.
    """
    blocks = block_structure.blocks
    identical_blocks = block_structure.identical_blocks
    transposed_blocks = block_structure.transposed_blocks
    particle_hole_blocks = block_structure.particle_hole_blocks
    particle_hole_and_transpose_blocks = block_structure.particle_hole_transposed_blocks
    inequivalent_blocks = block_structure.inequivalent_blocks

    n_blocks = len(inequivalent_blocks)
    average_weight_per_inequivalent_block = np.zeros((n_blocks,), dtype=float)
    # orbitals of each inequivalent block and of its equivalent copies together
    orbitals_per_family = np.zeros((n_blocks,), dtype=int)
    for inequivalent_block_i, block_i in enumerate(inequivalent_blocks):
        block = blocks[block_i]
        block_multiplicity = (
            len(identical_blocks[block_i])
            + len(transposed_blocks[block_i])
            + len(particle_hole_blocks[block_i])
            + len(particle_hole_and_transpose_blocks[block_i])
        )
        orbitals_per_family[inequivalent_block_i] = len(block) * block_multiplicity
        idx = np.ix_(range(hyb.shape[0]), block, block)
        block_hyb = hyb[idx]
        average_weight_per_inequivalent_block[inequivalent_block_i] = (
            hybridization_weight(block_hyb, w, weight_fun) * block_multiplicity / len(block)
        )

    # Negative integrated weight (numerical noise on an essentially empty block)
    # is not real hybridization; clamp it so it neither steals nor gets states.
    average_weight_per_inequivalent_block = np.clip(average_weight_per_inequivalent_block, 0.0, None)
    hybridizing = average_weight_per_inequivalent_block > (
        rel_tol * np.max(average_weight_per_inequivalent_block, initial=0.0)
    )
    average_weight_per_inequivalent_block = np.where(hybridizing, average_weight_per_inequivalent_block, 0.0)
    # Weight of each block family (block and copies): average weight per block orbital
    # times the block size.
    block_sizes = np.array([len(blocks[b]) for b in inequivalent_blocks])
    family_weight = average_weight_per_inequivalent_block * block_sizes
    total_weight = np.sum(family_weight)

    # Pool of B bath orbitals per hybridizing impurity orbital; a pole level of a family costs
    # its orbital count, so a family's share of bath orbitals divided by that is its levels.
    pool = bath_states_per_orbital * int(np.sum(orbitals_per_family[hybridizing]))
    if syms is None:
        caps = np.full(n_blocks, _max_bath_states(w[0], w[-1], delta))
    else:
        caps = np.array([max_bath_states(w[0], w[-1], delta, sym) for sym in syms])

    if mode not in ("weight", "measured"):
        raise ValueError(f"bath_alloc must be 'measured' or 'weight', got {mode!r}")
    if mode == "measured" and np.count_nonzero(hybridizing) > 1:
        return _measured_split(
            [hyb[np.ix_(range(hyb.shape[0]), blocks[b], blocks[b])] for b in inequivalent_blocks],
            hybridizing,
            orbitals_per_family,
            caps,
            pool,
            bath_states_per_orbital,
            w,
            weight_fun,
            delta,
            syms,
            previous,
            keep_tol,
            report,
        )

    if total_weight > 0:
        states = np.round(pool * family_weight / total_weight / orbitals_per_family).astype(int)
    else:
        states = np.zeros(n_blocks, dtype=int)

    # Coverage: every hybridizing block gets at least one pole level.  The residue of a
    # pole is full rank, so one level already spans the block's n x n hybridization; a
    # floor of n levels would cost n^2 bath orbitals per block.
    states[hybridizing] = np.maximum(states[hybridizing], 1)

    # Window cap: never request more states than reasonably fit in the window.
    return np.minimum(states, caps)


#: ``bath_alloc measured`` explores at most this many times ``B`` pole levels for one block: past
#: that the split is lopsided enough that the ED cost, not the fit, should decide.
MEASURED_MAX_LEVELS_PER_B = 3


def _quantile_energies(block_hyb, w, weight_array, n, delta):
    """``n`` bath energies at the quantile midpoints of the block's weighted spectral trace.

    Separated by at least ``delta`` and kept inside the window (:func:`_pin_into_window`).
    """
    trace = np.clip(-np.imag(np.einsum("wii->w", block_hyb)), 0.0, None) * weight_array
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (trace[1:] + trace[:-1]) * np.diff(w))])
    if cdf[-1] <= 0:
        eb = np.linspace(w[0], w[-1], n + 2)[1:-1]
    else:
        eb = np.interp((np.arange(n) + 0.5) / n, cdf / cdf[-1], w)
    return _gaps_to_eb(_pin_into_window(_eb_to_gaps(eb, delta), w[0], w[-1], delta))


def _insert_pole(eb, trace, w, delta):
    """``eb`` with one more pole: at the weighted-trace midpoint of the segment holding the most weight.

    The segments are the intervals between consecutive poles and the two window edges.  The new set
    is pinned into the window with the usual ``delta`` separation.
    """
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (trace[1:] + trace[:-1]) * np.diff(w))])
    edges = np.concatenate([[w[0]], np.sort(eb), [w[-1]]])
    mass = np.diff(np.interp(edges, w, cdf))
    k = int(np.argmax(mass))
    if mass[k] <= 0:
        new = 0.5 * (edges[k] + edges[k + 1])
    else:
        lo = np.interp(edges[k], w, cdf)
        new = np.interp(lo + 0.5 * mass[k], cdf, w)
    eb = np.sort(np.append(eb, new))
    return _gaps_to_eb(_pin_into_window(_eb_to_gaps(eb, delta), w[0], w[-1], delta))


def allocation_error_curve(block_hyb, w, weight_fun, delta, sym, n_max):
    """Relative fit error of one block with ``1..n_max`` pole levels: the ``measured`` proxy.

    Every count is refined from two deterministic starts, and the better one is kept: the quantiles
    of the block's weighted spectral trace, and the best set of one pole fewer with a pole added in
    the segment that holds the most weight (:func:`_insert_pole`).  One start alone lands in a
    different local minimum from one call to the next, which moved a count's error by 10-20 % and
    flipped the split on a near tie; the chained start follows the previous count's minimum, so the
    curve changes smoothly with the hybridization.

    Each start is refined by the local minimizer of the basin-hopping walk, on the reduced VARPRO
    cost; residues and constant are solved for exactly.  The cost is divided by the cost of the
    empty model, so blocks of different weight compare on the same scale, and the curve is made
    non-increasing (``n`` poles can always do what fewer did, with zero residues).  A mirrored
    (particle-hole) block is estimated without the mirror: the proxy only has to rank counts.

    It draws no random numbers, so every MPI rank agrees.

    Returns
    -------
    (n_max,) np.ndarray
        Entry ``k`` is the relative error with ``k + 1`` pole levels.
    """
    sym = replace(sym, particle_hole=False, zero_pole=False)
    z, weight_array, W_mn = _varpro_setup(w, delta, weight_fun, 3)
    if _zero_model_cost(block_hyb, weight_array, W_mn) <= 0:
        return np.zeros(n_max)
    # Already relative: the cost is divided by the empty model's.
    fg = _gap_cost_and_grad(_varpro_cost_and_full_grad, z, block_hyb, weight_array, W_mn, sym)
    trace = np.clip(-np.imag(np.einsum("wii->w", block_hyb)), 0.0, None) * weight_array
    curve = np.empty(n_max)
    best_eb = None
    for k in range(n_max):
        n = k + 1
        kwargs = _local_minimizer_kwargs(_gap_bounds(w[0], w[-1], n, delta), tol=SEARCH_TOL)
        starts = [_quantile_energies(block_hyb, w, weight_array, n, delta)]
        if best_eb is not None:
            starts.append(_insert_pole(best_eb, trace, w, delta))
        best_cost, best_x = np.inf, None
        for eb0 in starts:
            x0 = _eb_to_gaps(eb0, delta)
            res = minimize(fg, x0, **kwargs)
            # The start itself counts too: the refinement must not end outside the window.
            for x, cost in ((x0, fg(x0)[0]), (res.x, res.fun)):
                # Rounding tolerance: a start pinned to the window edge sums to it only up to rounding.
                if np.sum(x) <= w[-1] + 1e-9 * max(1.0, abs(w[-1])) and np.isfinite(cost) and cost < best_cost:
                    best_cost, best_x = cost, x
        if best_x is None:
            # No set of n poles fits the window at the minimum separation (or none gave a finite cost):
            # neither will more.  n poles can do what fewer did, so the curve stays at its last value.
            curve[k:] = curve[k - 1] if k > 0 else np.inf
            break
        curve[k] = best_cost
        best_eb = _gaps_to_eb(best_x)
    return np.minimum.accumulate(curve)


def _split_pool(curves, orbitals, pool):
    """Pole levels per family minimizing ``sum_i orbitals_i * curves[i][n_i - 1]`` within ``pool``.

    Every family takes at least one level (the coverage floor) and at most ``len(curves[i])``; a
    level of family ``i`` costs ``orbitals[i]`` bath orbitals.  Exact (a knapsack over the bath
    orbitals spent), so a curve that is flat for a while and then drops is not missed the way a
    greedy split would miss it.  Among equal objectives the smaller bath wins.  ``None`` when the
    pool cannot give every family its floor.
    """
    n_fam = len(curves)
    best = np.full(pool + 1, np.inf)
    best[0] = 0.0
    choice = np.zeros((n_fam, pool + 1), dtype=int)
    for i, (curve, cost) in enumerate(zip(curves, orbitals, strict=True)):
        new = np.full(pool + 1, np.inf)
        for n, err in enumerate(curve, start=1):
            spend = n * cost
            if spend > pool:
                break
            cand = np.full(pool + 1, np.inf)
            cand[spend:] = best[: pool + 1 - spend] + cost * err
            better = cand < new
            new[better] = cand[better]
            choice[i, better] = n
        best = new
    if not np.isfinite(best).any():
        return None
    spent = int(np.argmin(best))  # the first of equal minima: the smallest bath
    levels = np.zeros(n_fam, dtype=int)
    for i in range(n_fam - 1, -1, -1):
        levels[i] = choice[i, spent]
        spent -= levels[i] * orbitals[i]
    return levels


def _measured_split(
    block_hybs,
    hybridizing,
    orbitals_per_family,
    caps,
    pool,
    bath_states_per_orbital,
    w,
    weight_fun,
    delta,
    syms,
    previous,
    keep_tol,
    report,
):
    """``bath_alloc measured``: split ``pool`` to minimize the orbital-weighted relative fit error.

    See :func:`get_state_per_inequivalent_block`.  ``previous`` (pole levels per inequivalent
    block, e.g. of the warm-start bath) is kept while its objective is within ``keep_tol`` of the
    best split's, so the counts do not flip between DMFT iterations on a near tie -- a changed
    count costs the warm start its hysteresis.
    """
    idx = np.flatnonzero(hybridizing)
    orbitals = [int(orbitals_per_family[i]) for i in idx]
    floor_others = sum(orbitals)
    states = np.zeros(len(block_hybs), dtype=int)
    if floor_others > pool:
        states[idx] = 1
        return np.minimum(states, caps)
    n_max = []
    for i, cost in zip(idx, orbitals, strict=True):
        affordable = (pool - floor_others + cost) // cost
        limit = min(int(caps[i]), max(1, MEASURED_MAX_LEVELS_PER_B * bath_states_per_orbital), affordable)
        if previous is not None and previous[i] is not None:
            limit = max(limit, min(int(previous[i]), int(caps[i])))
        n_max.append(max(1, limit))
    curves = []
    for i, n in zip(idx, n_max, strict=True):
        sym = syms[i] if syms is not None else trivial_symmetry(block_hybs[i].shape[1])
        curves.append(allocation_error_curve(block_hybs[i], w, weight_fun, delta, sym, n))
    levels = _split_pool(curves, orbitals, pool)

    def objective(lv):
        return sum(cost * curve[n - 1] for cost, curve, n in zip(orbitals, curves, lv, strict=True))

    kept = False
    if previous is not None and all(previous[i] is not None for i in idx):
        prev = np.array([int(previous[i]) for i in idx])
        feasible = (
            np.all(prev >= 1)
            and np.all(prev <= np.array([len(c) for c in curves]))
            and np.all(prev <= caps[idx])
            and int(np.dot(prev, orbitals)) <= pool
        )
        if feasible and (levels is None or objective(prev) * (1 - keep_tol) <= objective(levels)):
            levels, kept = prev, True
    states[idx] = levels
    if report is not None:
        report.update(
            {
                "mode": "measured",
                "pool": pool,
                "kept previous": kept,
                "blocks": {int(i): (int(n), curve) for i, n, curve in zip(idx, levels, curves, strict=True)},
            }
        )
    return states


def fit_block(
    hyb,
    w,
    delta,
    bath_states_per_orbital,
    gamma,
    sym,
    comm,
    verbose,
    weight_fun,
    bath_guess=None,
    regularization=None,
    use_bounds=True,
    optimize_bath_energies=True,
    warm_accept_tol=DEFAULT_WARM_ACCEPT_TOL,
    warm_start_info=None,
    previous_model=None,
    move_gate=True,
    global_check=False,
):
    """Fit one hybridization block with VARPRO basin-hopping.

    Bath-energy seeds are drawn around the peaks of the block's spectral
    trace (weighted by ``weight_fun``); each MPI rank uses its own RNG seed
    and the lowest-cost fit across ranks is returned everywhere.

    ``optimize_bath_energies`` (default ``True``): set ``False`` to freeze the bath
    energies at ``bath_guess`` and solve only the hoppings (least squares); the
    basin-hopping search over energies is skipped. ``bath_guess`` is then required.

    Warm start: with ``bath_guess`` given (the previous call's energies) and
    ``optimize_bath_energies`` on, three fits are compared: the guess itself ("held": energies
    unchanged, hoppings re-solved), the guess refined *locally* ("refined") and the global
    basin-hopping fit ("replaced").  Held is kept unless the refinement is cheaper by more than the
    relative margin ``warm_accept_tol``; the global fit is taken only if it is cheaper than the
    refinement by more than the margin.  A margin of ``1`` holds the energies without computing the
    other two, and ``fit_hyb`` then also keeps the pole split.  All costs are those of the final
    polish, so they compare.  The global search of a warm start takes ``WARM_BASIN_HOPS`` hops,
    a cold one ``COLD_BASIN_HOPS``.

    Why held first: with the energies fixed, the hoppings are the minimum of a convex problem, so the
    bath follows the hybridization continuously.  Free energies sit on soft, near-degenerate minima
    (NiO eg, Dec 2026) whose positions move far more than the hybridization does from call to call;
    the DMFT loop then had a mode of gain near 1 that no selection or damping rule removed, and did
    not converge.  Held energies converged.  While the hybridization still moves (early DFT
    iterations) the refinement wins the margin and the energies follow it; once it settles they stay.

    May the energies move at all?  A refinement changes the fitted hybridization by far more than the
    loop moves it from one call to the next once it converges (NiO: a refine injects ~20 % of
    |Delta|, the loop moves it ~0.1 % per call late in a DFT step), so a refine there restarts the
    convergence.  With ``previous_model`` (the stored fit ``(eb, v, C)``, energies translated like
    ``bath_guess``) the energies may move only if the hybridization has moved by itself since that fit
    by at least ``1 / MOVE_RATIO`` of what the refinement would inject (``"motion"`` and ``"inject"`` in
    ``warm_start_info``, fit-weighted norms relative to the hybridization's), and only if ``move_gate``
    is open.  The caller closes the gate for the few fits after a move, whose motion is the move's own
    echo through the loop (see ``MOVE_SETTLE_FITS``).  Otherwise the energies are held and the global
    search is skipped -- unless ``global_check`` is on (the caller sets it on a new DFT potential).  Then
    the global search runs anyway, with ``COLD_BASIN_HOPS`` and *without* the warm seed in its population
    (the walk starts at the cheapest seed, so a seeded walk only finds the refined basin), and replaces
    held only if it beats the *refined* fit by the margin: a different, better basin, not the local
    relaxation the move test just refused.  A hold never searches the whole window otherwise, so a basin
    opened by a new potential or a wider fit window (``fit_unocc``: poles above E_F) would never be found.
    Without ``previous_model`` only the margin decides.

    ``optimize_bath_energies=False`` freezes the energies at the guess unconditionally, whatever its
    state count.  A guess whose state count does not match this fit's skips all of the warm start
    and only seeds the global search.

    ``warm_start_info``, when given, is a dict that receives the outcome: key
    ``"status"`` (``"cold"``, ``"held"``, ``"refined"``, ``"replaced"`` (by the global fit),
    ``"state count changed"`` or ``"frozen"``) and, where computed, ``"cost held"``,
    ``"cost refined"`` and ``"cost global"`` (``"cost warm"`` for a frozen fit).

    ``sym`` is the block's :class:`rspt2spectra.symmetries.BlockSymmetry`.  When
    it carries particle-hole symmetry only the positive half of the bath is
    seeded and searched; the returned energies are the full mirrored set.

    Returns
    -------
    bath_energies : (n_b,) np.ndarray
    v : (n_b, n_orb, n_orb) np.ndarray
    C : (n_orb, n_orb) np.ndarray
        The fitted constant hybridization offset.
    """
    rank = comm.rank if comm is not None else 0
    size = comm.size if comm is not None else 1
    # Set up a sequence of RNG seeds, so that each MPI rank gets its own unique seed, and therefore also initial guess.
    base_seed = 12  # Just because
    seed_sequence = np.random.SeedSequence(base_seed)
    child_seeds = seed_sequence.spawn(size)
    rng = np.random.default_rng(seed=child_seeds[rank])

    if not optimize_bath_energies:
        # Freeze the energies at the supplied guess and solve only the hoppings.
        if bath_guess is None:
            raise ValueError(
                "fit_block(optimize_bath_energies=False) requires bath_guess -- the bath energies to freeze"
            )
        eb_guess = np.sort(np.asarray(bath_guess, dtype=float))[None, :]
        if sym.particle_hole:
            eb_guess = _positive_half(eb_guess, delta)[None, :]
        eb_bounds = [(w[0], w[-1])] * eb_guess.shape[1]
        v, bath_energies, C, min_cost = get_v_and_eb_varpro_basin_hopping(
            w,
            delta,
            hyb,
            eb_guess,
            eb_bounds,
            gamma=gamma,
            regularization=regularization,
            weight_function=weight_fun,
            sym=sym,
            rng=rng,
            optimize_bath_energies=False,
        )
        if comm is not None:
            bath_energies, v, C, _ = comm.allreduce((bath_energies, v, C, min_cost), op=_get_v_opt_op())
        if warm_start_info is not None:
            warm_start_info.update({"status": "frozen", "cost warm": abs(min_cost)})
        if verbose:
            print(f"Final cost:    {abs(min_cost):.3e}  (bath energies frozen)")
            print(f"Bath energies: {_fmt_floats(bath_energies)}")
        return bath_energies, v, C

    # Cap the requested count at what reasonably fits in the window (min
    # separation delta), so seeds are built at a feasible size from the start.
    bath_states_per_orbital = min(bath_states_per_orbital, max_bath_states(w[0], w[-1], delta, sym))
    # A mirrored bath only parametrizes its positive half (plus, for an odd
    # count, one unpaired pole at E_F that carries no free energy).  The cap
    # above can change the parity of the count, so re-derive the unpaired pole
    # from the capped value rather than trusting the caller's.
    if sym.particle_hole and bath_states_per_orbital < 2:
        # A mirrored bath needs at least one pair: with a single state the
        # positive half is empty and there is nothing to optimize.  Take a pair
        # if the window has room, otherwise drop the symmetry rather than fit a
        # bath that cannot express it.
        if max_bath_states(w[0], w[-1], delta, sym) >= 2:
            bath_states_per_orbital = 2
        else:
            sym = replace(sym, particle_hole=False, zero_pole=False)
    if sym.particle_hole:
        sym = replace(sym, zero_pole=bool(bath_states_per_orbital % 2))
        n_free = bath_states_per_orbital // 2
    else:
        n_free = bath_states_per_orbital
    lo, hi = free_window(w[0], w[-1], delta, sym)

    hyb_trace = -np.imag(np.sum(np.diagonal(hyb, axis1=1, axis2=2), axis=1))
    hyb_trace[hyb_trace < 0] = 0
    peaks, _ = find_peaks(
        hyb_trace,
    )
    _, _, l_lims, r_lims = peak_widths(hyb_trace, peaks, rel_height=0.9)

    scores = weight_fun(w[peaks]) * hyb_trace[peaks]
    score_sum = np.sum(scores)
    normalised_scores = scores / score_sum if score_sum > 0 else np.ones_like(scores) / len(scores)

    if verbose:
        _print_peaks(
            w[peaks],
            np.interp(l_lims, range(len(w)), w),
            np.interp(r_lims, range(len(w)), w),
            normalised_scores,
        )
    population_size = 200

    if len(peaks) > 0:
        peak_index = rng.choice(
            np.arange(len(peaks)),
            size=(population_size, n_free),
            p=normalised_scores,
            replace=True,
        )
        eb_guess = rng.uniform(
            low=np.interp(l_lims[peak_index], range(len(w)), w),
            high=np.interp(r_lims[peak_index], range(len(w)), w),
        )
    else:
        eb_guess = rng.uniform(low=w[0], high=w[-1], size=(population_size, n_free))
    if sym.particle_hole:
        # Fold the seeds onto the positive half and keep them inside the
        # symmetric sub-window the mirrored poles have to fit in.
        eb_guess = np.clip(np.abs(eb_guess), lo, hi)
    # The population without the warm seed: a global check must not start from the held energies.  The
    # walk starts at the population's cheapest member, which a warm seed always is, and then only finds
    # the basin a local refinement would (NiO t2g, Dec 2026: 6.9e-6 against a cold 3.9e-6).
    eb_unseeded = np.sort(eb_guess, axis=1)
    warm_seed = None
    if bath_guess is not None:
        n = min(bath_guess.shape[0], n_free)
        eb_guess[0, :n] = bath_guess[:n]
        if bath_guess.shape[0] == n_free:
            warm_seed = np.clip(np.sort(bath_guess), lo, hi)
        elif verbose:
            print(
                f"Warm start:    state count changed ({bath_guess.shape[0]} -> {n_free} free"
                " bath energies); global fit only"
            )
    eb_guess = np.sort(eb_guess, axis=1)

    eb_bounds = [(w[0], w[-1])] * n_free

    def _global_search(niter, population):
        fit = get_v_and_eb_varpro_basin_hopping(
            w,
            delta,
            hyb,
            population,
            eb_bounds,
            gamma=gamma,
            regularization=regularization,
            weight_function=weight_fun,
            sym=sym,
            rng=rng,
            niter=niter,
        )
        if comm is not None:
            v_, eb_, C_, cost_ = fit
            eb_, v_, C_, cost_ = comm.allreduce((eb_, v_, C_, cost_), op=_get_v_opt_op())
            fit = (v_, eb_, C_, cost_)
        return fit

    candidates = None
    if warm_seed is not None:
        # Computed on the root and broadcast: the local steps draw no random numbers, but
        # floating-point noise across ranks must not split the decision.
        if rank == 0:
            solve_args = (w, delta, hyb, warm_seed, eb_bounds, gamma, regularization, weight_fun, sym)
            held = get_v_and_eb_varpro_held(*solve_args)
            # Nothing can beat a margin of 1: no refinement needed.
            refined = get_v_and_eb_varpro_local(*solve_args) if warm_accept_tol < 1 else None
            candidates = (held, refined)
        if comm is not None:
            candidates = comm.bcast(candidates, root=0)
        held, refined = candidates
        moves, measures = True, {}
        if refined is None:
            moves = False
        else:
            moves, measures = _may_move(w, delta, hyb, weight_fun, held, refined, previous_model, move_gate)
        if not moves:
            checked = global_check and refined is not None
            status, global_fit = "held", None
            v, bath_energies, C, min_cost = held
            if checked:
                global_fit = _global_search(COLD_BASIN_HOPS, eb_unseeded)
                status, (v, bath_energies, C, min_cost) = _held_choice(held, refined, global_fit, warm_accept_tol)
            if warm_start_info is not None:
                warm_start_info.update({"status": status, "cost held": abs(held[3]), **measures})
                if refined is not None:
                    warm_start_info["cost refined"] = abs(refined[3])
                if checked:
                    warm_start_info["cost global"] = abs(global_fit[3])
            if verbose:
                why = f"margin {warm_accept_tol:g}" if refined is None else _fmt_measures(measures)
                if checked:
                    why += f"; global {abs(global_fit[3]):.3e} vs refined {abs(refined[3]):.3e}"
                kept = "energies kept" if status == "held" else "global basin taken"
                print(f"Warm start:    {status}  (cost held {abs(held[3]):.3e}; {why}: {kept})")
                if status != "held":
                    print(f"Final cost:    {abs(min_cost):.3e}")
                print(f"Bath energies: {_fmt_floats(bath_energies)}")
            return bath_energies, v, C
        if warm_start_info is not None:
            warm_start_info.update(measures)

    if global_check:
        v, bath_energies, C, min_cost = _global_search(COLD_BASIN_HOPS, eb_unseeded)
    else:
        v, bath_energies, C, min_cost = _global_search(
            COLD_BASIN_HOPS if warm_seed is None else WARM_BASIN_HOPS, eb_guess
        )

    status = "cold" if bath_guess is None else "state count changed"
    cost_held = cost_refined = None
    cost_global = abs(min_cost)
    if candidates is not None:
        (v_h, eb_h, C_h, c_h), (v_r, eb_r, C_r, c_r) = candidates
        cost_held, cost_refined = abs(c_h), abs(c_r)
        status, (bath_energies, v, C, min_cost) = _warm_choice(
            (eb_h, v_h, C_h, c_h, cost_held),
            (eb_r, v_r, C_r, c_r, cost_refined),
            (bath_energies, v, C, min_cost, cost_global),
            warm_accept_tol,
        )
    if warm_start_info is not None:
        warm_start_info["status"] = status
        warm_start_info["cost global"] = cost_global
        if cost_held is not None:
            warm_start_info["cost held"] = cost_held
            warm_start_info["cost refined"] = cost_refined

    if verbose:
        if cost_held is not None:
            print(
                f"Warm start:    {status}  (cost held {cost_held:.3e}, refined {cost_refined:.3e},"
                f" global {cost_global:.3e}, margin {warm_accept_tol:g}"
                + (f"; {_fmt_measures(warm_start_info)}" if warm_start_info and "inject" in warm_start_info else "")
                + ")"
            )
        print(f"Final cost:    {abs(min_cost):.3e}")
        print(f"Bath energies: {_fmt_floats(bath_energies)}")
    return bath_energies, v, C


#: The energies may move only if the hybridization moved by itself by at least ``1 / MOVE_RATIO`` of
#: what the refinement would inject (see :func:`fit_block`).
MOVE_RATIO = 3.0
#: Fits after a block's energies moved during which they may not move again: the hybridization's motion
#: then is the echo of that move through the loop's mixing, not a change of the input.  Kept by the caller,
#: which also opens the gate on a new DFT potential.
MOVE_SETTLE_FITS = 3


def _model_norm(weights, x):
    """Fit-weighted norm of a block hybridization (or a difference of two) on the fit mesh."""
    return float(np.sqrt(np.sum(weights[:, None, None] * np.abs(x) ** 2)))


def _fit_model(z, fit):
    """Evaluate the hybridization of a fit ``(v, eb, C, ...)`` on the mesh ``z``."""
    v, eb, C = fit[:3]
    return get_hyb_2(z, np.asarray(eb, dtype=float)[None], np.asarray(v)[None], C=np.asarray(C))[0]


def _may_move(w, delta, hyb, weight_fun, held, refined, previous_model, gate):
    """Decide whether the energies may leave the held ones: ``(moves, measures)``, see :func:`fit_block`."""
    if previous_model is None:
        return bool(gate), {"gate": "open" if gate else "closed"}
    z, weights = w + 1j * delta, weight_fun(w)
    scale = _model_norm(weights, hyb) or 1.0
    m_held = _fit_model(z, held)
    eb_p, v_p, C_p = previous_model
    inject = _model_norm(weights, _fit_model(z, refined) - m_held) / scale
    motion = _model_norm(weights, m_held - _fit_model(z, (v_p, eb_p, C_p))) / scale
    measures = {"inject": inject, "motion": motion, "gate": "open" if gate else "closed"}
    return bool(gate) and MOVE_RATIO * motion >= inject, measures


def _fmt_measures(m):
    if "inject" not in m:
        return f"gate {m.get('gate', 'open')}"
    return f"inject {m['inject']:.2e}, motion {m['motion']:.2e}, gate {m['gate']}"


#: Basin-hopping hops of a global search without a usable warm start.
COLD_BASIN_HOPS = 150
#: Hops of the global search on a warm start.  It only has to find a basin clearly better than the
#: refinement (by the margin), not polish one.
WARM_BASIN_HOPS = 50


def _warm_choice(held, refined, global_fit, margin):
    """``(status, (eb, v, C, cost))`` of the warm-start rule of :func:`fit_block`.

    Each argument is ``(eb, v, C, cost, |cost|)``.  Held is kept unless refined is cheaper by more
    than the relative ``margin``; the global fit replaces the choice only if it is cheaper than
    refined by more than the margin.  ``margin >= 1`` keeps held.
    """

    def beats(new, old):
        return margin < 1 and new[4] < (1 - margin) * old[4]

    status, choice = "held", held
    if beats(refined, held):
        status, choice = "refined", refined
    if beats(global_fit, refined):
        status, choice = "replaced", global_fit
    return status, choice[:4]


def _held_choice(held, refined, global_fit, margin):
    """``(status, (v, eb, C, cost))`` of a hold checked by a global search (see :func:`fit_block`).

    Each argument is a VARPRO result ``(v, eb, C, cost)``.  The move test has refused the refinement,
    so the choice is between held and the global fit only; the global fit has to beat the *refined*
    cost by the relative ``margin``, so that landing in the refined basin is no way around the test.
    """
    if margin < 1 and abs(global_fit[3]) < (1 - margin) * abs(refined[3]):
        return "replaced", tuple(global_fit)
    return "held", tuple(held)
