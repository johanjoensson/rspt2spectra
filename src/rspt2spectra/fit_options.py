"""The options of the Delta(omega) -> h0 fit, and the words they are spelled with.

:class:`FitOptions` is the one place that lists what steers the fit: the bath geometry, the
regularisation and weight of the least-squares problem, which couplings are neglected and how the
fitting basis may densify the Coulomb tensor.  It is a plain dataclass, so scripts and wrappers
build it directly; :func:`parse_fit_tokens` reads the same options from the whitespace-separated
tokens of a solver line (``peeled gamma 0.01 symm_prec 0.05``) and hands back every token it does
not own, so a caller that shares the line with other consumers can pass the remainder on.
"""

import re
from dataclasses import dataclass, fields

import numpy as np

from .weight_functions import weight_functions

#: The default ``symm_prec``: only numerically negligible couplings (relative 1e-6, never below an
#: absolute 1e-6 Ry) are dropped.  A value above it asks for truncation.
DEFAULT_SYMM_PREC = 1e-6

#: The default ``u_densify``: the fitting basis may make the Coulomb tensor at most this many times
#: denser (number of non-negligible elements) than it is in the basis the caller hands over.
DEFAULT_U_DENSIFY = 2.0

#: The default ``hyb_tol``: a block whose hybridization weight in the fit window is below this
#: fraction of the strongest block's counts as not hybridizing and gets no bath states.  A core shell
#: next to a valence shell (Ni 2p next to 3d in NiO) sits at about 1-2% of it.
DEFAULT_HYB_TOL = 5e-2

#: Where the impurity problem is solved.  The fitting basis is chosen for the finest block partition
#: without a Coulomb budget; then ``measured`` (the default) lets the caller score the candidate ED
#: bases of :func:`rspt2spectra.ed_basis.ed_basis_candidates` by what they cost its solver (the
#: interface runs impurityModel's ground-state probe) and pick the cheapest; ``separate`` picks one by
#: the proxy key of :func:`rspt2spectra.ed_basis.choose_ed_basis` (block partition within
#: ``u_densify``), without measuring; ``fit`` solves in the fitting basis, which then carries the
#: budget itself (the behaviour before Dec 2026).  A caller that cannot measure treats ``measured`` as
#: ``separate``.
ED_BASIS_MODES = ("measured", "separate", "fit")

#: The default ``u_ceiling``: under ``ed_basis measured`` no candidate may make the Coulomb tensor
#: more than this many times denser than the caller's (a dense generic rotation is ~7x).
DEFAULT_U_CEILING = 4.0

#: The default ``ed_probe_dets``: the larger determinant cap of the ground-state probe that scores
#: each candidate ED basis (the smaller runs at a quarter of it).
DEFAULT_ED_PROBE_DETS = 10_000

#: The default ``ed_switch_margin``: under ``ed_basis measured`` the previous iteration's ED basis is
#: kept unless another candidate is cheaper by more than this relative margin.
DEFAULT_ED_SWITCH_MARGIN = 0.1

#: The default ``basin_memory``: how many distinct local minima of each block's fit the warm start
#: remembers across calls (the chosen one included).  Every call refines them all on the new
#: hybridization, searches the incumbent's neighbourhood along its softest directions, and keeps the
#: incumbent unless another is cheaper by more than ``warm_tol`` (more for a basin it recently left).
#: ``0`` disables the memory and the neighbour search (the behaviour before Dec 2026).  See
#: :func:`rspt2spectra.hyb_fit.fit_block`.
DEFAULT_BASIN_MEMORY = 4

#: The default ``alloc_tol``: under ``bath_alloc measured`` a warm start keeps the previous fit's
#: pole split unless another split's measured error is lower by more than this relative margin.
#: Wide on purpose: the measured errors carry 10-20 % local-minimum noise per count from one call to
#: the next, and every change of a block's count throws its warm start away (a cold fit).
DEFAULT_ALLOC_TOL = 0.25

#: How the pool of bath states is shared between the inequivalent blocks.  ``measured`` (the
#: default since Dec 2026) splits it to minimize the blocks' relative fit error, each weighted by its
#: orbital count and estimated from a cheap fit at every candidate count, so a broad block gets the
#: poles it needs to be resolved at the broadening; ``weight`` shares it in proportion to the
#: integrated hybridization weight (the behaviour before), which starves a broad, weak band (NiO
#: t2g: 7 poles over 0.68 Ry against eg's 15 over 0.46 Ry).  See
#: :func:`rspt2spectra.hyb_fit.get_state_per_inequivalent_block`.
BATH_ALLOC_MODES = ("measured", "weight")

#: Bath geometries :func:`rspt2spectra.edchain.build_H_bath_v` can build.
BATH_GEOMETRIES = ("star", "chain", "linked_chain", "peeled_linked_chain")

# Spellings accepted for a geometry on a solver line.
_GEOMETRY_TOKENS = {
    **{name: name for name in BATH_GEOMETRIES},
    "peeled": "peeled_linked_chain",
}


@dataclass(frozen=True)
class FitOptions:
    """What steers the fit of a hybridization function with bath states."""

    bath_geometry: str = "peeled_linked_chain"
    #: Fit the unoccupied bath states too (default: the occupied ones only).
    fit_unocc: bool = False
    #: Hold the bath energies at the previous fit and re-solve only the hoppings.
    freeze_bath_energies: bool = False
    #: Seed the fit with the previous fit's bath energies.
    warm_start: bool = True
    #: The bath stays in the previous fit's basin (refined locally) unless a global search beats it
    #: by more than this relative margin (1 never leaves the basin).
    warm_tol: float = 0.05
    #: Distinct local minima per block remembered across calls (see :data:`DEFAULT_BASIN_MEMORY`).
    basin_memory: int = DEFAULT_BASIN_MEMORY
    #: Damping of the warm start, in ``[0, 1)``: along its softest direction the bath takes only
    #: ``1 - bath_prox`` of the step to its basin's minimum per call (stiffer directions more).  The
    #: penalty is scaled by the measured curvature every call and vanishes at a fixed point.
    #: ``0`` (default) is off; ``0.5`` halves the soft step.
    bath_prox: float = 0.0
    #: Tikhonov regularisation of the hopping amplitudes.
    gamma: float = 0.01
    #: Name in :data:`rspt2spectra.weight_functions.weight_functions`.
    weight_function: str = "unit"
    #: Decay/steepness factor of the weight function.
    weight: float = 2.0
    #: Centre of the weight function.
    weight_w0: float = 0.0
    #: Couplings weaker than this (relative to the strongest diagonal hybridization and to the
    #: crystal-field spread, never below an absolute 1e-6 Ry) are neglected.
    symm_prec: float = DEFAULT_SYMM_PREC
    #: How many times denser the fitting basis may make the Coulomb tensor; ``inf`` disables it.
    u_densify: float = DEFAULT_U_DENSIFY
    #: Blocks whose hybridization weight in the fit window is below this fraction of the strongest
    #: block's get no bath states and do not enlarge the pool; ``0`` covers any positive weight.
    hyb_tol: float = DEFAULT_HYB_TOL
    #: One of :data:`BATH_ALLOC_MODES`: how the bath-state pool is shared between the blocks.
    bath_alloc: str = "measured"
    #: ``bath_alloc measured``: keep the previous pole split unless another is better by this margin
    #: (see :data:`DEFAULT_ALLOC_TOL`; ``1`` never changes it on a warm start).
    alloc_tol: float = DEFAULT_ALLOC_TOL
    #: One of :data:`ED_BASIS_MODES`.
    ed_basis: str = "measured"
    #: ``ed_basis measured``: the Coulomb-term ceiling of a candidate, relative to the caller's tensor.
    u_ceiling: float = DEFAULT_U_CEILING
    #: ``ed_basis measured``: the ground-state probe's larger determinant cap.
    ed_probe_dets: int = DEFAULT_ED_PROBE_DETS
    #: ``ed_basis measured``: keep the previous ED basis unless another is cheaper by this margin.
    ed_switch_margin: float = DEFAULT_ED_SWITCH_MARGIN

    def __post_init__(self):
        """Refuse values and combinations the fit cannot honour."""
        if self.bath_geometry not in BATH_GEOMETRIES:
            raise ValueError(f"bath_geometry must be one of {', '.join(BATH_GEOMETRIES)}, got {self.bath_geometry!r}")
        if self.weight_function not in weight_functions:
            raise ValueError(
                f"weight_function must be one of {', '.join(weight_functions)}, got {self.weight_function!r}"
            )
        if not 0 <= self.warm_tol <= 1:
            raise ValueError(f"warm_tol must be between 0 and 1, got {self.warm_tol!r}")
        if not 0 <= self.alloc_tol <= 1:
            raise ValueError(f"alloc_tol must be between 0 and 1, got {self.alloc_tol!r}")
        if int(self.basin_memory) != self.basin_memory or self.basin_memory < 0:
            raise ValueError(f"basin_memory must be a whole number of at least 0, got {self.basin_memory!r}")
        if not 0 <= self.bath_prox < 1:
            raise ValueError(f"bath_prox must be at least 0 and below 1, got {self.bath_prox!r}")
        if self.freeze_bath_energies and not self.warm_start:
            raise ValueError(
                "freeze_bath_energies and cold_fit contradict each other: freezing holds the previous "
                "iteration's bath energies, a cold fit ignores them."
            )
        if not np.isfinite(self.symm_prec) or self.symm_prec < 0:
            raise ValueError(f"symm_prec must be a finite number that is not negative, got {self.symm_prec!r}")
        if not np.isfinite(self.hyb_tol) or not 0 <= self.hyb_tol < 1:
            raise ValueError(f"hyb_tol must be at least 0 and below 1, got {self.hyb_tol!r}")
        if self.bath_alloc not in BATH_ALLOC_MODES:
            raise ValueError(f"bath_alloc must be one of {', '.join(BATH_ALLOC_MODES)}, got {self.bath_alloc!r}")
        if self.ed_basis not in ED_BASIS_MODES:
            raise ValueError(f"ed_basis must be one of {', '.join(ED_BASIS_MODES)}, got {self.ed_basis!r}")
        if np.isnan(self.u_densify) or self.u_densify < 1:
            raise ValueError(f"u_densify must be at least 1 (or inf), got {self.u_densify!r}")
        if np.isnan(self.u_ceiling) or self.u_ceiling < 1:
            raise ValueError(f"u_ceiling must be at least 1 (or inf), got {self.u_ceiling!r}")
        if int(self.ed_probe_dets) != self.ed_probe_dets or self.ed_probe_dets < 100:
            raise ValueError(f"ed_probe_dets must be a whole number of at least 100, got {self.ed_probe_dets!r}")
        if not np.isfinite(self.ed_switch_margin) or not 0 <= self.ed_switch_margin < 1:
            raise ValueError(f"ed_switch_margin must be at least 0 and below 1, got {self.ed_switch_margin!r}")

    @property
    def fit_u_budget(self):
        """Whether ``u_densify`` applies to the fitting basis (no separate ED basis)."""
        return self.ed_basis == "fit"

    @property
    def neglects_couplings(self):
        """Whether ``symm_prec`` asks for truncation, as opposed to dropping negligible couplings."""
        return self.symm_prec > DEFAULT_SYMM_PREC

    def to_attrs(self):
        """Return the options as a flat ``{name: value}`` record, for provenance in an archive."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def describe(self):
        """``[(label, text)]`` rows for a run header, in print order."""
        return [(label, getattr(self, name)) for name, label in _LABELS]


# Header label of every option, in print order.
_LABELS = (
    ("bath_geometry", "Bath geometry"),
    ("fit_unocc", "Fit unoccupied states"),
    ("freeze_bath_energies", "Freeze bath energies"),
    ("warm_start", "Warm-start bath fit"),
    ("warm_tol", "Warm-start margin"),
    ("basin_memory", "Remembered fit minima per block"),
    ("bath_prox", "Warm-start damping of the soft step"),
    ("gamma", "Fit regularization gamma"),
    ("weight_function", "Fitting weight function"),
    ("weight", "Fitting weight factor"),
    ("weight_w0", "Fitting weight center w0"),
    ("symm_prec", "Neglected coupling (relative)"),
    ("u_densify", "Max. Coulomb densification"),
    ("hyb_tol", "Min. hybridization weight (rel.)"),
    ("bath_alloc", "Bath-state allocation"),
    ("alloc_tol", "Bath-state allocation keep margin"),
    ("ed_basis", "ED basis"),
    ("u_ceiling", "ED basis Coulomb ceiling (measured)"),
    ("ed_probe_dets", "ED basis probe determinants"),
    ("ed_switch_margin", "ED basis switch margin"),
)


def _number(option, token):
    """Read a float from a solver-line token; Fortran writes ``1d-2`` for ``1e-2``."""
    try:
        return float(re.sub(r"(?<=[0-9.])[dD](?=[+-]?\d)", "e", token))
    except ValueError:
        raise ValueError(f"'{option}' needs a number, got {token!r}") from None


def _word(choices):
    def read(option, token):
        if token.lower() not in choices:
            raise ValueError(f"'{option}' must be one of {', '.join(choices)}, got {token!r}")
        return token.lower()

    return read


#: Tokens that take the next token as a value, and how that value is read.
_VALUED = {
    "warm_tol": ("warm_tol", _number),
    "basin_memory": ("basin_memory", lambda option, token: int(_number(option, token))),
    "bath_prox": ("bath_prox", _number),
    "gamma": ("gamma", _number),
    "weight": ("weight", _number),
    "weight_w0": ("weight_w0", _number),
    "symm_prec": ("symm_prec", _number),
    "symmetry_prec": ("symm_prec", _number),
    "u_densify": ("u_densify", _number),
    "hyb_tol": ("hyb_tol", _number),
    "bath_alloc": ("bath_alloc", _word(BATH_ALLOC_MODES)),
    "alloc_tol": ("alloc_tol", _number),
    "ed_basis": ("ed_basis", _word(ED_BASIS_MODES)),
    "u_ceiling": ("u_ceiling", _number),
    "ed_probe_dets": ("ed_probe_dets", lambda option, token: int(_number(option, token))),
    "ed_switch_margin": ("ed_switch_margin", _number),
}

#: Tokens that set a flag.
_FLAGS = {
    "fit_unocc": ("fit_unocc", True),
    "fit_occ": ("fit_unocc", False),
    "freeze_bath_energies": ("freeze_bath_energies", True),
    "cold_fit": ("warm_start", False),
}


def parse_fit_tokens(tokens):
    """Read the fit options out of solver-line tokens.

    Parameters
    ----------
    tokens : sequence of str
        The whitespace-separated words, comments already removed.

    Returns
    -------
    options : FitOptions
    unused : list of str
        Every token that is not a fit option, in order, together with the values that follow the
        ones this function does not know.  A caller that shares the line with other option groups
        parses those from here.

    Raises
    ------
    ValueError
        A fit option without a value, with a value out of range, or contradicting another.
    """
    values = {}
    unused = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        word = token.lower()
        if word in _GEOMETRY_TOKENS:
            values["bath_geometry"] = _GEOMETRY_TOKENS[word]
        elif word in _FLAGS:
            name, value = _FLAGS[word]
            values[name] = value
        elif word in weight_functions:
            values["weight_function"] = word
        elif word in _VALUED:
            if i + 1 >= len(tokens):
                raise ValueError(f"'{token}' on the solver line needs a value")
            name, read = _VALUED[word]
            values[name] = read(token, tokens[i + 1])
            i += 1
        else:
            unused.append(token)
        i += 1
    return FitOptions(**values), unused
