"""The basis the impurity problem is solved in, chosen on the fitted model.

The fitting basis (:func:`rspt2spectra.h0.prepare_hyb_fit` with ``u_budget=False``) is chosen for
the finest block partition of the hybridization and the local Hamiltonian; the Coulomb tensor plays
no part in it.  The exact diagonalization cares about the interaction as well: how many terms the
rotated tensor has, and how the one-particle Hamiltonian of impurity *and* bath splits into blocks.
:func:`choose_ed_basis` picks an impurity rotation ``R`` (in the fitting basis) for that.

``R`` may be any unitary.  When it mixes orbitals of different fitting blocks, a bath orbital
fitted to one block couples to several impurity orbitals and the blocks of the solver Hamiltonian
merge; the cost key below sees that, so such a rotation only wins when the fitting basis itself is
too expensive in Coulomb terms.  The Coulomb budget ``max_u_densify`` is counted against RSPt's
native tensor and applies here only (the fit has none), so budgets never compound.

:func:`ed_basis_candidates` returns the short list a caller that *measures* the solver's cost compares
(the interface scores them with impurityModel's ground-state probe); :func:`choose_ed_basis` picks by
the proxy key below without measuring.

Candidates: ``R = I``; the rigid rotations of the named orbital shapes
(:func:`rspt2spectra.fit_basis._tier1_candidates`, for a single complete shell) fitted to the
model's hybridization and impurity Hamiltonian; and the Jacobi rotation restricted to the budget,
started from the best of them.  Cost key, smaller is better:

1. within the Coulomb budget (if no candidate is, the fewest terms);
2. the block partition of the full solver Hamiltonian (largest block, sum of squared sizes, more
   blocks), impurity and bath orbitals together;
3. fewer Coulomb terms;
4. less off-diagonal weight in the impurity Hamiltonian (5 % margin);
5. ``R = I`` on a tie.
"""

import numpy as np
from scipy.sparse.csgraph import connected_components

from .fit_basis import (
    _align_columns,
    _basis_stack,
    _joint_diagonalize,
    _partition_key,
    _shell_l,
    _tier1_candidates,
)
from .utils import _rotate_u4, count_u_terms

#: Couplings below this fraction of the largest element of the solver Hamiltonian are rounding
#: noise of the rotation: the truncation at ``symm_prec`` already happened in the fitting basis.
SOLVER_COUPLING_TOL = 1e-10


def model_hybridization(v, H_bath, w, eim):
    """``Delta(w) = v^dagger (w + i eim - H_bath)^{-1} v`` of the fitted bath (``v``: bath x impurity)."""
    e, U = np.linalg.eigh(H_bath)
    vb = np.conj(U.T) @ v  # bath eigenstates x impurity
    z = np.asarray(w)[:, None] + 1j * eim - e[None, :]
    return np.einsum("bi,wb,bj->wij", np.conj(vb), 1.0 / z, vb)


def solver_blocks(H_imp, v, H_bath, tol=SOLVER_COUPLING_TOL):
    """Blocks of the one-particle solver Hamiltonian ``[[H_imp, v^dagger], [v, H_bath]]``.

    Returns ``(impurity_blocks, sizes)``: the impurity orbitals of every block that has any (as
    lists of indices), and the sizes of all blocks counting impurity and bath orbitals.
    """
    n_imp = H_imp.shape[0]
    n_bath = H_bath.shape[0]
    full = np.zeros((n_imp + n_bath,) * 2, dtype=complex)
    full[:n_imp, :n_imp] = H_imp
    full[n_imp:, :n_imp] = v
    full[:n_imp, n_imp:] = np.conj(v.T)
    full[n_imp:, n_imp:] = H_bath
    scale = max(float(np.max(np.abs(full))), 1e-300)
    n_comp, labels = connected_components(np.abs(full) > tol * scale, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    imp_labels = labels[:n_imp]
    blocks = [list(np.flatnonzero(imp_labels == c)) for c in np.unique(imp_labels)]
    blocks.sort(key=lambda b: b[0])
    return blocks, [int(s) for s in sizes]


def _off_weight(H):
    return float(np.sum(np.abs(H) ** 2) - np.sum(np.abs(np.diag(H)) ** 2))


def _budget(max_u_densify, n_ref, n):
    if max_u_densify is None or not np.isfinite(max_u_densify) or max_u_densify * n_ref >= n**4:
        return n**4
    return max(int(np.floor(max_u_densify * n_ref * (1 + 1e-12) + 1e-9)), n_ref)


def _evaluate(label, R, H_imp, v, H_bath, u4, budget):
    Hi = np.conj(R.T) @ H_imp @ R
    blocks, sizes = solver_blocks(Hi, v @ R, H_bath)
    terms = count_u_terms(_rotate_u4(u4, R))
    return {
        "shape": label,
        "R": R,
        "blocks": [[int(i) for i in b] for b in blocks],
        "sizes": sorted(sizes, reverse=True),
        "key": _partition_key(sizes),
        "terms": terms,
        "within": terms <= budget,
        "off": _off_weight(Hi),
    }


def proxy_better(c, b):
    """Return whether candidate ``c`` beats ``b`` in the proxy order of the module docstring."""
    if c["within"] != b["within"]:
        return c["within"]
    if not c["within"] and c["terms"] != b["terms"]:
        return c["terms"] < b["terms"]
    if c["key"] != b["key"]:
        return c["key"] < b["key"]
    if c["terms"] != b["terms"]:
        return c["terms"] < b["terms"]
    return c["off"] < 0.95 * b["off"]


def _searchable(to_spherical, n, w, eim, v):
    # A single complete shell only: several shells, or part of one, keep the fitting basis.
    return (
        to_spherical is not None
        and np.shape(to_spherical)[0] == n
        and _shell_l(to_spherical) is not None
        and w is not None
        and eim is not None
        and v.shape[0] > 0
    )


def ed_basis_candidates(
    H_imp,
    v,
    H_bath,
    u4,
    *,
    to_spherical=None,
    w=None,
    eim=None,
    x_lim=None,
    max_u_densify=2.0,
    max_u_ceiling=4.0,
    u_terms_reference=None,
    tol=1e-6,
    max_candidates=6,
):
    """Return the impurity rotations worth comparing by what they cost the solver, best proxy first.

    For a caller that measures the cost (the solve's own ground state, say) instead of trusting the
    proxy key of :func:`choose_ed_basis`.  Returns a list of dicts with ``shape`` (label), ``R``
    (unitary, columns are solver orbitals in the fitting orbitals), ``blocks`` (impurity orbitals of
    each solver block), ``sizes`` (all block sizes, impurity and bath, descending), ``terms`` (Coulomb
    terms), ``within`` (inside the ``max_u_densify`` budget) and ``off``.  The fitting basis
    (``R = I``, shape ``"fitting basis"``) is always first.

    Candidates: the fitting basis; every named shape of
    :func:`rspt2spectra.fit_basis._tier1_candidates` up to ``max_u_ceiling`` times the reference terms
    (a sanity ceiling, not the budget: it only keeps out the dense generic rotations); the Jacobi
    rotation restricted to the ``max_u_densify`` budget (what :func:`choose_ed_basis` would pick) and
    the unrestricted one.  Duplicates (same partition, terms and off-diagonal weight) are dropped, and so
    is every candidate whose partition is coarser than the finest one found (the fitting basis is kept
    regardless); at most ``max_candidates`` are returned.  Ties on the partition are what a caller
    measures.
    """
    H_imp = np.asarray(H_imp, dtype=complex)
    v = np.asarray(v, dtype=complex)
    H_bath = np.asarray(H_bath, dtype=complex)
    n = H_imp.shape[0]
    n_ref = count_u_terms(u4) if u_terms_reference is None else int(u_terms_reference)
    budget = _budget(max_u_densify, n_ref, n)
    ceiling = max(_budget(max_u_ceiling, n_ref, n), budget)

    def evaluate(label, R):
        return _evaluate(label, R, H_imp, v, H_bath, u4, budget)

    fit = evaluate("fitting basis", np.eye(n, dtype=complex))
    found = []
    if _searchable(to_spherical, n, w, eim, v):
        hyb = model_hybridization(v, H_bath, w, eim)
        mats, window, mat = _basis_stack(hyb, H_imp, w, x_lim)
        for label, Q in _tier1_candidates(mats, window, mat, u4, to_spherical, ceiling, tol):
            found.append(evaluate(label, _align_columns(Q)))
        start = fit
        for c in found:
            if proxy_better(c, start):
                start = c
        Rj = _joint_diagonalize(mats, Q0=start["R"], u4=u4, budget=budget)
        found.append(evaluate("budgeted free rotation", _align_columns(Rj)))
        Rf = _joint_diagonalize(mats, Q0=start["R"])
        found.append(evaluate("free rotation", _align_columns(Rf)))
    found = [c for c in found if c["terms"] <= ceiling]

    def same(a, b):
        return (
            a["sizes"] == b["sizes"]
            and a["terms"] == b["terms"]
            and np.isclose(a["off"], b["off"], rtol=1e-6, atol=1e-12)
        )

    kept = [fit]
    for c in found:
        if any(same(c, k) for k in kept):
            continue
        kept.append(c)
    # Only the finest partition competes: a coarser one never beats it on what the solve pays (measured on
    # UO2, CoO, CeO2 and LMO, Dec 2026), and among the tied ones only a measurement tells them apart -- the
    # Coulomb term count does not (LMO: complex harmonics have 340 terms against 516, and cost 2.8x more).
    # The fitting basis stays whatever its partition: it is the reference the caller compares against.
    best_key = min(c["key"] for c in kept)
    pruned = [fit] + [c for c in kept[1:] if c["key"] == best_key]
    rest = pruned[1:]
    ordered = []
    while rest:
        best = rest[0]
        for c in rest[1:]:
            if proxy_better(c, best):
                best = c
        ordered.append(best)
        rest = [c for c in rest if c is not best]
    return [fit] + ordered[: max(int(max_candidates) - 1, 0)]


def choose_ed_basis(
    H_imp,
    v,
    H_bath,
    u4,
    *,
    to_spherical=None,
    w=None,
    eim=None,
    x_lim=None,
    max_u_densify=2.0,
    u_terms_reference=None,
    tol=1e-6,
    info=None,
):
    """Choose the impurity rotation the exact diagonalization works in, by the proxy key.

    Parameters
    ----------
    H_imp, v, H_bath : np.ndarray
        The fitted model in the fitting basis: impurity Hamiltonian ``(n, n)`` (already projected
        on the fitting blocks), hopping ``(n_bath, n)`` and bath Hamiltonian.
    u4 : np.ndarray
        The Coulomb tensor in the fitting basis.
    to_spherical : np.ndarray, optional
        Fitting orbitals -> complex spherical harmonics; enables the search (one complete shell only).
    w, eim, x_lim :
        Real-frequency mesh, broadening and fit window on which the model hybridization is
        compared.  Without ``w`` and ``eim`` (or without bath) nothing is searched: ``R = I``.
    max_u_densify : float
        Allowed growth of the Coulomb terms over ``u_terms_reference``.
    u_terms_reference : int, optional
        Terms of the native (RSPt) tensor; defaults to the terms of ``u4``.
    tol : float
        The partition tolerance the shape search ranks frames by (the fit's ``symm_prec``).
    info : dict, optional
        Filled with the choice: ``shape``, ``u_terms``, ``u_budget``, ``sizes`` (solver block
        sizes in the chosen basis), ``sizes_fit`` (in the fitting basis) and ``changed``.

    Returns
    -------
    R : np.ndarray
        Unitary ``(n, n)``: columns are the solver orbitals in the fitting orbitals.
    blocks : list of list of int
        Impurity orbitals of each block of the solver Hamiltonian in the solver basis.
    """
    H_imp = np.asarray(H_imp, dtype=complex)
    v = np.asarray(v, dtype=complex)
    H_bath = np.asarray(H_bath, dtype=complex)
    n = H_imp.shape[0]
    n_ref = count_u_terms(u4) if u_terms_reference is None else int(u_terms_reference)
    budget = _budget(max_u_densify, n_ref, n)

    def evaluate(label, R):
        return _evaluate(label, R, H_imp, v, H_bath, u4, budget)

    current = evaluate("fitting basis", np.eye(n, dtype=complex))
    best = current
    candidates = []
    if _searchable(to_spherical, n, w, eim, v):
        hyb = model_hybridization(v, H_bath, w, eim)
        mats, window, mat = _basis_stack(hyb, H_imp, w, x_lim)
        candidates = _tier1_candidates(mats, window, mat, u4, to_spherical, budget, tol)
        for label, Q in candidates:
            c = evaluate(label, _align_columns(Q))
            if proxy_better(c, best):
                best = c
        Rj = _joint_diagonalize(mats, Q0=best["R"], u4=u4, budget=budget)
        c = evaluate("budgeted free rotation", _align_columns(Rj))
        if proxy_better(c, best):
            best = c

    if info is not None:
        info.update(
            shape=best["shape"],
            u_terms=best["terms"],
            u_terms_fit=current["terms"],
            u_terms_reference=n_ref,
            u_budget=budget,
            sizes=best["sizes"],
            sizes_fit=current["sizes"],
            changed=best is not current,
            searched=[label for label, _ in candidates],
        )
    return best["R"], best["blocks"]
