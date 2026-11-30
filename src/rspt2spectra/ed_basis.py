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
    """Choose the impurity rotation the exact diagonalization works in.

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
    if not np.isfinite(max_u_densify) or max_u_densify * n_ref >= n**4:
        budget = n**4
    else:
        budget = max(int(np.floor(max_u_densify * n_ref * (1 + 1e-12) + 1e-9)), n_ref)
    identity = np.eye(n, dtype=complex)

    def evaluate(label, R):
        Hi = np.conj(R.T) @ H_imp @ R
        blocks, sizes = solver_blocks(Hi, v @ R, H_bath)
        terms = count_u_terms(_rotate_u4(u4, R))
        return {
            "shape": label,
            "R": R,
            "blocks": blocks,
            "sizes": sizes,
            "key": _partition_key(sizes),
            "terms": terms,
            "within": terms <= budget,
            "off": _off_weight(Hi),
        }

    def better(c, b):
        if c["within"] != b["within"]:
            return c["within"]
        if not c["within"] and c["terms"] != b["terms"]:
            return c["terms"] < b["terms"]
        if c["key"] != b["key"]:
            return c["key"] < b["key"]
        if c["terms"] != b["terms"]:
            return c["terms"] < b["terms"]
        return c["off"] < 0.95 * b["off"]

    current = evaluate("fitting basis", identity)
    best = current
    candidates = []
    # A single complete shell only: several shells, or part of one, keep the fitting basis.
    searchable = (
        to_spherical is not None
        and np.shape(to_spherical)[0] == n
        and _shell_l(to_spherical) is not None
        and w is not None
        and eim is not None
    )
    if searchable and v.shape[0] > 0:
        hyb = model_hybridization(v, H_bath, w, eim)
        mats, window, mat = _basis_stack(hyb, H_imp, w, x_lim)
        candidates = _tier1_candidates(mats, window, mat, u4, to_spherical, budget, tol)
        for label, Q in candidates:
            c = evaluate(label, _align_columns(Q))
            if better(c, best):
                best = c
        Rj = _joint_diagonalize(mats, Q0=best["R"], u4=u4, budget=budget)
        c = evaluate("budgeted free rotation", _align_columns(Rj))
        if better(c, best):
            best = c

    if info is not None:
        info.update(
            shape=best["shape"],
            u_terms=best["terms"],
            u_terms_fit=current["terms"],
            u_terms_reference=n_ref,
            u_budget=budget,
            sizes=sorted(best["sizes"], reverse=True),
            sizes_fit=sorted(current["sizes"], reverse=True),
            changed=best is not current,
            searched=[label for label, _ in candidates],
        )
    return best["R"], best["blocks"]
