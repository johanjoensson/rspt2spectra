"""The ED basis: an impurity rotation chosen on the fitted model, with the Coulomb budget."""

import numpy as np

from rspt2spectra import fit_basis
from rspt2spectra.ed_basis import choose_ed_basis, ed_basis_candidates, model_hybridization, solver_blocks
from rspt2spectra.utils import _rotate_u4, count_u_terms

L = 2
N = 2 * (2 * L + 1)


def _quadrupole_u4(l=L):
    """SO(3)-invariant quadrupole-quadrupole tensor (a Slater F2-like term) in the complex harmonics."""
    ops = [np.kron(np.eye(2), a) for a in fit_basis.build_angular_momentum_operators(l)]
    L2 = sum(a @ a for a in ops)
    U = np.zeros((N,) * 4, dtype=complex)
    for a in range(3):
        for b in range(3):
            Q = 0.5 * (ops[a] @ ops[b] + ops[b] @ ops[a]) - (a == b) * L2 / 3
            U += np.einsum("ik,jl->ijkl", Q, Q)
    return U


def _diagonal_model(seed=0, n_bath_per=2):
    """A model that is diagonal in the fitting basis: every orbital has its own bath states."""
    rng = np.random.default_rng(seed)
    eps = np.repeat(rng.uniform(-0.3, 0.3, N // 2), 2)[np.r_[0:N:2, 1:N:2]]  # spin degenerate
    H_imp = np.diag(eps).astype(complex)
    n_bath = n_bath_per * N
    v = np.zeros((n_bath, N), dtype=complex)
    e_bath = np.zeros(n_bath)
    for i in range(N):
        for k in range(n_bath_per):
            v[i * n_bath_per + k, i] = 0.1 + 0.05 * k + 0.01 * (i % (N // 2))
            e_bath[i * n_bath_per + k] = -0.6 + 0.4 * k + 0.02 * (i % (N // 2))
    return H_imp, v, np.diag(e_bath).astype(complex)


def _run(Q_fit, **kw):
    U_sph = _quadrupole_u4()
    H_imp, v, H_bath = _diagonal_model()
    w = np.linspace(-1.0, 0.5, 80)
    info = {}
    R, blocks = choose_ed_basis(
        H_imp,
        v,
        H_bath,
        _rotate_u4(U_sph, Q_fit),
        to_spherical=np.conj(Q_fit.T),
        w=w,
        eim=0.05,
        u_terms_reference=count_u_terms(U_sph),
        info=info,
        **kw,
    )
    return R, blocks, info, (H_imp, v, H_bath)


def test_named_fitting_basis_within_budget_is_kept():
    real = np.kron(np.eye(2), fit_basis.complex_to_real_harmonics_unitary(L))
    R, blocks, info, _ = _run(real)
    assert not info["changed"]
    assert np.allclose(R, np.eye(N))
    assert len(blocks) == N


def test_dense_fitting_basis_is_replaced_by_one_within_budget():
    rng = np.random.default_rng(4)
    G = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))[0]
    Q_fit = np.kron(np.eye(2), fit_basis.complex_to_real_harmonics_unitary(L) @ G)
    R, blocks, info, (H_imp, v, H_bath) = _run(Q_fit, max_u_densify=2.0)
    assert info["u_terms_fit"] > info["u_budget"]  # the fit basis itself is too dense
    assert info["changed"] and info["u_terms"] <= info["u_budget"]
    assert np.allclose(R.conj().T @ R, np.eye(N), atol=1e-10)
    # the reported blocks are those of the rotated solver Hamiltonian
    again, sizes = solver_blocks(R.conj().T @ H_imp @ R, v @ R, H_bath)
    assert again == blocks
    assert sorted(sizes, reverse=True) == info["sizes"]


def test_without_shell_information_nothing_is_searched():
    H_imp, v, H_bath = _diagonal_model()
    info = {}
    R, blocks = choose_ed_basis(H_imp, v, H_bath, _quadrupole_u4(), info=info)
    assert np.array_equal(R, np.eye(N))
    assert not info["changed"] and info["searched"] == []
    assert len(blocks) == N


def test_model_hybridization_is_diagonal_for_a_diagonal_model():
    _H_imp, v, H_bath = _diagonal_model()
    hyb = model_hybridization(v, H_bath, np.linspace(-1, 1, 7), 0.05)
    off = hyb - np.einsum("wii->wi", hyb)[:, :, None] * np.eye(N)
    assert np.max(np.abs(off)) == 0
    assert np.all(np.einsum("wii->wi", hyb).imag <= 0)


def _candidates(Q_fit, **kw):
    U_sph = _quadrupole_u4()
    H_imp, v, H_bath = _diagonal_model()
    return ed_basis_candidates(
        H_imp,
        v,
        H_bath,
        _rotate_u4(U_sph, Q_fit),
        to_spherical=np.conj(Q_fit.T),
        w=np.linspace(-1.0, 0.5, 80),
        eim=0.05,
        u_terms_reference=count_u_terms(U_sph),
        **kw,
    )


def test_candidates_start_with_the_fitting_basis_and_are_unitary():
    rng = np.random.default_rng(4)
    G = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))[0]
    Q_fit = np.kron(np.eye(2), fit_basis.complex_to_real_harmonics_unitary(L) @ G)
    cands = _candidates(Q_fit, max_u_densify=2.0)
    assert cands[0]["shape"] == "fitting basis"
    assert np.allclose(cands[0]["R"], np.eye(N))
    for c in cands:
        assert np.allclose(c["R"].conj().T @ c["R"], np.eye(N), atol=1e-10)


def test_candidates_share_the_finest_partition_and_respect_the_cap():
    rng = np.random.default_rng(4)
    G = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))[0]
    Q_fit = np.kron(np.eye(2), fit_basis.complex_to_real_harmonics_unitary(L) @ G)
    cands = _candidates(Q_fit, max_u_densify=2.0)
    best = min(c["key"] for c in cands)
    assert all(c["key"] == best for c in cands[1:])
    assert len(_candidates(Q_fit, max_u_densify=2.0, max_candidates=2)) <= 2


def test_candidates_include_shapes_over_the_budget():
    """The budget only ranks in the proxy choice: a candidate over it is still offered for measurement."""
    real = np.kron(np.eye(2), fit_basis.complex_to_real_harmonics_unitary(L))
    tight = _candidates(real, max_u_densify=1.0, max_u_ceiling=10.0, max_candidates=10)
    assert any(not c["within"] for c in tight)
