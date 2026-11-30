"""Symmetry-derived frames (Majorana constellations) and partition refinement, ported from rspt_euler."""

import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components

from rspt2spectra import frames as F
from rspt2spectra.fit_basis import (
    _cubic_f_harmonics,
    _cubic_field_operator,
    _zyz_shell_rotation,
    build_angular_momentum_operators,
    complex_to_real_harmonics_unitary,
)

RNG = np.random.default_rng(7)


def _herm(n):
    A = RNG.normal(size=(n, n)) + 1j * RNG.normal(size=(n, n))
    return A + A.conj().T


def _spin_diagonal(l):
    n = 2 * l + 1
    return np.kron(np.diag([1.0, 0.0]), _herm(n)) + np.kron(
        np.diag([0.0, 1.0]), _herm(n)
    )


def _n_blocks(A, tol=1e-9):
    return connected_components(np.abs(A) > tol * np.abs(A).max())[0]


@pytest.mark.parametrize("l", [1, 2, 3])
@pytest.mark.parametrize("mode", ["orbital", "tied"])
def test_generators_exponentiate_to_the_shell_rotation(l, mode):
    J = F.rotation_generators(l, mode)
    assert np.allclose(J[0] @ J[1] - J[1] @ J[0], 1j * J[2])
    th = np.array([0.3, 0.7, -1.1])
    D = expm(-1j * th[0] * J[2]) @ expm(-1j * th[1] * J[1]) @ expm(-1j * th[2] * J[2])
    D_ref = _zyz_shell_rotation(l, th, tied=(mode == "tied"))
    assert np.allclose(D, D_ref) or np.allclose(D, -D_ref)


def test_axes_round_trip_including_poles():
    for _ in range(100):
        th = np.array(
            [
                RNG.uniform(-np.pi, np.pi),
                RNG.uniform(0, np.pi),
                RNG.uniform(-np.pi, np.pi),
            ]
        )
        assert np.allclose(F.axes_of(F.angles_from_axes(F.axes_of(th))), F.axes_of(th))
    for th in ([0.4, 0.0, 0.2], [0.4, np.pi, 0.2]):
        assert np.allclose(F.axes_of(F.angles_from_axes(F.axes_of(th))), F.axes_of(th))


def test_vector_convention():
    """``D^dagger (n.L) D = (R^T n).L`` with ``R = axes_of(theta)``."""
    L = build_angular_momentum_operators(1)
    th = np.array([0.3, 0.7, -1.1])
    D = _zyz_shell_rotation(1, th)[:3, :3]
    n = np.array([0.2, -0.5, 0.8])
    lhs = D.conj().T @ sum(a * b for a, b in zip(n, L)) @ D
    m = F.axes_of(th).T @ n
    assert np.allclose(lhs, sum(a * b for a, b in zip(m, L)))


@pytest.mark.parametrize("l", [1, 2, 3])
@pytest.mark.parametrize("mode", ["orbital", "tied"])
def test_constellation_is_covariant(l, mode):
    M = _spin_diagonal(l) if mode == "orbital" else _herm(2 * (2 * l + 1))
    th = np.array([0.5, 1.2, -0.4])
    D = _zyz_shell_rotation(l, th, tied=(mode == "tied"))
    p0 = np.array(F.constellation(M, l, mode))
    p1 = np.array(F.constellation(D.conj().T @ M @ D, l, mode))
    q = p0 @ F.axes_of(th)  # rows R^T n
    assert len(p0) == len(p1) > 0
    assert max(np.min(np.linalg.norm(q - x, axis=1)) for x in p1) < 1e-8


def _d_field(name):
    l = 2
    Lx, Ly, Lz = build_angular_momentum_operators(l)
    cub = _cubic_field_operator(l)
    cub = cub / np.abs(cub).max()
    if name == "D4h":
        return cub + 0.3 * Lz @ Lz, 10
    if name == "D2h":
        return cub + 0.3 * Lz @ Lz + 0.1 * (Lx @ Lx - Ly @ Ly), 8
    n = np.ones(3) / math.sqrt(3)
    Ln = n[0] * Lx + n[1] * Ly + n[2] * Lz
    return (
        cub + 0.2 * Ln @ Ln,
        6,
    )  # trigonal: a1g alone, eg' with eg (real harmonics, z along C3)


@pytest.mark.parametrize("name", ["D4h", "D2h", "trigonal"])
def test_symmetry_frames_are_exact_without_refinement(name):
    l = 2
    h, want = _d_field(name)
    W = np.kron(np.eye(2), complex_to_real_harmonics_unitary(l))
    D = _zyz_shell_rotation(l, np.array([0.9, 1.1, -0.3]))
    M = D @ np.kron(np.eye(2), h) @ D.conj().T
    best = 0
    for th in F.candidate_frames(M[None], l, 3, False, math.pi / 2):
        Q = _zyz_shell_rotation(l, th) @ W
        best = max(best, _n_blocks(Q.conj().T @ M @ Q))
    assert best == want


def test_f_shell_cubic_frame():
    l = 3
    h = _cubic_field_operator(l)
    W = np.kron(np.eye(2), _cubic_f_harmonics())
    D = _zyz_shell_rotation(l, np.array([-0.7, 0.6, 1.3]))
    M = D @ np.kron(np.eye(2), h) @ D.conj().T
    ok = False
    for th in F.candidate_frames(M[None], l, 3, False, math.pi / 2):
        Q = _zyz_shell_rotation(l, th) @ W
        A = Q.conj().T @ M @ Q
        ok |= np.max(np.abs(A - np.diag(np.diag(A)))) < 1e-9 * np.abs(A).max()
    assert ok


def test_refinement_polishes_a_perturbed_frame_to_exact_blocks():
    l = 2
    h, _ = _d_field("D4h")
    W = np.kron(np.eye(2), complex_to_real_harmonics_unitary(l))
    th_true = np.array([0.9, 1.1, -0.3])
    D = _zyz_shell_rotation(l, th_true)
    M = D @ np.kron(np.eye(2), h) @ D.conj().T
    # the exact frame, then a nudge away from it
    exact = None
    for th in F.candidate_frames(M[None], l, 3, False, math.pi / 2):
        Q = _zyz_shell_rotation(l, th) @ W
        if _n_blocks(Q.conj().T @ M @ Q) == 10:
            exact = th
            break
    assert exact is not None
    start = exact + np.array([0.03, -0.02, 0.04])
    model = F.FrameModel(l, W, False, 3, M[None], np.array([1.0]))
    labels = np.arange(10)

    def off(theta):
        A = model.rotated(theta)[0]
        return np.max(np.abs(A - np.diag(np.diag(A))))

    assert off(start) > 1e-3
    x = F.refine_partition(model, start, labels)
    assert off(x) < 1e-10


def test_capped_partition_respects_the_size_cap():
    c = np.array(
        [[0, 5, 1, 0], [5, 0, 0, 0.5], [1, 0, 0, 4], [0, 0.5, 4, 0]], dtype=float
    )
    labels = F.capped_partition(c, 2)
    assert np.bincount(labels).max() == 2
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]
