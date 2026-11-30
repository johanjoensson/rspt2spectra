"""Candidate frames for the shell rotation from the symmetry of the operators, and their refinement.

Ported from the ``rspt_euler_blocks`` script (Majorana constellations, partition refinement), rebuilt
on rspt2spectra's conventions: the shell rotation is ``D(theta) = D_spin (x) D_l`` on [spin down,
spin up] x ``m`` (:func:`rspt2spectra.fit_basis._zyz_shell_rotation`) and a matrix ``M`` becomes
``D^dagger M D`` in the rotated frame.

Method
------
Every operator on the shell splits into irreducible tensor parts of the rotation group.  The
rank-``K`` part is a vector of ``2K + 1`` coefficients, and its *Majorana constellation* -- ``2K``
directions -- rotates rigidly with the frame.  A rotation axis of the operators is therefore a
rotation axis of the finite point set: it passes through a point, through the midpoint of two
points or is the normal of a circle of points.  Those directions (and, for the second axis, the
projections and in-plane bisectors of the points) give a small set of frames among which every
symmetry-adapted frame is found exactly, without optimisation.  :func:`refine_partition` then
polishes a frame for a given block partition by least squares on the couplings between blocks
(Levenberg--Marquardt, analytic Jacobian), which converges quadratically to exact blocks and
handles distorted shells, where the answer is the best frame found rather than a proven optimum.

Vector convention: with ``R(theta) = Rz(alpha) Ry(beta) Rz(gamma)`` (the standard cartesian
rotations), ``D(theta)^dagger (n . J) D(theta) = (R^T n) . J``.  So the frame whose local axes are
the columns of ``R`` brings the direction ``R[:, 2]`` of the operators onto the local z axis.
"""

import itertools
import math

import numpy as np
from scipy.optimize import least_squares, minimize

# ---------------------------------------------------------------------------
# Generators and the vector form of the rotation
# ---------------------------------------------------------------------------


def _angular_momentum(two_j):
    """``(Jx, Jy, Jz)`` for angular momentum ``j = two_j / 2`` on ``m = -j..j`` (the ordering of ``_zyz_matrix``)."""
    j = two_j / 2
    m = np.arange(-two_j, two_j + 1, 2) / 2
    n = two_j + 1
    Jp = np.zeros((n, n), dtype=complex)
    for i in range(n - 1):
        Jp[i + 1, i] = math.sqrt(j * (j + 1) - m[i] * (m[i] + 1))
    Jm = Jp.conj().T
    return 0.5 * (Jp + Jm), -0.5j * (Jp - Jm), np.diag(m).astype(complex)


def rotation_generators(l, mode):
    """Return the generators ``(Jx, Jy, Jz)`` on the ``2(2l+1)`` shell whose exponential is ``_zyz_shell_rotation``.

    ``mode``: ``"orbital"`` (``1 (x) L``: the spin is not rotated), ``"spin"`` (``S (x) 1``) or
    ``"tied"`` (``J = L + S``, the frame of the spin-coupled shapes).
    """
    L = _angular_momentum(2 * l)
    S = _angular_momentum(1)
    n = 2 * l + 1
    I2, In = np.eye(2), np.eye(n)
    orb = [np.kron(I2, a) for a in L]
    spin = [np.kron(s, In) for s in S]
    if mode == "orbital":
        return orb
    if mode == "spin":
        return spin
    if mode == "tied":
        return [a + b for a, b in zip(orb, spin)]
    raise ValueError(f"unknown generator mode {mode!r}")


def Rz(t):
    """Return the cartesian rotation about z by ``t``."""
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Ry(t):
    """Return the cartesian rotation about y by ``t``."""
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def axes_of(angles):
    """``R(theta) = Rz(alpha) Ry(beta) Rz(gamma)``: its columns are the local axes in the input frame."""
    a, b, g = (float(x) for x in angles[:3])
    return Rz(a) @ Ry(b) @ Rz(g)


def angles_from_axes(R):
    """ZYZ angles ``theta`` with ``axes_of(theta) == R`` for a proper rotation ``R``."""
    R = np.asarray(R, dtype=float)
    cb = max(-1.0, min(1.0, R[2, 2]))
    b = math.acos(cb)
    if math.sin(b) > 1e-9:
        a = math.atan2(R[1, 2], R[0, 2])
        g = math.atan2(R[2, 1], -R[2, 0])
    elif cb > 0:  # Rz(a + g)
        a, g = math.atan2(R[1, 0], R[0, 0]), 0.0
    else:  # Rz(a) Ry(pi) Rz(g) = Rz(a - g) Ry(pi) = [[-c, -s, 0], [-s, c, 0], [0, 0, -1]]
        a, g = math.atan2(-R[1, 0], -R[0, 0]), 0.0
    return np.array([a, b, g])


def frame_from_axes(z, x):
    """Angles of the right-handed frame with local axes ``x``, ``z x x``, ``z`` (``x`` is made perpendicular)."""
    z = np.asarray(z, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x, dtype=float)
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return angles_from_axes(np.column_stack([x, y, z]))


def rotation_distance(x, y):
    """Rotation angle between two frames (orbital angles; spin angles, if any, compared the same way)."""
    out = 0.0
    for off in range(0, min(len(x), len(y)), 3):
        R = axes_of(x[off : off + 3]).T @ axes_of(y[off : off + 3])
        out = max(out, math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    return out


# ---------------------------------------------------------------------------
# Irreducible tensors and Majorana constellations
# ---------------------------------------------------------------------------


class TensorDecomposition:
    """Irreducible tensor operators ``X^(c)_q`` of the rotation group generated by ``J`` (ported).

    The rank-``K`` operators (copy ``c``, ``q = -K..K``) are built from the highest-weight
    operators of ``ad_J`` and the lowering ladder, which gives the standard (Condon--Shortley)
    basis with respect to these generators.
    """

    # shared on purpose: one decomposition per (l, mode)
    _cache: dict = {}  # noqa: RUF012

    def __new__(cls, l, mode):
        """Return the cached decomposition for ``(l, mode)``."""
        key = (l, mode)
        if key not in cls._cache:
            obj = super().__new__(cls)
            obj._build(rotation_generators(l, mode))
            cls._cache[key] = obj
        return cls._cache[key]

    def _build(self, J):
        N = J[0].shape[0]
        eye = np.eye(N)
        ad = [np.kron(j, eye) - np.kron(eye, j.T) for j in J]  # vec(J X - X J), C order
        adz, adp, adm = ad[2], ad[0] + 1j * ad[1], ad[0] - 1j * ad[1]
        w, V = np.linalg.eigh(0.5 * (adz + adz.conj().T))
        self.ranks = {}
        for K in range(1, round(w.max()) + 1):
            B = V[:, np.abs(w - K) < 1e-6]
            if B.shape[1] == 0:
                continue
            _, s, vh = np.linalg.svd(adp @ B)
            null = vh[int(np.sum(s > 1e-8)) :].conj().T
            copies = []
            for c in range(null.shape[1]):
                X = B @ null[:, c]
                X = X / np.linalg.norm(X)
                Xs = {K: X}
                for q in range(K, -K, -1):
                    Xs[q - 1] = adm @ Xs[q] / math.sqrt((K + q) * (K - q + 1))
                copies.append(np.array([Xs[q] for q in range(-K, K + 1)]).conj())
            if copies:
                self.ranks[K] = np.array(copies)  # (copies, 2K+1, N*N)

    def coefficients(self, S):
        """``{K: array (copies, 2K+1)}`` of an operator ``S``."""
        v = np.asarray(S).reshape(-1)
        return {K: X @ v for K, X in self.ranks.items()}


def majorana_points(c):
    """Return the ``2K`` directions of the Majorana constellation of a rank-``K`` coefficient vector (``q = -K..K``)."""
    K = (len(c) - 1) // 2
    coef = np.array(
        [math.sqrt(math.comb(2 * K, K + q)) * c[q + K] for q in range(-K, K + 1)]
    )
    big = np.max(np.abs(coef))
    if big == 0:
        return []
    nz = np.nonzero(np.abs(coef) > 1e-10 * big)[0]
    pts = [np.array([0.0, 0.0, -1.0])] * int(nz[0])  # roots at infinity
    trimmed = coef[nz[0] :].copy()
    trimmed[np.abs(trimmed) <= 1e-10 * big] = 0
    for w in np.roots(trimmed):
        th = 2 * math.atan(abs(w))
        ph = -float(np.angle(w))
        pts.append(
            np.array(
                [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
            )
        )
    return pts


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else None


def _merge_axes(vectors, tol):
    """Return the unique axes (up to sign); clustered directions are averaged (multiple roots)."""
    groups = []
    for v in vectors:
        if v is None:
            continue
        for g in groups:
            if abs(abs(float(g[0] @ v)) - 1) < tol:
                g.append(v if g[0] @ v > 0 else -v)
                break
        else:
            groups.append([v])
    return [_unit(np.sum(g, axis=0)) for g in groups]


def _canon_rows(V):
    """Rows normalised and sign-fixed (largest component positive), for de-duplication of axes."""
    V = V / np.linalg.norm(V, axis=1)[:, None]
    idx = np.argmax(np.abs(np.round(V, 6)) + 1e-9 * np.arange(3)[None, ::-1], axis=1)
    s = np.sign(V[np.arange(len(V)), idx])
    s[s == 0] = 1
    return V * s[:, None]


def _unique_rows(V, decimals=9):
    if len(V) == 0:
        return V
    _, idx = np.unique(np.round(V, decimals), axis=0, return_index=True)
    return V[np.sort(idx)]


#: Components of the operator set below this fraction of the strongest carry no symmetry information.
_COMPONENT_REL = 1e-3
#: At most this many principal components of the operator set enter the constellation.
_MAX_COMPONENTS = 6
#: At most this many distinct point directions are paired into axis candidates.
_MAX_POINT_AXES = 24
#: At most this many constellation points (strongest parts first) give second-axis candidates.
_MAX_POINTS = 48
#: At most this many second axes per first axis, and frames in all (a shape with symmetry needs few;
#: a generic one only needs good starts for the refinement).
_MAX_X_PER_Z = 8
_MAX_FRAMES = 600
_MAX_AXES = 120
#: Bisectors of point pairs only for small constellations (pairs grow quadratically).
_MAX_BISECTED = 48


def _principal_components(mats):
    """Traceless principal components of a Hermitian stack, strongest first (Frobenius-orthogonal)."""
    mats = np.asarray(mats, dtype=complex)
    if mats.ndim == 2:
        mats = mats[None]
    n = mats.shape[-1]
    tr = np.einsum("mii->m", mats).real / n
    M0 = mats - tr[:, None, None] * np.eye(n)
    gram = np.einsum("mij,nji->mn", M0, M0).real
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(-evals)
    evals, evecs = evals[order], evecs[:, order]
    if evals[0] <= 0:
        return []
    keep = evals > (_COMPONENT_REL**2) * evals[0]
    comps = np.einsum("mk,mij->kij", evecs[:, keep], M0)
    return list(comps[:_MAX_COMPONENTS])


def constellation(mats, l, mode, rel_tol=1e-6):
    """Majorana points of all rank >= 1 parts of the operators in ``mats`` (input frame), strongest first."""
    td = TensorDecomposition(l, mode)
    comps = []
    for S in _principal_components(mats):
        for K, cs in td.coefficients(S).items():
            comps += [(K, c) for c in cs]
    norms = [float(np.linalg.norm(c)) for _, c in comps]
    big = max(norms, default=0.0)
    pts = []
    for (_K, c), nc in sorted(zip(comps, norms), key=lambda t: -t[1]):
        if nc > rel_tol * big:
            pts += majorana_points(c)
    return pts


def symmetry_frames(pts, phi_period=math.pi / 2, pair_tol=0.02, max_triples=24):
    """Candidate frames (ZYZ angles) built from a point constellation (ported ``symmetry_frames``).

    The candidate z axes are the points, sums/differences and cross products of pairs (these include
    the principal axes of every rank-2 part) and the normals of triples, plus the input axes.  For
    each z axis the candidate x axes are the other candidates perpendicular to it, the projections
    of the points and the bisectors of pairs of points at (nearly) equal height.  ``phi_period`` is
    the rotation about z that only relabels the orbitals of the shape (``pi/2`` for real and cubic
    harmonics, ``0`` when every rotation about z is a phase, ``2 pi`` when none is): x axes are
    taken modulo it.
    """
    P = np.array(
        [v for v in _merge_axes([_unit(p) for p in pts], 3e-3) if v is not None]
    ).reshape(-1, 3)
    P = P[:_MAX_POINT_AXES]
    full = np.array(pts[:_MAX_POINTS], dtype=float).reshape(-1, 3)
    cand = [P, np.eye(3)]
    if len(P) > 1:
        i, j = np.triu_indices(len(P), 1)
        cand += [P[i] + P[j], P[i] - P[j], np.cross(P[i], P[j])]
    if 3 <= len(full) <= max_triples:
        t = np.array(list(itertools.combinations(range(len(full)), 3)))
        cand.append(
            np.cross(full[t[:, 1]] - full[t[:, 0]], full[t[:, 2]] - full[t[:, 0]])
        )
    C = np.concatenate(cand)
    C = C[np.linalg.norm(C, axis=1) > 1e-8]
    axes = _unique_rows(_canon_rows(C))
    if len(axes) > _MAX_AXES:
        # in order of reliability (points, input axes, pairs, triples): an even spread of the list
        axes = axes[np.unique(np.linspace(0, len(axes) - 1, _MAX_AXES).astype(int))]
    signed = np.concatenate([full, -full]) if len(full) else np.zeros((0, 3))
    frames = []
    for z in axes:
        ref = (
            np.cross(z, [0.0, 0.0, 1.0])
            if abs(z[2]) < 0.9
            else np.cross(z, [1.0, 0.0, 0.0])
        )
        ref /= np.linalg.norm(ref)
        ref2 = np.cross(z, ref)
        if phi_period == 0:
            frames.append(frame_from_axes(z, ref))
            continue
        xs = [axes[np.abs(axes @ z) < 1e-6], np.eye(3)]
        h = signed @ z
        U = signed - h[:, None] * z
        ok = np.linalg.norm(U, axis=1) > 1e-6
        h, U = h[ok], U[ok] / np.linalg.norm(U[ok], axis=1)[:, None]
        xs.append(U)
        if 1 < len(U) <= _MAX_BISECTED:
            i, j = np.triu_indices(len(U), 1)
            sel = np.abs(np.abs(h[i]) - np.abs(h[j])) < pair_tol
            xs += [U[i[sel]] + U[j[sel]], U[i[sel]] - U[j[sel]]]
        X = np.concatenate(
            xs
        )  # in order of reliability: perpendicular axes, projections, bisectors
        good = np.linalg.norm(X - (X @ z)[:, None] * z, axis=1) > 1e-8
        phi = np.arctan2(X @ ref2, X @ ref)[good]
        if len(phi) == 0:
            phi = np.array([0.0])
        phi = np.mod(phi, phi_period)
        order = np.argsort(phi, kind="stable")
        chosen = []
        start = 0
        ps = phi[order]
        for k in range(
            1, len(ps) + 1
        ):  # clusters of (numerically) equal angles: keep the most reliable
            if k == len(ps) or ps[k] - ps[k - 1] > 1e-9:
                chosen.append(phi[order[start:k].min()])
                start = k
        if len(chosen) > 1 and phi_period - max(chosen) + min(chosen) <= 1e-9:
            chosen.remove(max(chosen))
        # most reliable first: the source order of the clusters (perpendicular axes, projections, bisectors)
        first = {c: int(np.flatnonzero(np.abs(phi - c) < 1e-12)[0]) for c in chosen}
        chosen.sort(key=lambda c: first[c])
        for f in chosen[:_MAX_X_PER_Z]:
            frames.append(frame_from_axes(z, math.cos(f) * ref + math.sin(f) * ref2))
    if len(frames) > _MAX_FRAMES:
        # the axes come in order of reliability (points, input axes, pairs, triples): keep an even
        # spread of the list rather than just its head, so every kind of axis is represented
        keep = np.unique(np.linspace(0, len(frames) - 1, _MAX_FRAMES).astype(int))
        frames = [frames[i] for i in keep]
    return frames


#: The regular ZYZ grid added to the symmetry frames: a shell without symmetry (a distorted one)
#: has no exact frame among them, and the refinement needs starts near every basin.  ``(na, nb, nc)``:
#: ``alpha`` and ``gamma`` in ``na``/``nc`` steps over ``2 pi``, ``beta`` in ``nb`` steps over ``[0, pi]``.
GRID = (6, 3, 6)


def euler_grid(grid=GRID):
    """Return a regular ZYZ grid (deterministic, ported from the script's ``--grid``)."""
    na, nb, nc = grid
    return [
        np.array([2 * math.pi * i / na, math.pi * j / nb, 2 * math.pi * k / nc])
        for i in range(na)
        for j in range(nb + 1)
        for k in range(nc)
        if not (j in (0, nb) and k > 0)  # at the poles only alpha +- gamma matters
    ]


def candidate_frames(
    mats_sph, l, n_par, tied, phi_period, max_spin_frames=8, grid=GRID
):
    """Frames (arrays of ``n_par`` ZYZ angles) for a shape, from the constellation of ``mats_sph``.

    ``n_par = 3``: one frame for the orbitals (and, if ``tied``, the spin); ``n_par = 6``: an
    orbital frame times a spin frame, the spin frames from the spin constellation (its rank-1
    points are the magnetisation axes).
    """
    mode = "tied" if tied else "orbital"
    orb = symmetry_frames(constellation(mats_sph, l, mode), phi_period=phi_period)
    orb = [np.zeros(3)] + orb + (euler_grid(grid) if grid else [])
    if n_par == 3:
        return orb
    spin_axes = symmetry_frames(constellation(mats_sph, l, "spin"), phi_period=0)
    spin = [np.zeros(3)]
    for s in spin_axes:
        if all(rotation_distance(s, t) > 1e-6 for t in spin):
            spin.append(s)
        if len(spin) >= max_spin_frames:
            break
    # the product stays within the frame budget of a single list: thin the orbital frames evenly
    cap = max(_MAX_FRAMES // len(spin), 1)
    if len(orb) > cap:
        orb = [orb[i] for i in np.unique(np.linspace(0, len(orb) - 1, cap).astype(int))]
    return [np.concatenate([o, s]) for s in spin for o in orb]


# ---------------------------------------------------------------------------
# Partitions and their refinement
# ---------------------------------------------------------------------------


def capped_partition(c, k):
    """Single-linkage partition of the coupling matrix ``c`` whose blocks have at most ``k`` orbitals.

    The edges are added strongest first until the next merge would exceed ``k`` (the partition at
    the threshold :func:`rspt2spectra.fit_basis._block_threshold` returns).
    """
    n = c.shape[0]
    rows, cols = np.triu_indices(n, 1)
    values = c[rows, cols]
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in np.argsort(-values, kind="stable"):
        ri, rj = find(rows[e]), find(cols[e])
        if ri == rj:
            continue
        if size[ri] + size[rj] > k:
            break
        parent[rj] = ri
        size[ri] += size[rj]
    _, labels = np.unique([find(i) for i in range(n)], return_inverse=True)
    return labels


def same_partition(a, b):
    """Whether two label arrays describe the same set of blocks."""

    def blocks(lab):
        return {tuple(np.flatnonzero(lab == i)) for i in np.unique(lab)}

    return blocks(a) == blocks(b)


class FrameModel:
    """The scaled matrices of one shape as a function of the frame, with analytic derivatives.

    ``mats`` (Hermitian or not, spherical frame) are compared in the basis ``D(theta) W``; each is
    divided by its scale, so that the inter-block residuals are the relative couplings the
    partition is judged on.
    """

    def __init__(self, l, W, tied, n_par, mats, scales):
        """Store the scaled matrices of the shape ``W``."""
        # fit_basis imports this module, so the import is deferred
        from .fit_basis import _zyz_matrix_and_grad  # noqa: PLC0415

        self._grad = _zyz_matrix_and_grad
        self.l, self.W, self.tied, self.n_par = (
            l,
            np.asarray(W, dtype=complex),
            tied,
            n_par,
        )
        self.mats = (
            np.asarray(mats, dtype=complex)
            / np.asarray(scales, dtype=float)[:, None, None]
        )

    def _D(self, theta):
        Do, dDo = self._grad(self.l, theta[:3])
        if self.tied:
            Ds, dDs = self._grad(0.5, theta[:3])
            D = np.kron(Ds, Do)
            dD = [np.kron(dDs[k], Do) + np.kron(Ds, dDo[k]) for k in range(3)]
        elif self.n_par == 6:
            Ds, dDs = self._grad(0.5, theta[3:6])
            D = np.kron(Ds, Do)
            dD = [np.kron(Ds, d) for d in dDo] + [np.kron(d, Do) for d in dDs]
        else:
            Ds = np.eye(2, dtype=complex)
            D = np.kron(Ds, Do)
            dD = [np.kron(Ds, d) for d in dDo]
        return D, dD

    def rotated(self, theta):
        """Return the matrices in the basis ``D(theta) W``."""
        D, _ = self._D(theta)
        Q = D @ self.W
        return np.conj(Q.T)[None] @ self.mats @ Q[None]

    def rotated_and_grad(self, theta):
        """Return the rotated matrices and their derivatives with respect to the angles."""
        D, dD = self._D(theta)
        Q = D @ self.W
        MQ = self.mats @ Q[None]
        A = np.conj(Q.T)[None] @ MQ
        dA = []
        for d in dD:
            dQ = d @ self.W
            X = np.conj(dQ.T)[None] @ MQ
            Y = np.conj(Q.T)[None] @ (self.mats @ dQ[None])
            dA.append(X + Y)
        return A, dA


def refine_partition(model, theta0, labels, maxiter=60):
    """Minimise the couplings between the blocks of a fixed partition (ported ``_refine``).

    Least squares on the inter-block matrix elements (Levenberg--Marquardt, analytic Jacobian),
    which converges quadratically to exact blocks; BFGS when there are fewer residuals than angles.
    """
    labels = np.asarray(labels)
    mask = labels[:, None] != labels[None, :]
    theta0 = np.asarray(theta0, dtype=float)
    if not np.any(mask):
        return theta0

    def resid(x):
        A = model.rotated(x)[:, mask]
        return np.concatenate([A.real.ravel(), A.imag.ravel()])

    def jac(x):
        _, dA = model.rotated_and_grad(x)
        return np.array(
            [
                np.concatenate([d[:, mask].real.ravel(), d[:, mask].imag.ravel()])
                for d in dA
            ]
        ).T

    if 2 * int(np.sum(mask)) * len(model.mats) >= len(theta0):
        try:
            res = least_squares(
                resid,
                theta0,
                jac=jac,
                method="lm",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=maxiter,
            )
            return res.x
        except ValueError:
            pass

    def f(x):
        A, dA = model.rotated_and_grad(x)
        Am = A[:, mask]
        return (
            float(np.sum(np.abs(Am) ** 2)),
            np.array(
                [2 * float(np.sum(np.real(np.conj(Am) * d[:, mask]))) for d in dA]
            ),
        )

    return minimize(
        f, theta0, jac=True, method="BFGS", options=dict(gtol=1e-15, maxiter=maxiter)
    ).x


#: Exponents of the minimax polish (continuation of a smooth p-norm towards the maximum).
_MINIMAX_POWERS = (8, 32, 128)


def minimax_polish(model, theta0, labels, score, maxiter=100):
    """Push the *largest* coupling between blocks down, starting from ``theta0``.

    The partition test looks at the largest relative coupling, which least squares on all of them
    does not minimise: near the threshold the two optima differ (LMO Mn8: 0.054 against 0.042).
    The maximum is approached by the p-norm ``(sum |a|^p)^(1/p)`` of the couplings between blocks,
    minimised by BFGS (analytic gradient) for growing ``p``.  The frame with the smallest
    ``score`` is kept.
    """
    labels = np.asarray(labels)
    mask = labels[:, None] != labels[None, :]
    x = np.asarray(theta0, dtype=float)
    best = (score(x), x.copy())
    if not np.any(mask):
        return best[1]
    m0 = max(float(np.max(np.abs(model.rotated(x)[:, mask]))), 1e-300)
    for p in _MINIMAX_POWERS:

        def f(t, p=p):
            A, dA = model.rotated_and_grad(t)
            a = A[:, mask]
            u = np.abs(a) / m0
            up = u**p
            S = float(np.sum(up))
            if S <= 0:
                return 0.0, np.zeros(len(t))
            # d|a| = Re(conj(a) da) / |a|;  d(S^(1/p)) = S^(1/p-1) sum u^(p-2) Re(conj(a) da) / m0^2
            wgt = np.where(u > 0, u ** (p - 2), 0.0) / m0**2
            grad = np.array(
                [float(np.sum(wgt * np.real(np.conj(a) * d[:, mask]))) for d in dA]
            )
            return m0 * S ** (1.0 / p), m0 * S ** (1.0 / p - 1.0) * grad

        x = minimize(
            f, x, jac=True, method="BFGS", options=dict(gtol=1e-8, maxiter=maxiter)
        ).x
        s = score(x)
        if s < best[0]:
            best = (s, x.copy())
    return best[1]


def alternate(model, coupling, theta0, labels, score, n_iter=6, tol=None):
    """Refine the frame for a partition, re-partition (same largest block) and repeat (ported ``_alternate``).

    ``coupling(theta)`` is the coupling matrix the partition is read from and ``score(theta)`` the
    value to keep the best frame by (smaller is better).  With ``tol``, the start and the result are
    also polished towards the smallest *largest* coupling (:func:`minimax_polish`) when their score
    lies between ``tol`` and ``3 tol``: below it the partition is reached, far above it a polish
    (some 20 %) cannot reach it.
    """

    def worth_polishing(s):
        return tol is not None and tol < s < _POLISH_WINDOW * tol

    k = int(np.max(np.bincount(labels)))
    x = np.asarray(theta0, dtype=float)
    best = (score(x), x.copy(), labels)
    if worth_polishing(best[0]):
        y = minimax_polish(model, x, labels, score)
        s = score(y)
        if s < best[0]:
            best = (s, y.copy(), labels)
    for _ in range(n_iter):
        x = refine_partition(model, x, labels)
        s = score(x)
        if s < best[0]:
            best = (s, x.copy(), labels)
        new = capped_partition(coupling(x), k)
        if same_partition(new, labels):
            break
        labels = new
    if worth_polishing(best[0]):
        y = minimax_polish(model, best[1], best[2], score)
        s = score(y)
        if s < best[0]:
            best = (s, y.copy(), best[2])
    return best[1]


#: A frame is polished towards the minimax only when its score is below this many times ``tol``.
_POLISH_WINDOW = 3.0
