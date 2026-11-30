"""Parse matrices printed in RSPt ``out`` files."""

import numpy as np


def parse_matrices(out_file="out", search_phrase="Local hamiltonian", prefix="."):
    """Extract labelled complex matrices from an RSPt ``out`` file.

    RSPt prints matrices as a label line containing ``search_phrase``,
    followed by a real block and an imaginary block of whitespace-separated
    numbers.

    Parameters
    ----------
    out_file : str, default "out"
        Name of the RSPt output file.
    search_phrase : str, default "Local hamiltonian"
        Phrase identifying the matrices to extract; the cluster label is
        taken as the second word on the matching line.
    prefix : str, default "."
        Directory holding the output file.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from cluster label to complex matrix.
    """
    labels = []
    matrices = []
    with open(f"{prefix}/{out_file}", "r") as f:
        it = iter(f)
        for line in it:
            if search_phrase not in line:
                continue
            labels.append(line.split()[1])
            cursor = line
            while "real" not in cursor.lower():
                cursor = next(it)
            cursor = next(it)
            real_rows = []
            while "imag" not in cursor.lower():
                real_rows.append([float(num) for num in cursor.split()])
                cursor = next(it)
            imag_rows = []
            for _ in range(len(real_rows)):
                cursor = next(it)
                imag_rows.append([float(num) for num in cursor.split()])
            matrices.append(np.array(real_rows) + 1j * np.array(imag_rows))

    return dict(zip(labels, matrices))


def parse_fermi_energy(out_file="out", prefix="."):
    """Extract the Fermi energy from an RSPt ``out`` file.

    RSPt prints ``fermi energy =  6.7596104733184E-01`` once per SCF cycle; the **last**
    occurrence is the converged one, so that is the one returned.

    The value matters because RSPt's printed ``Local hamiltonian`` is an *absolute* energy
    while the hybridization function it is combined with is written on a mesh whose zero is
    the Fermi level. Subtracting it is what puts the impurity and bath blocks on one energy
    scale; without it the impurity level sits several eV above the entire bath.

    Parameters
    ----------
    out_file : str, default "out"
        Name of the RSPt output file.
    prefix : str, default "."
        Directory holding the output file.

    Returns
    -------
    float
        The Fermi energy, in whatever unit the file uses (Rydberg for a default RSPt run).

    Raises
    ------
    RuntimeError
        If the file contains no Fermi energy line.
    """
    value = None
    with open(f"{prefix}/{out_file}", "r") as f:
        for line in f:
            lowered = line.lower()
            if "fermi energy" not in lowered or "=" not in line:
                continue
            # Skip derived restatements such as "lda_efsave (fermi energy from lda):".
            if lowered.strip().startswith("fermi energy"):
                value = float(line.split("=", 1)[1].split()[0])

    if value is None:
        raise RuntimeError(
            f"Could not find a 'fermi energy =' line in {prefix}/{out_file}. "
            "It is needed to put the local Hamiltonian on the same energy zero as the "
            "hybridization function."
        )
    return value


def _normalized_cluster_label(label):
    """Strip RSPt's observable-output ``-obs`` suffix and case-fold a cluster label.

    RSPt labels the ``Local hamiltonian``/hybridization/pdos output for a cluster with an
    ``-obs`` suffix that never appears in the cluster's own ``green.inp`` definition (e.g.
    ``out`` says ``ID 0102010103-obs``, ``green.inp`` defines ``0102010103``). Both spellings
    name the same cluster, so matching must fold one onto the other.
    """
    stripped = label[: -len("-obs")] if label.lower().endswith("-obs") else label
    return stripped.lower()


def list_cluster_labels(inp_file="green.inp", prefix="."):
    """List every cluster label defined in a green.inp file, for a "cluster not found" message.

    Parameters
    ----------
    inp_file : str, default "green.inp"
        Name of the RSPt input file.
    prefix : str, default "."
        Directory holding the input file.

    Returns
    -------
    list[str]
        The cluster labels found, in file order. Empty if the file is missing or defines none.
    """
    try:
        with open(f"{prefix}/{inp_file}", "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return []

    labels = []
    for i in range(len(lines)):
        if not lines[i].strip().lower().startswith("cluster") or i + 1 >= len(lines):
            continue
        parsed_id = _parse_cluster_id(lines, i)
        if parsed_id:
            labels.append(parsed_id)
    return labels


def _parse_cluster_id(lines, i):
    """Parse the cluster label for the ``cluster`` block starting at line ``i``.

    Returns ``""`` if the block is malformed (no ``ntot`` on the following line).
    """
    ntot_line = lines[i + 1].strip()
    code_part = ntot_line.split("!")[0].split("#")[0].strip()
    words = code_part.split()
    if not words:
        return ""
    try:
        int(words[0])
    except ValueError:
        return ""

    for word in words[1:]:
        # RSPt's own "Id" keyword match is case-sensitive: a lowercase "idNi" in green.inp is
        # not honored by RSPt either, which silently falls back to its numeric cluster ID
        # instead (confirmed on impmod_tests/FCC_Ni/base -- "idNi" is defined, but RSPt's own
        # "out" labels the cluster "0102010103-obs", not "Ni-obs"). Matching case-insensitively
        # here would recognize a label RSPt itself does not, and break the match.
        if word.startswith("Id"):
            return word[2:]

    parsed_id = ""
    if i + 2 < len(lines):
        first_site_line = lines[i + 2].split("!")[0].split("#")[0]
        first_site_parts = first_site_line.split()
        if len(first_site_parts) >= 5:
            for x in first_site_parts[:5]:
                val = abs(int(x))
                parsed_id += f"{val:03d}" if val >= 100 else f"{val:02d}"
    return parsed_id


def parse_cluster_basis(cluster_label, inp_file="green.inp", prefix="."):
    """Parse green.inp to find the Cf flag, the basis index of every shell and the ``Irr`` tokens of a cluster.

    Parameters
    ----------
    cluster_label : str
        The label of the cluster to check.
    inp_file : str, default "green.inp"
        Name of the RSPt input file.
    prefix : str, default "."
        Directory holding the input file.

    Returns
    -------
    tuple[bool, list[tuple[int, int]], list[str]] or None
        ``(has_cf_flag, shells, irr_labels)`` for the matched cluster. ``has_cf_flag`` is True
        if the data is in the CF basis. ``shells`` holds ``(l, basis_tag)`` for each site line
        of the cluster, in file order. ``irr_labels`` are the header tokens containing ``Irr``
        (case-sensitive, as in RSPt), in order; each names a custom projector file
        ``proj-<cluster>-<token>.inp`` and makes RSPt ignore the shells' basis indices.
        Returns ``None`` if the input file is missing or no cluster in
        it matches ``cluster_label`` -- deliberately *not* the same as a genuine "basis tag 0"
        match, since a caller must not treat an unresolved cluster as "already spherical".
    """
    try:
        with open(f"{prefix}/{inp_file}", "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return None

    target = _normalized_cluster_label(cluster_label)
    for i in range(len(lines)):
        if not lines[i].strip().lower().startswith("cluster") or i + 1 >= len(lines):
            continue

        words = lines[i + 1].split("!")[0].split("#")[0].split()
        if not words:
            continue
        try:
            ntot = int(words[0])
        except ValueError:
            continue

        if _normalized_cluster_label(_parse_cluster_id(lines, i)) != target:
            continue

        cfflag = any(word.lower() == "cf" for word in words[1:])
        irr_labels = [word for word in words[1:] if "Irr" in word]
        shells = []
        for j in range(ntot):
            if i + 2 + j >= len(lines):
                break
            site_parts = lines[i + 2 + j].split("!")[0].split("#")[0].split()
            # id(1) = type, id(2) = l, id(3) = e, id(4) = site/tail, id(5) = basis tag
            if len(site_parts) >= 5:
                try:
                    shells.append((int(site_parts[1]), int(site_parts[4])))
                except ValueError:
                    pass
        return cfflag, shells, irr_labels

    return None


def _projection_values(line):
    """Strip comments and split a proj-file line on whitespace and commas."""
    return line.split("!")[0].replace(",", " ").split()


def read_projection_file(path):
    """Read an RSPt custom projector file ``proj-<cluster>-<Irr token>.inp``.

    Parameters
    ----------
    path : str
        Path of the file.

    Returns
    -------
    set_sizes : list[int]
        Number of columns (both spins) of every orbital set in the file.
    entries : list[tuple[int, int, complex]]
        ``(i, j, value)`` with 1-based row ``i`` of the cluster's pre-basis and 1-based
        column ``j`` of this file. Reading stops at the first line with fewer than four
        values, which ends the data (a version-1 file's trailing quantum-number section is
        ignored).

    Raises
    ------
    ValueError
        For an unknown version, an odd set size, or unparsable data lines.
    """
    with open(path, "r") as f:
        lines = f.readlines()

    def fail(lineno, msg):
        raise ValueError(f"{path}, line {lineno}: {msg}")

    first = _projection_values(lines[0]) if lines else []
    if not first:
        fail(1, "empty file or header")
    try:
        if len(first) >= 3:  # legacy header: i msize nline
            set_sizes = [int(first[1])]
            start = 1
        else:
            version = int(first[0])
            start = 2
            set_sizes = [int(x) for x in _projection_values(lines[1])] if version in (0, 1) else []
    except (ValueError, IndexError) as exc:
        fail(1, f"cannot parse header: {exc}")
    if len(first) < 3 and version not in (0, 1):
        fail(1, f"unknown projection file version {version}")
    if any(s <= 0 or s % 2 for s in set_sizes):
        fail(start, f"orbital set sizes must be positive even numbers, got {set_sizes}")

    msize = sum(set_sizes)
    entries = []
    for lineno, line in enumerate(lines[start:], start=start + 1):
        values = _projection_values(line)
        if len(values) < 4:
            break
        try:
            i, j = int(values[0]), int(values[1])
            re, im = float(values[2]), float(values[3])
        except ValueError:
            fail(lineno, f"cannot parse projection entry {line.strip()!r}")
        if i < 1:
            fail(lineno, f"row index {i} must be positive")
        if not 1 <= j <= msize:
            fail(lineno, f"column index {j} outside 1..{msize}")
        entries.append((i, j, complex(re, im)))
    return set_sizes, entries


_OBSERVABLE_TITLES = {
    "Lz: (ml)": "ml",
    "Sz: (ms)": "ms",
    "S_spinaxis: (msaxis)": "msaxis",
    "L^+: (mlp)": "mlp",
    "S^+: (msp)": "msp",
}


def parse_observables(out_file="out", prefix="."):
    """Extract the observable matrices RSPt prints under ``verbose Observables``.

    Per cluster the dump holds ``Lz: (ml)``, ``Sz: (ms)``, ``S_spinaxis: (msaxis)``,
    ``L^+: (mlp)`` and ``S^+: (msp)``, followed, when ``observables Dxyz`` and/or ``Dpm`` is set in
    ``green.inp``, by the dipole components. All are in the cluster's correlated basis (the one of
    ``Local hamiltonian``) and in RSPt's global Cartesian frame.

    Returns
    -------
    dict[str, dict[str, np.ndarray]]
        ``{cluster: {"ml", "ms", "msaxis", "mlp", "msp", "dxyz", "dpm"}}``. ``dxyz`` is
        ``(3, n, n)`` ordered ``(Dx, Dy, Dz)`` and ``dpm`` is ``(3, n, n)`` ordered ``(Dp, Dm, Dz)``.
        Entries RSPt did not print are absent.
    """
    out = {}
    cluster = None
    dipole = None  # (key, [matrices]) while a dipole group is being read
    with open(f"{prefix}/{out_file}", "r") as f:
        lines = f.read().splitlines()

    def block(i):
        n = 0
        while "imag" not in lines[i + 2 + n].lower():
            n += 1
        real = [[float(x) for x in lines[i + 2 + r].split()] for r in range(n)]
        imag = [[float(x) for x in lines[i + 3 + n + r].split()] for r in range(n)]
        if any(len(row) != n for row in real + imag):
            raise ValueError(
                f"observable {lines[i].strip()!r} for cluster {cluster}: not a square {n}x{n} real+imaginary block"
            )
        return np.array(real) + 1j * np.array(imag)

    def flush():
        if dipole is not None and cluster is not None:
            if len(dipole[1]) != 3:
                raise ValueError(
                    f"cluster {cluster}: dipole group {dipole[0]} has {len(dipole[1])} components, expected 3"
                )
            out[cluster][dipole[0]] = np.array(dipole[1])

    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("Observables for cluster ID"):
            flush()
            dipole = None
            cluster = s.split()[-1]
            out[cluster] = {}
            continue
        if cluster is None or i + 1 >= len(lines) or "real part" not in lines[i + 1].lower():
            continue
        if s in _OBSERVABLE_TITLES:
            out[cluster][_OBSERVABLE_TITLES[s]] = block(i)
        elif s.startswith("(Dipole)") or (dipole is not None and s in ("Dy", "Dz", "Dm")):
            if s.startswith("(Dipole)"):
                flush()
                dipole = ("dxyz" if s.split()[-1] == "Dx" else "dpm", [])
            dipole[1].append(block(i))
    flush()
    return out
