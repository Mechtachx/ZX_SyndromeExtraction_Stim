"""Encoded state preparation, memory experiment, sampling, decoding and evaluation."""
from dataclasses import dataclass
import numpy as np
import stim
from .codes import CSSCode, ColorCode, gf2_rref
from .syndrome import SEAlgorithm, ancillas


def _basis(basis):
    if basis not in ('X', 'Z'):
        raise ValueError("basis must be 'X' or 'Z'")


def prepare_state(code: CSSCode, basis='Z') -> stim.Circuit:
    """Prepare all logical zeros (Z memory) or all logical pluses (X memory).

    For Z: uniform superposition over row(Hx). For X: uniform
    superposition over row(Hz), then transversal physical H. RREF makes
    the systematic linear-map encoder work for arbitrary pivot columns.
    No state-preparation noise is applied in this example.
    """
    _basis(basis)
    code.validate()
    matrix = code.Hx if basis == 'Z' else code.Hz
    reduced, pivots = gf2_rref(matrix)
    data = list(range(code.n))
    c = stim.Circuit()
    c.append('R', data)
    if pivots:
        c.append('H', pivots)
    free = sorted(set(data) - set(pivots))
    for i, control in enumerate(pivots):
        for target in free:
            if reduced[i, target]:
                c.append('CX', [control, target])
    if basis == 'X':
        c.append('H', data)
    return c


def pauli_string(row, letter, size=None):
    chars = ['_'] * (len(row) if size is None else size)
    for i in np.flatnonzero(row):
        chars[int(i)] = letter
    return stim.PauliString(''.join(chars))


def verify_preparation(code, basis='Z'):
    sim = stim.TableauSimulator()
    sim.do(prepare_state(code, basis))
    ops = [pauli_string(row, 'X') for row in code.Hx]
    ops += [pauli_string(row, 'Z') for row in code.Hz]
    ops += [pauli_string(row, basis) for row in (code.Lx if basis == 'X' else code.Lz)]
    if any(sim.peek_observable_expectation(op) != 1 for op in ops):
        raise AssertionError('Prepared state is not the expected logical state')


def expected_syndrome(code, q=None, pauli='I'):
    ex, ez = np.zeros(code.n, dtype=np.uint8), np.zeros(code.n, dtype=np.uint8)
    if q is not None:
        if not 0 <= q < code.n or pauli not in ('I', 'X', 'Y', 'Z'):
            raise ValueError('Invalid single-qubit Pauli error')
        ex[q], ez[q] = pauli in ('X', 'Y'), pauli in ('Z', 'Y')
    return np.concatenate((code.Hx @ ez % 2, code.Hz @ ex % 2))


def verify_round(code, algorithm):
    """Smoke test: both memory bases, no error and every single-qubit Pauli.

    Also checks the corresponding logical observables after the measurement.
    This is a regression test, not a proof of general fault tolerance.
    """
    se = algorithm.build_round(code)
    if se.num_measurements != code.m or se.num_detectors or se.num_observables:
        raise ValueError('SE round violates measurement contract')
    count = 0
    for basis in ('X', 'Z'):
        verify_preparation(code, basis)
        logical = code.Lx if basis == 'X' else code.Lz
        cases = [(None, 'I')] + [(q, p) for q in range(code.n) for p in ('X', 'Y', 'Z')]
        for q, p in cases:
            c = prepare_state(code, basis)
            if q is not None:
                c.append(p, [q])
            c += se
            expected = expected_syndrome(code, q, p)
            measured = c.compile_sampler().sample(4)
            if not np.all(measured == expected):
                raise AssertionError((algorithm.name, basis, q, p, measured, expected))
            sim = stim.TableauSimulator()
            sim.do(c)
            for row in logical:
                flips = q is not None and row[q] and p not in ('I', basis)
                op = pauli_string(row, basis, c.num_qubits)
                if sim.peek_observable_expectation(op) != ( -1 if flips else 1):
                    raise AssertionError('Unexpected logical observable after SE')
            count += 1
    return count


def _rec(c, absolute_indices):
    return [stim.target_rec(int(j - c.num_measurements)) for j in absolute_indices]


def build_memory(code: CSSCode, preparation: stim.Circuit, algorithm: SEAlgorithm,
                 basis='Z', rounds=3, p=0.0) -> stim.Circuit:
    """Ideal preparation/readout, noisy repeated SE, deterministic boundaries."""
    _basis(basis)
    code.validate()
    if not isinstance(rounds, int) or rounds < 1 or code.k < 1 or code.m < 1:
        raise ValueError('Requires positive rounds, at least one logical qubit and one check')
    if preparation.num_measurements or preparation.num_qubits != code.n:
        raise ValueError('Preparation must act on n data qubits without measurements')
    se = algorithm.build_round(code, p=p)
    if se.num_measurements != code.m or se.num_detectors or se.num_observables:
        raise ValueError('SE round violates measurement contract')
    c = stim.Circuit()
    if isinstance(code, ColorCode):
        for q, xy in enumerate(code.data_coords):
            c.append('QUBIT_COORDS', [q], xy)
        # The built-in algorithms share this ancilla allocation. Do not
        # impose coordinates on arbitrary custom implementations.
        from .syndrome import GreedySE, TriangularColorSE
        if type(algorithm) in (GreedySE, TriangularColorSE):
            xa, za = ancillas(code)
            for i, (fx, fy) in enumerate(code.face_coords):
                c.append('QUBIT_COORDS', [xa[i]], [fx+1, fy])
                c.append('QUBIT_COORDS', [za[i]], [fx-1, fy])
    c += preparation
    c.append('TICK')
    previous = None
    for t in range(rounds):
        start = c.num_measurements
        c += se
        current = list(range(start, start + code.m))
        for i, j in enumerate(current):
            indices = [j] if previous is None else [previous[i], j]
            c.append('DETECTOR', _rec(c, indices), [i, t])
        previous = current
    start = c.num_measurements
    c.append('MX' if basis == 'X' else 'M', list(range(code.n)))
    final = list(range(start, start + code.n))
    checks = code.Hx if basis == 'X' else code.Hz
    offset = 0 if basis == 'X' else code.m_x
    for i, row in enumerate(checks):
        indices = [previous[offset+i]] + [final[q] for q in np.flatnonzero(row)]
        c.append('DETECTOR', _rec(c, indices), [offset+i, rounds])
    for i, row in enumerate(code.Lx if basis == 'X' else code.Lz):
        c.append('OBSERVABLE_INCLUDE', _rec(c, [final[q] for q in np.flatnonzero(row)]), i)
    return c


@dataclass
class SimulationResult:
    measurements: np.ndarray
    detectors: np.ndarray
    observables: np.ndarray
    dem: stim.DetectorErrorModel


def simulate(circuit, shots=1000, seed=None):
    """Sample raw measurements, then convert the SAME shots to detectors/observables."""
    if not isinstance(shots, int) or shots < 1:
        raise ValueError('shots must be a positive integer')
    dem = circuit.detector_error_model(decompose_errors=False)
    raw = circuit.compile_sampler(seed=seed).sample(shots=shots)
    ds, obs = circuit.compile_m2d_converter().convert(measurements=raw, separate_observables=True)
    return SimulationResult(raw, ds, obs, dem)


def decode(dem, detectors, max_bp_iters=20):
    """BP+OSD predicts logical observable flips; it never sees actual observables."""
    detectors = np.asarray(detectors, dtype=bool)
    if detectors.ndim != 2 or detectors.shape[1] != dem.num_detectors:
        raise ValueError('Detector batch shape does not match DEM')
    if dem.num_errors == 0:
        if detectors.any():
            raise ValueError('Nonzero detector events with an empty error model')
        return np.zeros((len(detectors), dem.num_observables), dtype=bool)
    from stimbposd import BPOSD
    decoder = BPOSD(dem, max_bp_iters=max_bp_iters)
    result = np.asarray(decoder.decode_batch(detectors), dtype=bool)
    if result.shape != (len(detectors), dem.num_observables):
        raise ValueError(f'Unexpected decoder output shape {result.shape}')
    return result


def evaluate(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 2 or actual.shape != predicted.shape or not len(actual):
        raise ValueError('Expected matching nonempty 2D observable batches')
    failures = np.any(actual != predicted, axis=1)
    return {'shots': len(failures), 'logical_failures': int(failures.sum()),
            'logical_error_rate': float(failures.mean())}
