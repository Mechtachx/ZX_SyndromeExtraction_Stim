"""Syndrome extraction algorithms and their shared bare-ancilla circuit builder."""
from abc import ABC, abstractmethod
from collections import Counter
import numpy as np
import stim
from .codes import CSSCode, ColorCode, DIRECTIONS


class SEAlgorithm(ABC):
    """One round, with data IDs 0..n-1 and X-check then Z-check readouts.

    Exactly code.m measurements, no DETECTOR/OBSERVABLE_INCLUDE annotations.
    Noiseless operation must measure the specified positive checks and preserve
    logical information. Each round initializes its own ancillas. p specifies
    the noise convention documented by the implementation.
    """
    name = 'SE algorithm'
    citation = ''

    @abstractmethod
    def build_round(self, code: CSSCode, p: float = 0.0) -> stim.Circuit:
        raise NotImplementedError


def ancillas(code):
    return list(range(code.n, code.n + code.m_x)), list(range(code.n + code.m_x, code.n + code.m))


def check_edges(code):
    xa, za = ancillas(code)
    x = [(xa[i], int(q)) for i, row in enumerate(code.Hx) for q in np.flatnonzero(row)]
    z = [(int(q), za[i]) for i, row in enumerate(code.Hz) for q in np.flatnonzero(row)]
    return x, z


def greedy_layers(edges):
    """First-fit edge coloring (same algorithm as the original Notebook)."""
    layers, occupied = [], []
    for edge in edges:
        endpoints = set(edge)
        for layer, used in zip(layers, occupied):
            if endpoints.isdisjoint(used):
                layer.append(edge)
                used.update(endpoints)
                break
        else:
            layers.append([edge])
            occupied.append(endpoints)
    return layers


def validate_layers(code, layers):
    """Validate the bare-ancilla schedule including interleaving correctness.

    Moving an X-check CX(a_x,q) past a Z-check CX(q,a_z) creates
    CX(a_x,a_z). An even number of X-before-Z shared interactions per
    check pair cancels that unwanted coupling, giving the separated circuit.
    """
    x, z = check_edges(code)
    if Counter(g for layer in layers for g in layer) != Counter(x + z):
        raise ValueError('Schedule must contain every required interaction exactly once')
    times = {}
    for t, layer in enumerate(layers):
        endpoints = [q for gate in layer for q in gate]
        if len(endpoints) != len(set(endpoints)):
            raise ValueError(f'Qubit conflict in layer {t + 1}')
        for edge in layer:
            times[edge] = t
    xa, za = ancillas(code)
    for i, a in enumerate(xa):
        for j, b in enumerate(za):
            shared = np.flatnonzero(code.Hx[i] & code.Hz[j])
            count = sum(times[(a, int(q))] < times[(int(q), b)] for q in shared)
            if count % 2:
                raise ValueError(f'Uncancelled X/Z ancilla coupling for checks {i}, {j}')


def _bare_round(code, layers, p):
    if not 0 <= p < 0.5:
        raise ValueError('p must be in [0, 0.5)')
    code.validate()
    validate_layers(code, layers)
    xa, za = ancillas(code)
    all_q = set(range(code.n + code.m))
    c = stim.Circuit()
    if xa:
        c.append('RX', xa)
        if p:
            c.append('Z_ERROR', xa, p)
    if za:
        c.append('R', za)
        if p:
            c.append('X_ERROR', za, p)
    c.append('TICK')
    for layer in layers:
        flat = [q for gate in layer for q in gate]
        if flat:
            c.append('CX', flat)
            if p:
                c.append('DEPOLARIZE2', flat, p)
        if p:
            idle = sorted(all_q - set(flat))
            if idle:
                c.append('DEPOLARIZE1', idle, p)
        c.append('TICK')
    if xa:
        if p:
            c.append('MX', xa, p)
        else:
            c.append('MX', xa)
    if za:
        if p:
            c.append('M', za, p)
        else:
            c.append('M', za)
    c.append('TICK')
    return c


class GreedySE(SEAlgorithm):
    """X/Z-separated bare-ancilla checks, greedy first-fit schedule."""
    name = 'X/Z-separated greedy bare-ancilla SE'
    citation = 'Tremblay, Delfosse & Beverland, PRL 129, 050504 (2022), https://doi.org/10.1103/PhysRevLett.129.050504 (simple greedy variant)'

    def layers(self, code):
        x, z = check_edges(code)
        return greedy_layers(x) + greedy_layers(z)

    def build_round(self, code, p=0.0):
        return _bare_round(code, self.layers(code), p)


class TriangularColorSE(SEAlgorithm):
    """Reimplement the tri_optimal CNOT direction schedule, not full source experiment."""
    name = 'Triangular color code: tri_optimal'
    citation = 'Lee, Li & Bartlett, Quantum 9, 1609 (2025), https://doi.org/10.22331/q-2025-01-27-1609; https://github.com/seokhyung-lee/color-code-stim'
    # Z-check times followed by X-check times, aligned to DIRECTIONS.
    Z_TIMES = (2, 3, 6, 5, 4, 1)
    X_TIMES = (3, 4, 7, 6, 5, 2)

    def layers(self, code):
        if not isinstance(code, ColorCode):
            raise TypeError('TriangularColorSE requires ColorCode geometry')
        xa, za = ancillas(code)
        lookup = {coord: i for i, coord in enumerate(code.data_coords)}
        layers = [[] for _ in range(7)]
        for i, (fx, fy) in enumerate(code.face_coords):
            for j, (dx, dy) in enumerate(DIRECTIONS):
                q = lookup.get((fx + dx, fy + dy))
                if q is not None:
                    layers[self.Z_TIMES[j]-1].append((q, za[i]))
                    layers[self.X_TIMES[j]-1].append((xa[i], q))
        validate_layers(code, layers)
        return layers

    def build_round(self, code, p=0.0):
        return _bare_round(code, self.layers(code), p)
