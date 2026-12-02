"""CSS codes: binary matrices, independent of the circuit simulator."""
from dataclasses import dataclass
import numpy as np


def binary_matrix(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or not np.isin(a, [0, 1]).all():
        raise ValueError(f'{name} must be a 2D binary matrix')
    return a.astype(np.uint8, copy=True)


def gf2_rref(matrix):
    """Return reduced row-echelon form and pivot columns over GF(2)."""
    a = binary_matrix(matrix, 'matrix')
    row, pivots = 0, []
    for col in range(a.shape[1]):
        candidates = np.flatnonzero(a[row:, col])
        if not candidates.size:
            continue
        pivot = row + int(candidates[0])
        a[[row, pivot]] = a[[pivot, row]]
        for i in range(a.shape[0]):
            if i != row and a[i, col]:
                a[i] ^= a[row]
        pivots.append(col)
        row += 1
        if row == a.shape[0]:
            break
    return a, pivots


@dataclass
class CSSCode:
    """Positive-sign CSS checks and canonical paired logical representatives.

    Hx, Hz: m_x/m_z by n; Lx, Lz: k by n, with Lx @ Lz.T = I mod 2.
    Redundant stabilizer rows are allowed. Distance is metadata, not computed.
    """
    Hx: np.ndarray
    Hz: np.ndarray
    Lx: np.ndarray
    Lz: np.ndarray
    name: str = 'CSS code'
    distance: int | None = None

    def __post_init__(self):
        for name in ('Hx', 'Hz', 'Lx', 'Lz'):
            setattr(self, name, binary_matrix(getattr(self, name), name))
        self.validate()

    @property
    def n(self):
        return self.Hx.shape[1]

    @property
    def k(self):
        return self.Lx.shape[0]

    @property
    def m_x(self):
        return self.Hx.shape[0]

    @property
    def m_z(self):
        return self.Hz.shape[0]

    @property
    def m(self):
        return self.m_x + self.m_z

    def validate(self):
        mats = [binary_matrix(getattr(self, key), key) for key in ('Hx', 'Hz', 'Lx', 'Lz')]
        hx, hz, lx, lz = mats
        if self.n < 1 or any(a.shape[1] != self.n for a in mats):
            raise ValueError('All matrices must have the same positive number of columns')
        if lx.shape != lz.shape:
            raise ValueError('Lx and Lz must have the same shape')
        if (hx @ hz.T % 2).any():
            raise ValueError('X and Z checks do not commute')
        rx, rz = len(gf2_rref(hx)[1]), len(gf2_rref(hz)[1])
        if self.k != self.n - rx - rz:
            raise ValueError('Logical count must equal n - rank(Hx) - rank(Hz) over GF(2)')
        if (hx @ lz.T % 2).any() or (hz @ lx.T % 2).any():
            raise ValueError('Logical representatives must commute with checks')
        if not np.array_equal(lx @ lz.T % 2, np.eye(self.k, dtype=np.uint8)):
            raise ValueError('Logical X/Z representatives must be canonically paired')


# Direction convention used by color-code-stim's tri_optimal schedule.
DIRECTIONS = ((-2, 1), (2, 1), (4, 0), (2, -1), (-2, -1), (-4, 0))


class ColorCode(CSSCode):
    """The [[7,1,3]] triangular 6.6.6 color code, in Notebook qubit order.

    This first release implements only d=3, not a general lattice generator.
    Coordinates use the direction convention of color-code-stim.
    """
    def __init__(self, distance=3):
        if distance != 3:
            raise ValueError('V0.1 ColorCode implements distance=3 only; use CSSCode for other matrices')
        self.data_coords = ((12, 0), (0, 0), (6, 3), (4, 0), (10, 1), (4, 2), (6, 1))
        self.face_coords = ((8, 0), (2, 1), (8, 2))
        self.face_colors = ('g', 'b', 'r')
        h = np.array([
            [int((qx-fx, qy-fy) in DIRECTIONS) for qx, qy in self.data_coords]
            for fx, fy in self.face_coords
        ], dtype=np.uint8)
        logical = np.ones((1, 7), dtype=np.uint8)
        super().__init__(h, h, logical, logical, name='Steane triangular color code', distance=3)

    @property
    def faces(self):
        return tuple(tuple(map(int, np.flatnonzero(row))) for row in self.Hx)
