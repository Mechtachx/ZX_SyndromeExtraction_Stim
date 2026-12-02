# ZX_SyndromeExtraction_Stim

A minimal CSS syndrome extraction, simulation and decoding library for comparing SE circuits, with the [[7,1,3]] color code as an example.

## Quick start

Install the dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

Open `main.ipynb` and run the cells in order. The notebook contains the main experiment, circuit visualizations and correctness tests. No separate package installation is required.

## Structure

```text
stim_cc/
    __init__.py     # Public API
    codes.py        # CSS codes and color code geometry
    syndrome.py     # SE interface and algorithms
    experiment.py   # Preparation, simulation and decoding
main.ipynb          # Main experiment and tests
requirements.txt
```

## Interfaces and replaceable modules

| Interface                            | Input / output                                         | Implementations                    |
| ------------------------------------ | ------------------------------------------------------ | ---------------------------------- |
| `CSSCode(Hx, Hz, Lx, Lz)`            | Binary check and logical matrices → validated CSS code | `CSSCode`, `ColorCode(distance=3)` |
| `SEAlgorithm.build_round(code, p=0)` | Code and noise parameter → one round as `stim.Circuit` | `GreedySE`, `TriangularColorSE`    |

- **Code:** supply custom CSS matrices directly, or extend `CSSCode`. `ColorCode` adds lattice geometry; currently only distance 3 is implemented.
- **SE algorithm:** `GreedySE` uses separate X/Z bare-ancilla measurements with first-fit Tanner-graph edge coloring. `TriangularColorSE` implements the seven-layer interleaved `tri_optimal` schedule for `ColorCode`.

A new SE implementation must preserve logical information in the noiseless case, use data qubit IDs `0..n-1`, initialize its ancillas, and return exactly the X-check then Z-check measurement records in matrix row order, without detector or observable annotations.

## Experimental workflow

```python
from stim_cc import (
    ColorCode, GreedySE, TriangularColorSE,
    prepare_state, build_memory, simulate, decode, evaluate,
)

code = ColorCode(distance=3)
algorithm = GreedySE()  # or TriangularColorSE()

prep = prepare_state(code, basis="Z")
se = algorithm.build_round(code)  # Inspect the ideal single-round circuit
circuit = build_memory(code, prep, algorithm, basis="Z", rounds=3, p=0.005)
samples = simulate(circuit, shots=2000, seed=17)
predicted = decode(samples.dem, samples.detectors)
report = evaluate(samples.observables, predicted)
print(report)
```

1. Define the CSS code and prepare an encoded logical zero or plus state.
2. Select an SE algorithm and generate its measurement circuit.
3. Construct a noisy memory circuit with repeated SE, detectors and final logical readout.
4. Use Stim to generate the detector error model (DEM) and sample measurement outcomes, detection events and actual logical flips from the same shots.
5. Use BP+OSD to predict logical flips from the DEM and detection events.
6. Compare predicted and actual flips to calculate the logical error rate per shot.

## Experimental conventions

Both SE algorithms use the same noise model: ancilla reset errors, two-qubit depolarizing noise after CNOTs, single-qubit depolarizing noise on idle qubits during CNOT layers, and ancilla measurement errors (parameter `p`). Initial state preparation and final data readout are ideal. Decoding is classical post-processing; no physical corrections are applied. X and Z memory experiments are run separately.

The greedy algorithm is an unoptimized baseline; `tri_optimal` reproduces the reference schedule, not the full reference experiment. Neither implementation is certified fault tolerant. Runtime regression tests are provided in `main.ipynb`.

## References

- **Greedy SE:** Tremblay, Delfosse & Beverland, [Constant-Overhead Quantum Error Correction with Thin Planar Connectivity](https://doi.org/10.1103/PhysRevLett.129.050504), PRL 129, 050504 (2022). Our implementation uses a simple first-fit variant of the coloration approach.
- **Color code SE:** Lee, Li & Bartlett, [Color code decoder with improved scaling for correcting circuit-level noise](https://doi.org/10.22331/q-2025-01-27-1609), Quantum 9, 1609 (2025); [`color-code-stim`](https://github.com/seokhyung-lee/color-code-stim) (`tri_optimal`).
- **Simulation:** [Stim](https://github.com/quantumlib/Stim).
- **Decoding:** Roffe et al., [Decoding Across the Quantum LDPC Code Landscape](https://arxiv.org/abs/2005.07016) (2020); [`stimbposd`](https://github.com/oscarhiggott/stimbposd).
