# Dissipation errors in neural flow maps at matched accuracy

[한국어](README.ko.md) · [Research report, 37 pages](NS16/Main.pdf) · [Technical guide](NS16/README.md) · [Data tables](NS16/manuscript/numbers) · [Project roles](RESEARCH.md)

**Sechan Lee** · Independent Researcher · [ORCID 0009-0007-1048-0035](https://orcid.org/0009-0007-1048-0035) · v1.0.0

> **Research record for external scrutiny.** No peer review or independent replication is documented. ChatGPT and Codex contributed extensively to experimental design, interpretation and writing. Codex autonomously planned and ran substantial parts of the numerical work. [Detailed disclosure and open checks](RESEARCH.md).

## When average errors match, do the same predictions go wrong?

Only **one field** fooled both methods on energy. Three pairs of networks predicted the next velocity field of an unforced, viscous, two-dimensional Navier–Stokes system with spectral truncation. Their mean relative errors in the velocity update were **2.528%** and **2.525%**. The reference solver lost energy on all 1,572,864 fresh fields. The networks sometimes predicted a gain.

![A predicted 29 energy gains and J predicted 202. After local cubic removal the counts were 88,125 and 1,553. The vertical scale is logarithmic.](NS16/figures/energy-en.png)

**A** alternates readout fitting with hidden-layer updates. **J** updates all layers jointly in coordinates conditioned on the training inputs. A validation checkpoint was chosen to match A. Ordinary AdamW controls did not attain the same accuracy.

The ranking reversed in all three pairs after removing the local cubic term around the zero-input operating point in each hidden layer of a copy. Both methods made more mistakes. Of the 88,096 new energy mistakes in A, **43,370** arose only when all four layers were edited together. The intervention was a follow-up on the same fields. Three fitted pairs limit conclusions about other training runs.

## One input, two different mistakes

On [S02, field 6367](NS16/manuscript/numbers/field_examples.json), both quantities fell. A predicted the wrong sign for enstrophy, which measures squared vorticity. J missed the sign for kinetic energy. Changes below are parts per million of each initial quantity.

| Quantity | Solver | Original A | Original J |
| --- | ---: | ---: | ---: |
| Kinetic energy | −225.485 | −35.517 | **+8.300** |
| Enstrophy | −988.975 | **+42.966** | −147.469 |

A **separate seventh-degree expansion** derived from the weights matched all 12,582,912 energy and enstrophy signs tested on twelve fitted maps, including 8,914 erroneous gains. A cubic reconstruction missed 110 signs. This is a finite comparison of decisions. The networks use GELU activations. Matching signs cannot establish that a network implements a seventh-degree polynomial.

## Check the evidence

Start at the repository root with Python 3.12. The first check uses only the standard library. It sums and cross-checks six tables, including the intervention counts.

```sh
cd NS16
python -B check_claims.py
```

For a numerical example and an audit of the underlying records, use a clean environment with NumPy 2.2.4. If needed, install it there with `python -m pip install numpy==2.2.4`. In Windows PowerShell, first set `$env:PYTHONUTF8 = "1"`. Keep assertions enabled.

```sh
python -B try_example.py
python -B run.py audit
```

The example computes polynomial outputs on three fields before reading the comparison table. The audit verifies file hashes and rebuilds the numerical summaries. Both run without a GPU or a download once NumPy is installed. Rebuilding the entire study requires additional data and a CUDA environment.

| Explore | Evidence |
| --- | --- |
| Which fields failed together? | [Paired counts](NS16/manuscript/numbers/paired.csv), report §3 |
| How do the intervention and reconstruction differ? | [Local terms](NS16/manuscript/numbers/orders.csv), [layer subsets](NS16/manuscript/numbers/subset_flags.csv), [sign comparisons](NS16/manuscript/numbers/decisions.csv), §§25, 31–33 |
| Can the weights move while losses remain nearly fixed? | [Rotation results](NS16/manuscript/numbers/rotations.csv), §§9, 14–15, 18. All eight target signs were achieved in 48/48 model-specific attempts and 1/48 shared attempts. Adding the full quadratic check left 24/48 model-specific successes. |
| What remains unresolved? | [Known discrepancies](RESEARCH.md), §§27 and 35. Windows reproduced the displayed example values, but a strict numerical comparison failed. A random control also has an unresolved discrepancy. |
| How can I repeat or challenge the work? | [Computational guide](NS16/README.md), [review instructions](CONTRIBUTING.md), [sources](NS16/manuscript/references.json) |

The core directory contains the report, its source, fitted weights, stored records and evaluation code. For extended work see the [archive guide](DATA.md). The complete raw stream is regenerated from the recorded specifications. The analysis concerns one time step in a truncated system.

## Citation and reuse

Lee, Sechan. *Dissipation errors in neural flow maps at matched accuracy*. Research record, v1.0.0. Include the permanent link to the revision used when available. [Citation metadata](CITATION.cff).

[MIT](LICENSE) covers original software. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the original report, data, figures and model weights where applicable. [Terms by file type](LICENSES.md) · [Font notices](NS16/manuscript/fonts/COPYRIGHT.txt).
