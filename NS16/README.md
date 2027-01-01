# Dissipation errors in neural flow maps at matched accuracy

**Research report and computational materials · v1.0.0 · revision of 1 January 2027**

Sechan Lee · Independent Researcher · [ORCID 0009-0007-1048-0035](https://orcid.org/0009-0007-1048-0035)

[Read the report](Main.pdf) · [한국어](Readme_ko.md) · [Project roles and checks](RESEARCH.md) · [Reuse terms](LICENSES.md)

**Extensive AI involvement.** Sechan Lee directed the project. ChatGPT and Codex contributed to its design, analysis and writing. Codex autonomously planned and ran substantial parts of the numerical work. The results have no independent replication or peer review on record.

This guide uses paths relative to `NS16/`, available directly in the repository or by extracting `NS16_repro.zip`. The directory contains `Main.pdf`, the 12 main checkpoints, six earlier checkpoints, a 3-field example, scripts, computation records, separate tables in machine-readable form and the manuscript source. There is no network access in the reproduction scripts.

## Check the headline counts first

Run `python -B check_claims.py` here with standard Python 3.12. It checks the counts, layer minima, sign comparisons and intervention outcomes in six CSV files. Use `--json` for machine-readable output. This is the lightest consistency check. The audit below starts from more detailed saved records.

[Overview of energy gains](figures/energy-en.png) · [한국어 그림](figures/energy-ko.png)

The overview uses `plot_overview.py` with Matplotlib 3.10.9. To render both languages with a local Korean font, run `python -B plot_overview.py ../my-plots` in an environment with the optional plotting dependency. Use `--ko-font` to specify a font file if necessary. The example and audit need no plotting package.

## Shortest route through the evidence

1. Read sections 3–6 for the matched comparison, section 17 for an individual prediction, and sections 9, 14, 15 and 18 for finite weight edits. Sections 31–33 separate the local cubic from higher odd terms and count joint layer effects. Start with section 27 for limitations of the replay. Section 24 is conditional on a known parent in an earlier setting.
2. Work inside `NS16/`. If you have the ZIP, extract it first. Use Python 3.12 and NumPy for the commands below. The original NumPy version was 2.4.0. NumPy 2.2.4 also passed the stored audit on Windows. Use normal assertions and UTF-8. On Windows, set the environment variable `PYTHONUTF8` to `1` for subprocesses as well. Never pass `-O`. `-B` avoids writing Python caches. The checks need neither CUDA nor a fitted model server.
3. Keep the supplied directory intact. For changes to figures or source files work in a second copy. Archive and per-file checks help distinguish a damaged package from a changed calculation. They do not authenticate authorship.

```sh
python -B try_example.py
python -B run.py audit
python -B manuscript/check_tables.py
```

`python -B manuscript/check_findings.py` checks the paired counts, displacement bounds, precision comparison and other headline statements in addition to the table checks. These commands are also called within audit.

For a new environment, Python 3.12 with `numpy==2.2.4` is a tested choice for this example and audit. The original numerical stack remains documented in `requirements.txt`. The [NumPy 2.4.0 distribution](https://pypi.org/project/numpy/2.4.0/) was withdrawn from ordinary selection for compatibility reasons. Use an isolated environment if recreating that stack.

The first command applies compiled polynomial coefficients to three cases from the first S02 block. It reads the comparison table only after prediction. Its columns “+ local D” and “+ cross H” each start at degree two. On row 6367, the seventh-degree model J predicts an increase of approximately 8.30 ppm in kinetic energy. A predicts a decrease of 35.52 ppm and an increase of 42.97 ppm in enstrophy. The reference loses both quantities. The test checks 30 pairs of margins to 0.0001 ppm. For a more stringent CPU check, install compatible PyTorch and run

```sh
python -B run.py quick --output ../my-quick
```

This runs the reference integration and four frozen networks on S02 (6,000 test fields and 6,000 validation fields), separate reconstruction checks on 2,048 inputs, and the worked examples. CPU reductions can give small differences from GPU results. The core comparison uses a maximum absolute discrepancy below 1e-9 for its archived metrics. The direct convolution test uses a tolerance of 1e-8 relative to the step. No training is performed by quick.

For an additional check using NumPy alone run `python -B run.py draws --output ../my-draws`. This regenerates the original coefficient draws for eight panels, reads fingerprints from the recorded main splits and new blocks, compares the input scaling with Parseval's identity and rules out repeated or sign-reversed coefficient vectors among the source draws. Intentional reuse of inputs across models and the negatives added to two evaluations are each counted once. Allow several minutes. See `manuscript/numbers/draws.csv` and `samplecheck.json`.

The audit checks SHA-256 digests and summary consistency, recomputes the paper ledgers from saved blocks and checks the displayed numerical table entries. Supplying `NS16_rotations.zip` adds a direct check of all J64 parameter arrays against the archived copy. Without it, the audit explicitly skips that part. Receipt of a matching ledger establishes internal numerical consistency. It cannot stand in for a fresh evaluation of the networks. The next options do that.

Another CPU test with PyTorch is `python -B run.py tail --output ../my-tail`. This uses the first 2,048 fields in the first fresh block of each pair. Degrees 3, 5 and 7 are evaluated in a separate process. A and J are tested after removing local cubics, higher odd terms, or both. The higher odd displacement cannot be predicted at degree 3. Check its scale and numerical drift when interpreting the order 7 score.

For the numerical floor of this test use `python -B run.py tail64 --output ../my-tail-ref`. This recomputes the same polynomial prediction, checks its raw bytes and measures the response of both nonlinear maps with at least 64 significant bits. This strict comparison with the archived inputs and predictions is hardware sensitive. The name refers to significant bits, not the total size of a binary64 float. The ledger can also be examined by running the ordinary audit.

On Linux with extended NumPy precision, `python -B run.py extended --output ../my-extended` re-evaluates every positive K or Z record of all four parents and a control for each block in `numpy.longdouble`. The computation uses at least 64 significant bits. This is a second examination of selected rows, not a new test population. Systems in which long double has only binary64 precision can read the saved results and use `audit`. The `full` route expects extended precision support.

### A documented cross-platform difference

The reference data remain unchanged. Section 35 reports a CPU check on Windows using Python 3.12.2, NumPy 2.2.4 and PyTorch 2.4.1+cpu. It reused the S02 specifications. Compare the supplied Windows run with the reference using the following commands.

```sh
python -IB compare.py quick portability/windows_cpu
python -IB compare_example.py portability/windows_cpu
```

The first command reports a pass for the ten core metrics, then **exits with status 1** on the strict comparison of `field_examples.json`. The first mismatch it reports is only one example. The second command describes the complete differences without overriding the strict result. Use your own fresh output directory in place of `portability/windows_cpu` to examine another quick run. The diagnostic needs only Python's standard library.

- The largest absolute core discrepancy was 6.301 × 10⁻¹⁰ after rounding (E₇). The original bound is 10⁻⁹. The direct solver check gave 3.4103 × 10⁻¹¹ relative to the step.
- All four case labels selected the same three unique fields as in the reference. The input block digest differed. The largest absolute difference among real or imaginary components of their selected wave coefficients was 5.56 × 10⁻¹⁷ or less.
- Across the three fields there are 162 margins. Each field gives two solver margins and 13 pairs of margins per model for A and J. Of these 162, 159 differed numerically, by at most 1.74 × 10⁻⁷ ppm. No sign changed. All 40 entries printed in Table 11 agree at two decimal places, including the duplicated solver values. This is an internal portability test, with hardware and libraries varying together.

## Recompute on a CUDA machine

Reference configuration was Linux x86-64, CPython 3.12.12, NumPy 2.4.0, PyTorch 2.5.1+cu124, CUDA runtime 12.4, cuDNN 90100, NVIDIA driver 620.73.04 and one RTX 3090 with 24 GiB of memory. Use a clean environment. The application sets CUBLAS_WORKSPACE_CONFIG to `:4096:8` in its children, disables TF32 in its numerical kernels and uses deterministic algorithms for training. Use one visible GPU. Leave multiple gigabytes free for temporary products, including at least 1.13 GB at the computation destination for training and streaming. The largest edit solves are substantially more demanding than ordinary forward inference. Some paths run for hours. The isolated evaluator is CPU-intensive.

Place the four optional archives alongside the extracted directory or point `--archives` to their directory. Keep those files zipped. `archives.json` lists their sizes and SHA-256 digests. No additional archive is required for draws, quick, frozen, access or stream. Only the archives that are present will be checked by the common integrity preflight. Use a new output directory with each command. Do not run them all as well as full unless a duplicate computation is wanted.

| Mode | What the mode regenerates | Additional archives |
|---|---|---|
| frozen | Core, solver, signed stress, doses, layer gates, radial controls, wave pairs, precision, fresh inputs, independent margins, viscous decay bound and all local-order and layer-subset checks | None |
| stream | All fresh reference fields and signed stress checks, plus the isolated polynomial stream on every new input | None |
| training | Same-seed A, J, B and G from initialization, followed by J64 from the supplied J parent | rotations |
| edits | Selection, verification and regeneration of the protected rotations, generalization and readout checks | rotations |
| secondary | Re-evaluation of earlier checkpoints, stored single-layer edits and the restricted inverse | earlier, scale, inverse |
| access | Output interpolation, historical gain decisions, checks on the recorded hidden and physical estimates | None |
| full | All six main paths plus draws and extended precision, with shared inputs where applicable | All four |

```sh
python -B run.py frozen --output ../my-frozen
python -B run.py access --output ../my-access
python -B run.py stream --output ../my-stream
python -B run.py training --archives .. --output ../my-training
python -B run.py edits --archives .. --output ../my-edits
python -B run.py secondary --archives .. --output ../my-secondary
python -B run.py full --archives .. --output ../my-full
```

## Compare your own outputs

After a run finishes, compare its reported numbers with the supplied ledgers. Use the mode that created that output directory, for example

```sh
python -IB compare.py quick ../my-quick
python -IB compare.py training ../my-training
python -IB compare.py full ../my-full
```

The comparison reads the new directory without altering it. It checks the release digests for the expected reports, compares parsed JSON and CSV exports, and exits with a nonzero status on a missing or different report. It reports the first differing location per file. It also applies the numerical core tolerances to the quick example. The frozen subset omits the rotation summary and expects no standalone stream bit comparisons. No other entries are dropped. This is a strict comparison of exported quantities, including rounded floating-point representations in CSV files. Inspect differences using the numerical criteria below before interpreting them. A difference on another device can be a numerical portability issue.

A result directory has `results` for records and `numbers` for exported tables. The separate `run.py audit` command always reads the distributed evidence and does not inspect the reader's output directory. Comparing copied ledgers says nothing about how those ledgers were obtained.

The access mode computes the endpoint polynomial without reading stored scores. Its mixed quadratic estimator uses both pair signs, unlike the sum-only archived version. Allow small changes in the interpolation on a different eigensolver. For Tables 25 and 27 the package includes the linked measurements and identities for checking the summaries. The hidden acquisition, interval certificates and physical parameter inference in the historical study are outside the executable reproduction scope.

### What counts as reproduction

- For the specific training replay test we required identical data hashes, logged validation readings and bytes of selected arrays on the same stack. Training reads archived specifications and comparisons. It uses the training data and validation observations to optimize and select. It does not substitute the target weights for a newly trained model. J64 starts from its stipulated J checkpoint. The runner records hashes instead of saving duplicate learned parameters.
- Exact training replay can fail with a different GPU, library or numerical path. A failure of byte identity is a failed strict check. Retain the failed log and compare the curves, validation match, test errors, paired outcomes and displacement norms separately. An approximate replication should be labelled accordingly. Do not relax assertions silently.
- Frozen evaluation requires matching event counts for specified historical panels. For revised wave controls inspect both the full and the common active subsets. For the generated rotations compare all eight signs of every attempt, the movement and the relative preservation errors. A successful solver check does not imply hitting the requested signs.
- The prespecified numerical screens for the reconstruction are explained in sections 12, 16 and 25. Small denominators and rare signs need their own checks. Do not infer independent model replication from repeated evaluations or from drawing more inputs. The mechanism claims use one-step outputs and binary64 arithmetic.

## Finding a particular number

| Claim or object | Input and implementation | Saved numerical record |
|---|---|---|
| Run identity and model parameters | `code/design.json`, `code/frozen` | `numbers/parents.csv` |
| Simulation, independent convolution and decomposition | `code/flows.py`, `code/core.py` | `evidence/results/core`, `numbers/audit.json` |
| Validation selection | `code/training.py`, `code/auxfit.py` | `numbers/curves.csv`, `tensors.csv`, `training.json` |
| Additional unpaired draws, matched A/J tests | `code/replication_plan.md`, `newpanel.py` | `numbers/replication.csv`, `paired.csv`, `values.json` |
| Margins by row and positive threshold | `code/margin_plan.md`, `margins.py`, `read_margins.py`, `interactions.py` | `evidence/results/margins`, `numbers/severity.csv`, `thresholds.csv`, `interaction.csv` |
| Extended precision on recorded positives | `code/extended_plan.md`, `extended.py`, `read_extended.py` | `numbers/extended.json` |
| Extended reference for small shifts | `code/tail_precision.py`, `read_tail_precision.py` | `numbers/tail_precision.json` |
| Independent higher-order shift forecasts | `code/tail_plan.md`, `tailworker.py`, `tail_test.py`, `read_tail.py` | `numbers/tail_test.csv`, `tail_test.json` |
| Preparing coefficients on different devices | `code/read_devices.py`, `evidence/notes/cpu_repeat`, `gpu_check` | `numbers/devices.json` |
| Independent check of all layer masks and joint threshold crossings | `code/subsets_verify_plan.md`, `subsets_verify.py`, `read_subset_flags.py` | `numbers/subset_flags.csv`, `subset_flags.json` |
| Removing local cubics by layer subset | `code/subsets_plan.md`, `subsets.py`, `read_subsets.py` | `numbers/subsets.csv`, `subsets.json` |
| Separating local cubic and higher odd terms | `code/orders_plan.md`, `orders.py`, `read_orders.py` | `numbers/orders.csv`, `orders.json` |
| Necessary energy and enstrophy decay | `code/decay_plan.md`, `decay.py`, `read_decay.py` | `numbers/decay.csv`, `decay.json` |
| Signed stress and intervention doses | `code/events.py`, `radial.py` | `evidence/results/stress`, `dose`, `radial` |
| Isolated reconstruction | `code/compile_and_test.py`, `standalone.py`, `worker.py`, `stream.py` | `numbers/polynomial.csv`, `decisions.csv`, `stream.json` |
| Support and precision | `code/other.py`, `detail.py` | `numbers/precision.json` |
| Pair strengths and controls | `code/couplings.py`, `pairdata.py` | `numbers/waves.csv`, `pair_filter.csv` |
| Protected weight changes | `code/screen.py`, `surgery.py`, `regenerate.py` | `numbers/rotations.csv`, `regenerated.csv`, `edits.json` |
| Other inputs and heads | `code/collateral.py`, `heads.py` | `numbers/collateral.csv`, `heads.csv`, `swaps.csv` |
| Output interpolation and historical fit | `code/polar.py`, `endpoint.py`, `precedents.py`, `read_access.py`, `code/precedents` | `numbers/access.json` |
| Earlier model families | `code/prior.py`, `scale.py`, `signs256.py` | `numbers/earlier.csv`, `scale.csv`, `evidence/results/signs` |
| Known-parent inverse | `code/invert.py`, `blind_change.py` | `numbers/inverse.csv` |

In the local-order tables, P denotes the parent as a label. In the P column it is the field error ratio. C removes the cubic term of each individual hidden unit about rest. T removes the nonlinear odd tail from degree five onward. CT removes both. In the layer-subset export a mask uses bit 0 for the first hidden layer and bit 3 for the last. The string 13 means the first and third layers. The displacement estimate uses the sum of the predicted local contributions. The separate additive control uses actually measured single-layer shifts. In the subset flag table the four minimum columns count fields with an increase after the full edit but none in the parent. Each goes into the smallest subset size producing an increase on that field. These four counts occur on mask 15 only.

In the table, `numbers` means `manuscript/numbers`. Additional names in a cell refer to the preceding directory. Key names A, J, B, G, J64 correspond to N1L6, N1LE, N1LC, N1GCP, N3FC. S02–S04 are paired training runs. Internal tags from earlier files can repeat across projects. Match the settings and checkpoint digests. Input fields are generated, not fetched. The archives contain the parameters and specifications needed for these calculations, not a copy of the entire research workspace.

K is proportional to the sum of squared speeds on all 256 sites. Z is proportional to squared vorticity on the 120-dimensional physical span. A gain is a strict increase. For the new panel each row in a margin file belongs to `[0, 524288)` within its training run. Quotient and remainder on division by 8192 give block and within-block index, both zero-based. CSV values for P, C, E and I are generally fractions. The paper marks percentages explicitly. A blank margin summary indicates that there were no gains. In the supporting plan a sample described as positive means the original unpaired draw, with both signs possible at any site.

## Rebuild the manuscript

The vector figures and numerical summaries are supplied. The PDF uses a fixed date of 1 January 2027 at 00:00 UTC for deterministic builds. This metadata does not timestamp a result. The Typst Python package identifies itself as 0.15.2 and its PDF engine as 0.15.1. For the PDF use the Python package `typst==0.15.2`. DejaVu font files and license are included. The English vector artwork can be regenerated on a separate working copy with the first eight commands below. These replace artwork on that working copy. Building the PDF only needs the last command and does not run any training.

```sh
python -B manuscript/artwork.py
python -B manuscript/pairfigure.py
python -B manuscript/extras.py
python -B manuscript/severity.py
python -B manuscript/interaction.py
python -B manuscript/interpolate.py
python -B manuscript/orders_figure.py
python -B manuscript/crossings.py
python -B manuscript/build.py Main ../rebuilt.pdf
```

Optional Korean PNG rendering also uses Pillow 12.1.0 and the two files `NanumBarunGothic.ttf` and `NanumBarunGothicBold.ttf` in the directory set by `NS_KR`. Run `korean.py`, `individual.py`, `krscale.py`, `krinverse.py`, `krseverity.py`, `kroutput.py`, `krorders.py`, `krlayers.py` and `krreconstruction.py` in the manuscript directory with a new destination directory as their sole argument. No Korean font is required to read the included images.

## Contributions and generative AI

Sechan Lee set the scientific questions and asked for the matched comparisons and checks of model errors. OpenAI ChatGPT and Codex contributed to experiment design, code, literature searches, interpretation, plots and much of the writing. Codex also proposed follow-up experiments and wrote and ran simulation, training, evaluation and analysis programs with substantial autonomy. See [the account of project roles](RESEARCH.md) and Section 35 of the report. These checks do not establish full human review or independent reproduction.

## Provenance and boundaries

See `evidence/notes` and the Korean audit for the pre-analysis notes, failed attempts, control discrepancy and corrections. The internal commitments contain hashes before the relevant scoring step. No third party timestamped or registered them. `review/search_log.md`, `review/Overlap_ko.md` and `manuscript/references.json` document the literature comparison and its limits. No external source is used at execution time.
