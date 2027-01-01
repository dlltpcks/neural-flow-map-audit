# Finding the evidence

[Overview](README.md) · [한국어 개요](README.ko.md) · [Detailed replay guide](NS16/README.md)

The [core directory](NS16) is self-contained for the table checks and the three-field example with the stated software dependencies. It includes the 37-page report, editable source, 12 main and six earlier checkpoints, analysis records, numerical tables and example coefficients. The reference solver generates the synthetic fields from saved specifications. The complete stream of raw fields is not bundled.

## Two ways to start

1. With a checkout or source snapshot, use the existing `NS16/` directory. Leave it intact. Keep new computations outside it.
2. With a separate research bundle, extract `NS16_repro.zip` in a new folder. That ZIP reproduces the same `NS16/` directory. There is no need to extract it over a checkout.

The independent attachments below are optional for the first checks. Keep them zipped. A source snapshot alone does not include the companion archives. Availability of a particular file depends on which materials the provider has shared.

| File | Bytes | When needed |
| --- | ---: | --- |
| `NS16_rotations.zip` | 525,035,427 | Training replay, weight edits and the external J64 checkpoint check |
| `NS16_earlier.zip` | 420,284,006 | Earlier fits and the secondary controls |
| `NS16_scale.zip` | 781,744,899 | Secondary scale comparisons |
| `NS16_inverse.zip` | 106,249,098 | Restricted inverse problem in the secondary checks |

Place the four companions one directory above `NS16/` or give `run.py` their location with `--archives`. To check them all, first confirm all four names are present. The audit checks only the archives it finds. Without the rotations ZIP it reports a skipped external J64 comparison. Use the [archive sizes and hashes](NS16/archives.json) or, if supplied with the attachments, `SHA256SUMS.txt`. A hash confirms that bytes match a reference. It cannot establish who created the files or when.

The core [manifest](NS16/manifest.json) records the byte length and SHA-256 of each supplied core file except the manifest itself. Running the audit in a modified copy can fail even if the numerical records are unchanged. In particular, preserve the line endings. The distribution includes Git attributes for this purpose.

## Check levels

From inside `NS16/`, with Python 3.12, ordinary assertions and UTF-8 enabled

| Command | What it checks | Other dependencies |
| --- | --- | --- |
| `python -B check_claims.py` | Arithmetic and relationships in six tables | Standard library |
| `python -B try_example.py` | Reconstruction on three stored fields | NumPy |
| `python -B run.py audit` | Rebuilt summaries from saved records, table checks and file integrity | NumPy |
| `python -B compare_example.py portability/windows_cpu` | Scope of an existing strict-comparison failure | Standard library |
| `python -B run.py quick --output ../my-quick` | Fresh CPU evaluation of stored models and the solver | NumPy and PyTorch |

For full recomputation and separate CPU comparison commands see [the guide](NS16/README.md). Read [the limitations](RESEARCH.md) before interpreting a mismatch. The input generator, frozen-model evaluation, training and weight-edit replays answer different questions.

## 자료를 찾는 방법

저장소를 받았다면 `NS16` 폴더에서 바로 시작한다. 별도 자료 묶음만 받았다면 `NS16_repro.zip`을 새 폴더에 푼다. 두 경로에서 같은 핵심 파일을 얻는다. 추가 ZIP 4개는 압축을 풀지 않고 `NS16` 폴더 옆에 둔다. 기본 검사는 보조 자료 없이도 동작하며, 보조 파일이 없으면 그 파일에 해당하는 검사는 건너뛴다.

[한국어 해설](NS16/Readme_ko.md) · [이용 조건](LICENSES.md)
