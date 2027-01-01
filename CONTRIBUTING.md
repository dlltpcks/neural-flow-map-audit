# Reviewing a result

[Project roles and verification limits](RESEARCH.md) · [Evidence and commands](DATA.md)

A useful review can be small. For example, check whether a single row in [the paired table](NS16/manuscript/numbers/paired.csv) agrees with [the saved totals](NS16/manuscript/numbers/replication.csv), or inspect a sign in the [worked example](NS16/manuscript/numbers/field_examples.json).

## What to include in a reproduction note

- Identify the report section, table, model, run and field if known.
- Give the version and commit if available, the exact command and the environment. For numerical work include the numerical libraries, CPU or GPU and precision.
- Specify which work you performed. Reading a CSV, recalculating the records, running a frozen model and retraining have different evidential weight.
- Show the expected value, observed value, units and tolerance. Note whether the sign, printed value or underlying floating-point value changed.
- Flag intentional changes to the inputs, field selection, checkpoint or model. Include the smallest example that demonstrates the issue.

If a shared repository accepts issues, use the reproduction form there. Otherwise save a short note with those details. Exclude personal paths, private addresses, credentials, unrelated logs and third-party files that cannot be shared. Use a separate working copy for changes so the original manifest can still be checked.

## Questions still open

- Can another environment explain the strict Windows discrepancy or the random wave-pair control in §27?
- Do more independently fitted model pairs show the same rank reversal?
- Do the findings persist on a separately generated panel chosen without examining the earlier intervention outcomes?

## 한국어

검토할 절이나 표, 모델과 입력 번호, 버전, 기기, 실행 방법을 적고 예상값과 실제값을 단위·허용 오차와 함께 남긴다. 표 재계산, 기존 모델 평가, 재학습 중 어디까지 했는지 구분한다. 결과의 부호가 달라졌는지와 반올림 전 수치만 달라졌는지도 구분하면 원인을 찾는 데 도움이 된다. 개인 경로, 계정 정보와 비공개 로그는 지운 뒤 공유한다.
