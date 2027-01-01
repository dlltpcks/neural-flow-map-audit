# Project roles and verification limits

**Sechan Lee** · Independent Researcher · [ORCID 0009-0007-1048-0035](https://orcid.org/0009-0007-1048-0035)  
*Dissipation errors in neural flow maps at matched accuracy* · Research record v1.0.0

## What the credit means

Lee set the research direction. Lee asked how to recover the computation and mistakes of a trained flow predictor, requested comparisons at similar predictive accuracy and chose to prepare the record, code and data for scrutiny. The name identifies the project lead. No affiliation with a university, journal or other reviewer is implied.

**The use of generative AI was substantial and included autonomous research work.** OpenAI ChatGPT and Codex contributed to the design, literature searches, coding, analysis, interpretation, figures, drafting and revision. Within the requested research direction, Codex proposed follow-up tests, wrote and executed simulation, training and evaluation programs, examined their results and chose additional tests in response. Codex also helped assemble and check this distribution. The quantitative evidence comes from the recorded numerical runs. Interpretation and selection of the tests can still be wrong.

The available record does not establish a reliable percentage of human and AI effort, a line-by-line human review, an exhaustive literature search, independent replication or peer review. The date on the PDF identifies the revision. Internal logs and file hashes do not establish public priority or an independent timestamp.

## What can be checked

| Question | Evidence | Limit |
| --- | --- | --- |
| Do the counts add up? | Run `python -B check_claims.py` inside `NS16/` to aggregate six CSV files. | This arithmetic check takes the supplied tables as inputs. |
| Can a separate evaluator recover the decisions? | Run `python -B try_example.py` with NumPy. It evaluates two polynomial reconstructions on three saved fields. | The network uses nonlinear activations. Agreement on signs does not identify a unique algorithm or imply equality of output vectors. |
| Do saved records support the tables? | Run `python -B run.py audit` in that directory. See the evidence map in the technical README. | A saved-record audit cannot replace running the training or reproducing it independently. |
| How far did the internal checks go? | Report §§17, 27 and 35, `portability/windows_cpu/` and `compare_example.py` inside `NS16/`. | All ten core measures passed tolerance. Strict equality failed. 159 of 162 margins differed numerically, with zero changes of sign and 40 of 40 table values equal at displayed precision. |
| Is any discrepancy still open? | Report §27, random wave-pair control. | 104 of 393,216 entries exceeded the comparison threshold. The discrepancy is retained. The complete combined replay command was not run as a new end-to-end trial. |

Here `NS16/` means the evidence directory itself if you opened this page from the core ZIP. The primary comparison uses three pairs of trained networks. Many test fields increase resolution for a given model. They do not increase the number of independent training runs. The joint method was conditioned and selected on validation data. The post hoc activation tests reuse the same evaluation fields. Claims concern this finite, unforced, truncated system.

## Useful external checks

A useful starting point is a discrepancy someone else can inspect, such as a different sign on the same saved field, a missing control or a result sensitive to the tolerance. Record the version or commit, command, software versions, device, expected and observed result, and the smallest shareable example. State whether you checked stored tables, evaluated frozen weights or retrained. Omit access tokens, private logs, personal paths and server addresses. No endorsement is implied by supplying a correction.

## 연구자와 AI의 기여

Sechan Lee가 연구 질문과 비교 방향을 정하고, 예측 성능이 비슷한 모델에서 계산과 오판을 복원할 수 있는지 검증하도록 요청했다. ChatGPT와 Codex가 설계, 문헌 조사, 코드, 해석, 그림, 원고 작성과 수정에 폭넓게 참여했다. Codex는 후속 실험을 제안하고 프로그램 작성·실행·분석 및 다음 검사 선택의 상당 부분을 자율적으로 수행했다.

기록에서 검증되는 범위는 내부 수치 검사다. 연구자가 전 과정을 직접 재검토했다거나 독립 연구자가 재현했다는 근거는 없다. 외부 검토를 요청할 때는 저장된 표의 합산, 가중치 재평가, 처음부터 다시 학습한 경우를 구분한다.
