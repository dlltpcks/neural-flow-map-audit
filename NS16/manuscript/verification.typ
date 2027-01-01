#import "style.typ": *
#section("27","Reproducibility")[What the internal replay verified]
The original study used one RTX 3090, PyTorch 2.5.1 with CUDA 12.4, NumPy 2.4.0 and Python 3.12.12. We distinguish three internal checks. We replayed training from the same starting points, evaluated frozen models on additional inputs and varied the numerical implementation. We report no external replication.

#sub[Training on the same numerical stack]
We regenerated the data and replayed the optimization and selection schedules. The runs reused the archived training scale and seeds. For A, J, B and G they started at initialization. B comes from the same replay as J. For J64 we began with the archived J checkpoint.

#tab(("Path","Split checks","Updates","Validation values","Arrays"),(
("A, J and B","9","100,800","1,293","90"),
("G","6","118,800","1,221","30"),
("J64 continuation","6","192","24","30")),sz:8.6pt,pad:4.2pt)
#caption("Table 23.",[Totals across S02–S04. Each split check compares the source coefficients and both velocity arrays. The same splits are reused. All logged validation values matched exactly, as did the hashes of all 150 selected weight and bias arrays. This precision of agreement is specific to the execution environment.])

Our first implementation of G stopped at a missing helper. A second run gave a different validation value after one step. We found a warm-up incorrectly applied to phase one and restored the original schedule. We kept both failed logs. No fit or acceptance criterion was selected using these discrepancies.

#sub[Separating replay from numerical portability]
The largest absolute discrepancy in recomputed test $P$ among A, J and B was $3.82 times 10^(-17)$ or less. In a separate reconstruction check, repeating CPU preparation and scoring gave the same numerical records for all twelve fits. Moving coefficient preparation and reference evaluation to the GPU changed $E_7$ by at most $1.433 times 10^(-10)$ and the layer intervention error $I$ by less than $5.15 times 10^(-11)$. All 96 layer decisions were unchanged. The standalone polynomial calculation used the CPU on both routes.

#sub[Input draws and precision]
We checked 11,922,624 underlying draws across training, validation, test, isolated reconstruction, fresh fields, signed stress, dose response and the external target bank. The 1,068 source seeds were distinct. No two fields had the same pair of maximum absolute real and imaginary vorticity coefficients. This rules out exact duplicates up to overall sign among these draws. Designed reuse across networks, subsets and pairs of opposite signs is counted once. A separate calculation using Parseval’s identity agreed with the three training scales before division by 0.006 to within $1.12 times 10^(-16)$.

#sub[An unresolved control discrepancy]
For a random wave-pair control, 104 of 393,216 squared-error entries differed from the archived calculation by more than $10^(-10)$. All occurred where the chosen random pairs were absent from the input. Rescaling a nearly zero estimated displacement can magnify roundoff. We retain the discrepancy, up to $1.382 times 10^(-5)$ in $P$. On each mask’s supported inputs the largest change in $P$ was below $5.04 times 10^(-14)$. The post hoc intersection across eight masks retained 4,084, 4,087 and 4,089 fields of 4,096. The ranked and physical interventions did not require this correction.

#note[*Reproduction scope.* The full replay combines separately validated stages. The packaged full command was not run end to end as an additional trial. #link(<sec35>)[Section 35] lists the evidence files and a CPU portability check.]
