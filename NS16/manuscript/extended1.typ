#import "style.typ": *
#section("16","Extended results")[Rare gains and paired uncertainty]
A predictor that always reports a decrease would agree with the model on most inputs. We count increases in the original map, false reports of those increases and missed increases separately. For the original stress panel we drew 1,048,576 fields per training run and included both signs of each input. Thus each family has 6,291,456 evaluations from 3,145,728 independent draws. A pair and its negative form a cluster. The same fields are reused across families.

#tab(("Fit","K gains","FP₃","FN₃","Z gains","FP₃","FN₃","Errors₇"),(
("A","93","3","0","2,592","43","7","0"),
("J","747","11","3","10,247","62","33","0"),
("B","360","2","3","6,995","65","31","0"),
("G","839","8","9","12,955","85","29","0")),sz:8.5pt,pad:4.2pt)
#caption("Table 9.",[Signed stress panel. FP and FN compare the cubic evaluator with the network. The last column sums both error types and both diagnostics for degree seven. The solver showed decay on the union of flagged rows. On the fresh panel in #link(<sec03>)[Table 1] we evaluated the solver on every field.])

#note[*Correction to the earlier table.* An earlier supplement listed 95 mismatches for B’s cubic enstrophy decisions. The saved flags give 33, 36 and 27 by run, or 96. Re-evaluation gives 65 false positives and 31 misses. The count for J is 95.]

#sub[Uncertainty on the separate new panel]
The next estimates use within-pair resampling on new fields only. Each of 10,000 draws samples 64 blocks with replacement within a run, preserving both predictions in each block. The reported intervals use the 2.5th and 97.5th percentiles. As a secondary description, condition on the number of disagreements and compute the exact two-sided binomial probability under equal directions of disagreement. We report both outcomes and all three pairs. There is no adjustment for the wider set of analyses.

#tab(("Pair","Outcome","A only","J only","Both","Excess per million","95% interval"),(
("S02","K","10","79","0","132","97 to 166"),
("S03","K","7","72","1","124","93 to 154"),
("S04","K","11","50","0","74","50 to 101"),
("S02","Z","58","772","149","1,362","1,261 to 1,467"),
("S03","Z","56","884","157","1,579","1,471 to 1,692"),
("S04","Z","87","604","141","986","896 to 1,078")),sz:8.35pt,pad:3.8pt)
#caption("Table 10.",[One row per fixed pair and outcome. Excess is J’s rate minus A’s. The largest conditional probability for K is below $4.6 times 10^(-7)$ and for Z below $10^(-95)$. These comparisons concern input variation for the given models.])

#fig("interaction",7,[Change in the A minus J gain rate per million fields after removing all nonlinear odd terms. For each outcome and fitted pair we resample whole fields, preserving all four decisions together. Bars give 95% percentile intervals from 100,000 multinomial draws over the 16 possible decision patterns. The two panels have different scales. This additional analysis uses the separately measured signs of #link(<sec26>)[Section 26].])

A three-pair sign test of the *training-run* ordering would give two-sided $p=0.25$ under equiprobable independent signs. Even this simple calculation presumes exchangeable runs. The millions of field evaluations do not change the number of trained pairs. The reduction in sign disagreements at degree seven is a finite-panel result.

#section("17","Extended results")[Following two errors on the same field]
The first fresh S02 field where only J predicts energy gain is also the first where only A predicts enstrophy gain. Selection used the original decisions, before examining any decompositions for the example.

#fig("example",8,[Arrows show velocity at every second site. Color gives signed vorticity. Changes are relative to the input.])

#tab(("Computation","A, energy","J, energy","A, enstrophy","J, enstrophy"),(
("Numerical reference","−225.49","−225.49","−988.97","−988.97"),
("Original network","−35.52","+8.30","+42.97","−147.47"),
("Through degree 2","+225.96","+244.89","+664.92","+531.33"),
("Degree 2 plus local D","+28.12","+214.22","+388.37","+513.30"),
("Degree 2 plus cross H","+162.92","+39.08","+320.80","−129.83"),
("Through degree 3","−34.92","+8.41","+44.21","−147.87"),
("Through degree 7","−35.52","+8.30","+42.97","−147.47"),
("Forecast at r = 0","+162.32","+38.97","+319.56","−129.43"),
("Actual at r = 0","+162.69","+39.04","+319.16","−129.49"),
("Actual at r = 2","−233.62","−22.44","−232.94","−165.44")),sz:8.38pt,pad:4.35pt,highlight:(1,6))
#caption("Table 11.",[Each entry is a change relative to the input, in parts per million. Positive values are physical errors on this example. The forecast at removal uses the original output minus $D$. All quantities are computed after combining the velocity contributions. Rounding occurs only at display.])

#sub[How the layers change the decision]
For this field both quadratic approximations predict gains in both quantities. In A neither isolated cubic contribution reverses the energy decision. When the two contributions act together the energy change becomes negative, but the reconstructed enstrophy still rises. In J the cross-layer contribution already makes enstrophy fall. Adding the local component reduces the predicted energy gain to 8.41 parts per million, close to the model’s erroneous 8.30. The effect of a component on a squared norm depends on the other components present. The rows for the separate contributions cannot be added as scalar changes.

#sub[Why one output crosses zero]
For J, the true energy margin is −225.485 parts per million. The inner-product term from #link(<sec01>)[Section 1] adds 233.628 and the squared-error term adds only 0.157. For A these additions are 189.794 and 0.174. The smaller squared error on this example is compatible with a worse energy decision in J because the direction of its error differs. This single observation illustrates the geometric constraint without identifying the effect of the optimizer.

#lead[*Recreating this field.* Use S02, fresh block 0, zero-based index 6,367, seed 4,876,102,000 and a block of 8,192 draws. There are 13 conjugate pairs. The data release also supplies their complex coefficients, the other first disagreements and the calculation of the two error terms.]

#section("18","Extended results")[What changes on unprotected fields?]
The sign requested by a designer, the sign obtained by an edited network and the sign forecast by a reconstruction can all differ. We recalculated all edited maps, including the unsuccessful attempts. For the eight targeted decisions on each copy we evaluate the truncated response of the *edited model alone*. As a second test, we add the predicted change between the edited and parent polynomials to the true parent output.

#tab(("Target bank","Copies","Hits","Errors₃","Errors₇","Max. I₃","Max. I₇"),(
("Training","60","0","0","0","1.70%","2.29e−7"),
("Training, larger","60","51","1","0","1.71%","6.17e−8"),
("External 28k","48","23","2","0","1.68%","2.17e−7"),
("External 2.1M","48","48","0","0","1.67%","2.18e−7"),
("Shared 2.1M","48","1","3","0","1.68%","2.25e−7")),sz:8.45pt,pad:4.35pt)
#caption("Table 12.",[Hits require all eight signs. Errors count individual signs against the edited model, eight per copy. Maximal $I$ values use the full velocity change on the first 192 test fields. $I_7$ is a fraction. Entries round to the displayed precision. The large-bank shared and separate arms target different fields.])

A forecast of the edited model from its seventh-degree coefficients matched 2,112 of 2,112 decisions. At degree three there were six errors, falling to one when adding the predicted movement to the known parent. A sign match here means agreement with the edited copy, including any failure to meet its target. The evaluator requires the edited weights, which are available after fitting the edit.

We also reran target selection for all 66 lists and regenerated the 264 edits. For every attempt the difference in weights between the two versions was below $1.61 times 10^(-7)$ of the original edit norm. The 2,112 signs agreed. Across the five settings, 123 attempts satisfied the requested signs and the projected constraints. Of these, 47 also passed the full quadratic check. These totals mix different budgets and selection rules.

#sub[Prediction away from the targets]
On the first 192 test inputs per parent, movement error $I_2$ lay between 0.9993 and 1.0001 across copies. The full quadratic can change slightly but explains little of the actual displacement. Using the cubic brought the maximum to 1.71%, and degree seven to below $2.30 times 10^(-7)$. On a separate 192-input evaluation per arm, the largest cubic discrepancy was 1.78% or less.

Across all 6,000 original test fields per copy, no more than four individual losses per copy stayed within the training tolerance of $10^(-7)$. The largest absolute relative change in pooled $P$ was 0.0156% or less. The median across copies of the mean absolute relative change in individual test losses was 0.0728%. The largest change in any one test loss was 8.18% after rounding. A small global shift can obscure many distinct changes on held inputs.

#sub[The scope of control]
Protected data include validation targets and exclude every test target. Equal loss does not imply equal predictions. No candidate in the external bank was used to fit a parent. Once chosen for an edit, those cases cease to be an independent evaluation of that edit. Budget failures describe this construction and search procedure. They cannot rule out a different feasible solution.
