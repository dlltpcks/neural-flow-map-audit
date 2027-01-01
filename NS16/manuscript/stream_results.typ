#import "style.typ": *
#section("25","Reconstruction")[Sign errors recovered from the weights]
We ran the separately implemented NumPy evaluator on every fresh field for all twelve maps. For each group of 8,192 inputs the worker received the input array and precompiled coefficients. The parent process recorded digests of the inputs and predictions before evaluating the nonlinear network on CPU for this comparison. Input draws and physical errors had already been evaluated in the GPU study. The archives are an internal record of this sequence, with no external time certification.

#tab(("Fit","Condition","K gains","FP","FN","Z gains","FP","FN","Max. ratio"),(
("A","Original","29","0","0","648","8","2","1.325%"),
("J","Original","202","3","0","2,707","28","11","0.755%"),
("B","Original","85","1","1","1,824","19","5","0.824%"),
("G","Original","185","1","1","3,234","18","12","0.811%"),
("A","Removed","88,097","180","214","10,959","26","40","2.242%"),
("J","Removed","1,553","3","10","4,214","3","9","2.045%"),
("G","Removed","5,908","19","17","6,667","11","14","1.930%"),
("A","Doubled","0","0","0","23","0","0","2.243%"),
("J","Doubled","28","2","0","1,684","3","1","2.045%"),
("G","Doubled","7","0","0","1,529","5","4","1.931%")),sz:8.3pt,pad:3.75pt,cols:(auto,1fr,auto,auto,auto,auto,auto,auto,auto),left:(0,1))
#caption("Table 21.",[Each row uses 1,572,864 fields. Original rows compare the cubic reconstruction with the parent. The others compare $R_7 + (r-1)D$ with the actual network at gain zero or two. Gains count increases by the network under that condition. FP and FN count extra and missed increases by the formula. The last column is the largest within-run $E_3$ on original rows and $I$ on edited rows.])

For the parent, the largest $C_3$ was 0.0336%. The largest $C_7$ and $E_7$ were $1.19 times 10^(-10)$ and $4.70 times 10^(-9)$ as fractions, rounded. Each field contributes two decisions for each of four fits within its run. Thus $3 times 524288 times 4 times 2 = 12582912$ comparisons reuse inputs. The cubic evaluator disagreed 110 times. The seventh-degree evaluator missed no gains and added none. Its nonzero $E_7$ still detects a velocity discrepancy.

#sub[Why compare rare decisions separately?]
A predictor that always reports a decrease would agree with the parent on more than 99.92% of the decisions. It would miss all 8,914 increases. The cubic evaluator missed 32 and added 78. For example, it missed none of J’s 202 energy increases but added three. In A the energy counts of 10, 8 and 11 are too small for run-by-run rate claims, despite exact observed agreement. We retain every row of the comparison.

#sub[Which tests count as a pass?]
Our initial threshold was 10% on $C$. We additionally required $E<=0.10$ and $I<=0.10$ on the relevant comparisons. The historical sign test for a fixed run, fit and quantity requires $10 ("FP"+"FN")<=N_(+)$ if the corresponding network has at least 20 increases. Below 20 we report counts and withhold judgment. We apply that convention separately to the new panels.

For the original decisions 21 of 24 comparisons passed at degree three, 0 failed and 3 had too few increases. At degree seven the counts were 21, 0 and 3. The extra gain-change forecasts gave 24 passes, 0 failures and 12 low-count cases out of 36. Each case is listed in the decision ledger. A low-count result offers no rate guarantee, even when all observed decisions agree.

#note[*Scope of the forecast.* The edited rows change only the local cubic contribution in the reconstruction. They do not use the observed parent output. The measured interventions also change higher orders, so residual sign mistakes can remain. The layer-specific test in #link(<sec12>)[Section 12] uses a different, explicitly quadratic disturbance.]
