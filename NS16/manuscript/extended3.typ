#import "style.typ": *
#section("21","Extended results")[When a poor predictor is easy to explain]
Earlier fits give a control for the interpretation of a small expansion error. We re-evaluated five saved maps in each of 21 matched settings. These comprise 12 sparse runs, four dense Gaussian runs and five wider networks described in #link(<sec22>)[Section 22]. All comparisons within a setting share the examples, ordering of sites, initialization and width. Each score uses 6,000 test fields.

#fig("scale",9,[Each dot is one setting. Vertical ticks show arithmetic means. The dashed lines mark copying the input in the left panel and the 10% reconstruction criterion on the logarithmic scale at right.])

#tab(("Fit","Input RMS","Mean P","Mean C₃","Mean E₃","Beats both","C₃ ≤ 10%"),(
("A6   Alternating","0.006","7.31%","0.0220%","0.388%","21","21"),
("A1   Alternating","1","23.13%","0.1904%","0.914%","21","21"),
("J6   AdamW","0.006","85.03%","0.0683%","0.059%","20","21"),
("J1   AdamW","1","142.20%","11,960%","11,671%","0","0"),
("R6   Frozen","0.006","90.78%","0.0042%","0.002%","21","21")),sz:8.35pt,pad:4.1pt,highlight:(0,4))
#caption("Table 16.",[The final columns count fits out of 21. “Beats both” requires lower error than copying the input and a fitted affine predictor. R6 fits only an affine output to random hidden features. This is a separate comparison. J6 and J1 use a different optimization procedure from J in #link(<sec03>)[Table 1].])

#sub[What is matched]
A6 and A1 use 1,500 full-batch alternating updates. J6 and J1 use minibatch AdamW with batches of 1,000 and 42,000 simultaneous updates. The learning rate follows a half cosine from 0.001 to 0.000002. Weight decay is 0.01. All four runs present 42 million examples, with different computation and gradient noise. Input RMS denotes the training scale after normalization. It affects both the fitted map and the range of the expansion.

With a small input scale the cubic follows almost all of the frozen network’s update despite that network missing most of the physical change. Under unit scaling even very high orders can fail. For J1 the mean $C_7$ exceeds 30,000 as a fraction. Finite Taylor accuracy depends on the operating range. Treating a small $C_d$ or $E_d$ as evidence of a useful physical model would give the wrong conclusion in these controls.

#section("22","Extended results")[How the earlier controls informed the study]
#sub[Field accuracy and reconstruction]
We also re-evaluated 46 developmental fits. Twenty-one of them are the A6 fits in #link(<sec21>)[Table 16], giving 130 distinct earlier checkpoints across these two analyses. Rows share training problems. The dense Gaussian draws match the sparse draws in expected power per wave. Wider networks use width 1,024 and viscosity 0.01. They exclude the joint occurrence of four specified waves from training and validation. The ten fits comprise two site permutations in each of five groups. The wider, more viscous regime changes multiple factors together.

#tab(("Historical comparison","Fits","Test P","Mean C₃","Mean E₃","Worst E₃"),(
("Alternating, sparse","12","8.79%","0.0221%","0.250%","0.261%"),
("Alternating, Gaussian","4","8.18%","0.0163%","0.199%","0.206%"),
("Alternating, wider","10","3.04%","0.0265%","0.869%","0.894%"),
("Transported head T","11","8.83%","0.0221%","0.250%","0.265%"),
("AdamW, RMS 0.03","4","75.12%","0.563%","0.716%","0.818%"),
("Longer AdamW","4","49.61%","0.982%","1.912%","2.055%"),
("Full-batch AdamW, A10","1","23.20%","0.625%","2.650%","2.650%")),sz:8.35pt,pad:4.35pt)
#caption("Table 17.",[Means of test ratios, except for the final column. The first three rows used 1,500 alternating updates. T jointly updates a transported readout and hidden parameters on S02–S12. Both minibatch AdamW rows use S02–S05. A10 is a development run on S01.])

The 11 T fits closely matched the corresponding alternating mean of 8.79%. Extending ordinary AdamW from 1,500 to 13,500 passes reduced the mean prediction error but increased both cubic discrepancies. A10 yielded 23.59% on 2,048 additional fields, distinct from its test score. We therefore use precise names for the conditioned optimizers in the primary comparison. We have no vanilla AdamW fit at the accuracy of #link(<sec03>)[Table 1].

#sub[An earlier case of complete target coverage]
For one S01 alternating fit, a rotation in the fourth hidden layer alone could realize every assignment of four sign pairs to four selected training fields, allowing repetition. We reconstructed all $4^4=256$ stored rotations and re-evaluated all 40,000 original examples for each. At a 0.75% movement budget every assignment succeeded. The minimum signed margin exceeded $1.06 times 10^(-5)$, the largest absolute relative individual loss change on protected data was below $3.45 times 10^(-9)$, and the largest relative full quadratic change was below $7.59 times 10^(-11)$. One held-out loss changed by 1.84%.

These are 256 solutions for one parent and one selected set of four fields. Replaying the stored rotations verifies their effects. #link(<sec18>)[Table 12] shows the failure of the same relative budget on training cases for much more accurate networks.

#section("23","Extended results")[Why the output layer matters for protection]
#sub[Comparing all attempted edits]
#link(<sec09>)[Section 9] decomposes the quadratic change into orthogonal parts. Use coefficient matrices in a symmetric tensor basis with off-diagonal products weighted by $sqrt(2)$. Put $L=norm(Q)_F$ for the full parent quadratic, $W_perp=W(I-Pi)$, and $a=frac(norm(D_h W Pi)_F,L)$. By the spectral norm inequality,
$ frac(norm(D_h W)_F,L) <= sqrt(a^2+frac(norm(D_h)_F^2 norm(W_perp)_2^2,L^2)) . $
The bound supplies a sufficient check for a given displacement, independent of whether it attained the requested eight signs. It uses the actual hidden quadratic change and so still requires the edited hidden parameters.

#tab(("Fit","Copies","Head outside","Max. projected","Max. full","Full pass","Bound pass"),(
("A","60","7.09e−10","2.65e−15","4.83e−11","60","60"),
("J","60","2.13e−4","2.63e−15","2.19e−5","0","0"),
("B","24","1.01e−4","2.64e−15","5.52e−6","0","0"),
("G","60","1.48e−4","2.74e−15","1.19e−5","0","0"),
("J64","60","1.37e−9","2.62e−15","6.67e−11","60","60")),sz:8.2pt,pad:4.3pt)
#caption("Table 18.",[Head outside is the mean $frac(norm(W_perp)_F,norm(W)_F)$. The next two columns are largest relative changes with the common denominator $L$. Pass uses $10^(-7)$. The sufficient test and direct measurement agree in this collection. A failed bound by itself would be inconclusive.])

#sub[Crossing heads and hidden maps]
After 64 joint updates the mean relative motion of J’s hidden parameters is $1.97 times 10^(-10)$. That of the head, including bias, is 0.609%. To gauge the functional effect of each change, we exchange the last affine map between J and J64 without further fitting.

#tab(("Hidden layers","Head J","Head J64"),(
("J","2.5161%","2.4858%"),
("J64","2.5122%","2.4848%")),sz:8.9pt,pad:4.4pt)
#caption("Table 19.",[Mean test $P$ across the three paired runs. Diagonal entries use complete models. Off-diagonal entries use artificial combinations of layers.])

The combined model’s test error is close to that obtained by changing only the head. Yet the norm of the prediction difference between J64 and the head-only swap averages 19.84% of the J-to-J64 movement, using ratios within runs. The residual norm ratio measures the remaining discrepancy. The head and hidden layer contributions can interact. Joint continuation also changes predictions and hence the near-boundary cases available for targeting. We do not interpret its success as a controlled effect of altering only the readout.
