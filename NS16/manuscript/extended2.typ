#import "style.typ": *
#section("19","Extended results")[What a linear readout reveals]
A fitted affine map on these fields does slightly worse than copying the input. We solved for the best affine velocity map on the input span using 28,000 training rows. On the 6,000 held-out fields its errors $P$ ranged from 1.00186 to 1.00205. Copying the input gives exactly one. Our next question is whether the even part of the nonlinear response becomes easier to read at successive hidden layers.

#sub[Measuring the even part]
For each layer, subtract the resting state from the average of the two activations at $x$ and $-x$. A separate linear probe predicts the physical coordinates of $frac(Y(x)+Y(-x),2)$. The target contains even orders beyond the quadratic. Center both feature and target matrices using 4,096 calibration fields. With centered features $A$ and target $B$ the coefficient matrix is
$ (M + lambda I)^(-1) A^T B, quad M=A^T A, quad lambda=10^(-8) "tr"(M)/512 . $
We add the target mean back for prediction on 2,048 disjoint fields. The score is pooled discrepancy divided by target norm. Probe fitting uses solver labels after the original network has been frozen.

#tab(("Probe","Layer 1","Layer 2","Layer 3","Layer 4"),(
("Initialized features","97.70%","97.67%","97.62%","97.63%"),
("Trained features","49.74%","35.84%","26.41%","2.03%")),sz:8.95pt,pad:4.5pt,highlight:(1,))
#caption("Table 13.",[Means over 12 fits with shared initializations within runs. Raw velocity gives 101.82%, componentwise squares 70.81%, and a permutation of calibration targets at the last layer 107.34%. The ridge effective dimension $sum_i frac(lambda_i (M),lambda_i (M)+lambda)$ at layer four exceeds 511.99. This is a high-capacity readout.])

#sub[Can familiar waves be recombined?]
From two disjoint sets of eight waves seen during training, exchange four waves each way. Each new support is absent even as a subset of any of that run’s 40,000 original examples. Each triple in each new support occurred at least 509 times in training. We use 64 such pairs per run with 16 new draws of amplitudes and phases per pair. Each wave carries its complex coefficient through the exchange. The sum of the new fields equals the sum of the old ones. Hence the contrast $D(F)=F(x'_1)+F(x'_2)-F(x_1)-F(x_2)$ cancels any affine prediction.

#tab(("Fit","Familiar","New","Contrast","E₂","E₃","E₇"),(
("A","2.474%","2.485%","2.403%","49.17%","0.89%","2.62e−9"),
("J","2.555%","2.563%","2.406%","39.50%","0.46%","2.48e−9"),
("B","2.387%","2.395%","2.292%","43.98%","0.52%","2.55e−9"),
("G","2.278%","2.289%","2.217%","41.87%","0.53%","2.59e−9")),pad:3.75pt,sz:8.4pt)
#caption("Table 14.",[Means of $P$ on familiar and new supports and on the contrast. The last three columns are maxima of the contrast reconstruction error relative to the network’s contrast error. $E_7$ is a fraction. This is recombination of familiar constituents under one fixed dynamics.])

#section("20","Extended results")[When numerical precision changes the result]
The readout combines a large near-identity component with a small nonlinear update. A rounding difference that is small relative to the state can be substantial relative to the error of that update. We recomputed all 6,000 original test fields per run using the same saved weights, first with the direct network and then with a rearrangement built from coefficients prepared in binary64.

#tab(("Fit","P₆₄","P direct₃₂","P split₃₂","P centered₃₂","E direct","E centered"),(
("A","2.520%","2.688%","2.774%","2.520%","37.32%","0.071%"),
("J","2.516%","2.771%","2.886%","2.516%","47.29%","0.074%"),
("B","2.393%","2.649%","2.764%","2.393%","48.90%","0.078%"),
("G","2.319%","2.572%","2.682%","2.319%","48.58%","0.074%")),sz:8.17pt,pad:4.7pt)
#caption("Table 15.",[Means of prediction errors and largest within-run discrepancies from the binary64 network, scaled by its error. Direct uses the library’s affine operator. Split uses a matrix product followed by an explicit bias addition. Centered evaluates a rearranged formula.])

The mean error of J is slightly lower than that of A in binary64. Both direct binary32 executions put A ahead. With the library affine operator, decisions relative to the binary64 map change on ten energy and thirteen enstrophy evaluations across all 12 fits. The centered implementation preserves the binary64 decisions on this panel. Agreement here is a property of this panel, including its limited number of positive events.

#sub[Computing the small update separately]
Let $g$ denote GELU. The nonlinear remainder has the exact integral form
$ g(q+z)-g(q)-g'(q) z = z^2 integral_0^1 (1-t) g''(q+t z) dif t . $
Use three-point Gauss–Legendre quadrature on the unit interval. The integrand uses $g''(a)=(2-a^2) phi(a)$ with $phi$ the standard normal density. We propagate the remainders through the linear paths, accumulating the resting offset, linear response minus identity and nonlinear contributions. The final addition restores the physical input. Each incoming deviation includes earlier nonlinear remainders. The integral is approximated and retains contributions beyond cubic order.

The two direct paths round the normalized input and evaluate batches of at most 2,048. The centered path rounds the physical input, uses coefficients compiled before rounding and batches of at most 768. All three use binary32 for the evaluation, with TensorFloat-32 disabled. Several numerical choices change together. The comparison gives reproducible execution specifications on this device.

#sub[Rechecking the positive signs]
For all 12 unmodified fits in the fresh panel, we recomputed each field flagged by either measure and one field with neither flag per block. We kept the stored coefficients and weights, used a 64-bit significand, direct trigonometric sums and 48 terms of the alternating GELU series. Absolute preactivations stayed below 1.46. Across 9,377 field–model evaluations, including 768 controls, all 8,914 recorded increases retained their signs and no additional increase appeared. The largest absolute change among positive margins was $3.80 times 10^(-7)$ ppm or less, against a minimum margin of 0.00455 ppm. Unflagged fields outside this sample were not checked at extended precision.

The near-threshold cases above test the nonlinear reference. #link(<sec27>)[Section 27] separately checks numerical variation when preparing the coefficients for the independent evaluator.

#lead[*Interpretation.* The centered computation is an alternative reader of a frozen network. Only the original binary64 evaluation defines the reference for our mechanistic claims. The tolerance on a protected loss cannot be carried over to low precision without testing it again.]
