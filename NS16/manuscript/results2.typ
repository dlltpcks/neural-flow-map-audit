#import "style.typ": *
#section("04","Results")[Separating two sources of a cubic response]
Kinetic energy is quadratic in velocity. What degree of approximation to the network’s velocity is needed to recover an energy decision? For fixed weights and time step, let $T_j (x)$ be the coefficient of $lambda^j$ in the Taylor expansion of $F(lambda x)$ about $lambda=0$. At full amplitude, the degree-$d$ approximation is $R_d (x)=sum_(j=0)^d T_j (x)$.

At a hidden unit, let $q$ denote the preactivation at zero input (rest). Expand its deviation as $z(lambda)=lambda z_1+lambda^2 z_2+lambda^3 z_3+O(lambda^4)$. Write $c_j=frac(g^((j)) (q),j!)$ for the GELU coefficients #cite("gelu"). The transmitted third-order coefficient is
$ h_3 = c_1 z_3 + 2 c_2 z_1 z_2 + c_3 z_1^3 . $
The last term is generated locally. The middle term mixes a linear signal with a quadratic signal generated upstream. Propagating both through downstream linearized layers gives $T_3=D+H$, with $D$ the sum of local cubic emissions and $H$ the sum of products between orders one and two. We can alter one source while leaving the other fixed through third order.

#fig("errors",2,[*Left.* Largest $E_d$ over the three pairs within each family on 2,048 reconstruction fields per run. *Right.* Mean norms of $D$ and $H$, divided by the norm of the model’s own error. The two vectors need not be orthogonal. The larger local component in A motivates the intervention in #link(<sec05>)[Section 5].])

#sub[Three denominators for three questions]
Let $X$ be a batch of inputs and $Y$ the solver outputs. Write $F$ and $R_d$ for the network and polynomial outputs on $X$. For an intervention, $Delta$ denotes the edited value minus the original.
$ C_d = frac(norm(R_d-F),norm(F-X)), quad E_d = frac(norm(R_d-F),norm(F-Y)), quad I_d = frac(norm(Delta R_d-Delta F),norm(Delta F)). $
Norms pool fields and output coordinates. $C_d$ asks how much of the model’s update is missed. $E_d$ asks how large the discrepancy is relative to the error we seek to explain. $I_d$ compares changes between two computations on exactly the same inputs.

The quadratic captures much of the update. Yet its discrepancy is 54–65% of the model’s own error for A and J, rounded to whole percentages. Including the two cubic sources lowers the maximum to 1.33% across all 12 networks. Keeping only the local cubic or reversing the sign of the cross-layer products leaves much larger errors. #lead[*What the expansion tests.* The network evaluates affine maps and GELUs. The evaluator uses the fitted weights to build a polynomial approximation. Agreement of the two on a sign test cannot identify a unique circuit or prove exact polynomial equality. To test the role of $D$, we change the activations in a copy and predict the output shift.]

#section("05","Results")[Odd-term removal reverses the ranking]
In a copy of each network, replace the activation at every hidden unit, with $z$ measured from its resting preactivation $q$, by
$ g_r (q+z) = g(q+z) + (r-1) ( frac(g(q+z)-g(q-z),2) - g'(q) z ) . $
The weights and biases stay fixed. The replacement preserves the value, slope and all even derivatives at $q$. It scales every local odd order from degree three onward by $r$. Induction through the layers leaves $T_0,T_1,T_2$ fixed and gives $T_(3,r)=H+r D$. Thus the predicted displacement to third order is $(r-1)D$. We measure gains after all four altered layers have run.

*Where the local term comes from.* The even-plus-linear symmetry of exact GELU gives $g(t)-g(-t)=t$ #cite("expand","even"). With all preactivations at rest equal to zero the edit would vanish at every amplitude, while cross-layer cubic products could remain. In general $g'''(q)=(q^3-4q) phi(q)$, where $phi$ is the standard normal density. The shift of the resting operating point makes a local cubic possible. This shift includes propagated biases from earlier layers.

#fig("dose",3,[Seven activation gains on a historical panel with 786,432 independent fields and their negatives across the three pairs. Counts use a log scale for one plus the count. At $r=1$ the original ordering holds. At $r=0$ A crosses both thresholds most often. Lines connect measured settings.],hgt:96%)

#tab(("Model and setting","P","Energy gains","Enstrophy gains"),(
("A   Original","2.528%","29","648"),
("A   Removed","2.624%","88,097","10,959"),
("A   Doubled","2.664%","0","23"),
("J    Original","2.525%","202","2,707"),
("J    Removed","2.538%","1,553","4,214"),
("J    Doubled","2.531%","28","1,684")),sz:8.7pt,pad:3.35pt,highlight:(1,4))
#caption("Table 2.",[Separate replication on the new fields of #link(<sec03>)[Table 1]. All rows use the same 1,572,864 inputs without artificial negatives. Original, removed and doubled correspond to $r=1,0,2$. Removal reverses both rankings in all three pairs.])

Doubling the nonlinear odd response eliminates A’s observed energy gains, increases its mean prediction error and leaves 23 enstrophy errors. Removing that response yields 88,097 energy gains in A. The isolated cubic removal in #link(<sec31>)[Section 31] yields 88,125 on the same fields.

#section("06","Results")[Which fields cross the energy threshold?]
#sub[Does the direction matter?]
A radial correction is a plausible explanation for the effect on energy. We fitted a single scalar $a$ to approximate $D(x)$ by $a norm(x)^2 x$ on 4,096 separate calibration fields. A second control used the *actual norm* of $D(x)$ on each field, pointing along the signed input. A third control permuted coordinates and flipped signs in the forecast. For removal we subtract each approximation to $D$ from the original output, then compare it with the network evaluated at $r=0$.

#tab(("Fit","Displacement model","K gains","Extra","Missed","I"),(
("A","Local cubic","43,972","95","111","2.20%"),
("","Fitted radial","41,175","3,425","6,238","69.41%"),
("","Same length, radial","98,872","54,884","0","74.53%"),
("","Permuted and signed","17","0","43,971","141.46%"),
("J","Local cubic","699","3","2","2.01%"),
("","Fitted radial","684","83","97","87.50%"),
("","Same length, radial","3,637","2,939","0","101.44%"),
("","Permuted and signed","91","0","607","141.36%"),
("G","Local cubic","2,969","11","8","1.85%"),
("","Fitted radial","3,553","866","279","84.11%")),left:(0,1),cols:(auto,1fr,auto,auto,auto,auto),sz:8.65pt,pad:3.85pt,highlight:(0,4,8))
#caption("Table 3.",[Per family, 393,216 draws independent of calibration and their negatives. The altered networks predicted 43,988, 698 and 2,966 energy gains, respectively. Counts compare each displacement forecast with those decisions. $I$ is the mean of three pooled within-run ratios. The unaltered neural output supplies the baseline for this assay.])

A radial fit can nearly match the *number* of J’s energy gains and still miss 97 observed gains and add 83 spurious ones. The local cubic misses two and adds three on the same fields. Across all non-unit settings of #link(<sec05>)[Figure 3], the largest within-run relative error for the local cubic displacement was 2.245% after rounding. A small displacement error need not reproduce signs close to zero.

#sub[If the objective were only to suppress increases]
Because both diagnostics are positive quadratic forms on the physical span, one can rescale the output $y$ by
$ s = min(1,sqrt(K(x)/K(y)),sqrt(Z(x)/Z(y))) . $
We ignore a ratio with zero denominator and apply a tiny safety margin when a constraint binds. This external correction removes every observed gain on the new panel while moving mean $P$ by less than 0.0002 percentage points per family. It uses the physical definitions and no next-step labels. Projection methods have a broader history in PDE learning #cite("project","terms"). This simple correction uses the two thresholds directly. It tells us little about how the original network came close to those thresholds. The displacement tests ask whether a calculation from the weights predicts which fields will cross them after changing the hidden response.
