#import "style.typ": *
#section("10","Methods")[Flow, observations and model selection]
#sub[Reference dynamics]
We use the periodic square $[0,2 pi)^2$ and zero spatial mean. The retained set $Lambda$ contains all integer frequencies with $0 < norm(k)_∞ <= 5$. With $Pi_Lambda$ denoting spectral truncation, the velocity $u$ and vorticity $omega$ obey
$ partial_t omega = -Pi_Lambda (u dot nabla omega) + nu Delta omega, quad
  hat(u)_k = frac(i (k_2, -k_1),norm(k)^2) hat(omega)_k . $
Here $nu=0.0025$. We evaluate products on a $16 times 16$ grid and truncate each derivative evaluation. A quadratic product reaches frequency 10 in each coordinate, so wrapping by 16 cannot alias back into $Lambda$. A classical fourth-order Runge–Kutta integrator takes eight equal substeps over 0.01. In continuous time, advection cancels in both balances by periodicity and incompressibility. The orthogonal truncation preserves the inner products. For $M=K$ or $Z$ on the physical span, diffusion gives $M'=-2 nu sum_k norm(k)^2 M_k <= -2 nu M$, where $M_k$ is the nonnegative modal contribution and the mean is zero. Thus $M(t+h)<=exp(-2 nu h) M(t)$. We check the discrete updates separately. To test the reference independently we summed the Fourier convolution directly with 16 substeps on the first 64 test fields of each run. The largest pooled discrepancy across runs was below $4.78 times 10^(-11)$ of the step norm.

For each field, draw the number of active wave pairs uniformly from the integers 8 through 24. Sample that many of the 60 conjugate pairs without replacement. For each selected vorticity mode, draw an independent amplitude uniformly from 0.25 to 0.75 and a uniform phase over a full turn, then fill its conjugate. For each run we draw 28,000 training, 6,000 validation and 6,000 test fields independently. Each sample consists of an initial velocity and its next velocity. The site permutation is shared between input and target and keeps the two components at a site together. The data have spatial correlations even with the site labels removed. #link(<sec27>)[Section 27] describes the checks for duplicated draws.

#sub[Parameterization and choice of checkpoint]
We use row vectors and five affine maps. Let $s$ be the training input root mean square divided by 0.006. With four hidden layers of width 512,
$ h_0 = frac(x,s), quad h_j = g(h_(j-1) W_j + b_j), quad F(x) = s(h_4 W_5+b_5). $
Here $g(t)=t Phi(t)$ with $Phi$ the standard normal cumulative distribution. We initialize each affine weight uniformly within $plus.minus 1/sqrt(512)$ and each bias at zero. Gradients of the field fit use the whole training split and the sum of squared residuals divided by the squared norm of the target. Hidden updates use binary32. Validation uses a binary64 copy with the fitted or folded head. For A we refit the head in binary64 on the saved hidden map. For G the initialization gradient uses a half factor in the objective. Its frame is normalized before use.

#tab(("Pair","A test","J test","B test","G test","J phase 3","B phase 3"),(
("S02","2.522%","2.505%","2.361%","2.333%","4,760","8,280"),
("S03","2.524%","2.526%","2.358%","2.304%","4,800","8,120"),
("S04","2.515%","2.517%","2.460%","2.318%","6,000","8,040")),pad:4pt,sz:8.65pt)
#caption("Table 5.",[Held-out test errors and selected steps within the last joint phase. We minimize the absolute log ratio of validation errors to the selected A across logged points in joint phases two and three for J. B minimizes validation error in phase three. For A and G the last step was the validation minimum in all three runs.])

S01 guided development. We refined validation matching after S02 and used the test splits repeatedly. We specified the new-field comparison after seeing historical results but before drawing those fields. Later tests of individual local terms and layers reused this panel.

#section("11","Methods")[Which parameters were updated together?]
#sub[Alternating regression]
A uses 6,300 hidden updates. For centered final features $H_c$ and target $Y_c$ solve the normal equations for $W$ by binary64 Cholesky factorization without a ridge. Fit the intercept by matching means. Hold the readout fixed for a hidden Adam step #cite("adam"). Its learning rate is 0.002 times $0.05+0.95 frac(1+cos(frac(pi j,6300)),2)$ at zero-based update $j$. The saved network has an ordinary affine head. This use of separability is related to variable projection in supervised learning #cite("varpro") and PDE approximation #cite("dong"). Here the surrogate receives pairs of velocities.

#sub[Conditioned joint procedures]
For $n=28000$, J and B use centered training inputs whitened along covariance eigenvectors with eigenvalue greater than $10^(-10)$ times the maximum. Denote the resulting column frame by $S$, normalized to $frac(S^T S,n)=I$. At each step form $mu$ as the mean of hidden matrix $H$, and $C=frac(S^T (H-mu),n)$. Use trainable arrays $B_0,U,a$ to produce
$ W=B_0+C^T (C C^T)^(-1) (U-C B_0), quad b=a-mu W . $
We solve the small linear system in binary64. For full row rank $C$, every head can be represented by setting $B_0=W$, $U=C W$ and $a=b+mu W$. We differentiate through these coordinates and update the hidden layers and all three arrays simultaneously. Labels enter via the same field loss. Although the represented head is unrestricted, the optimization geometry is specialized.

G instead constructs a frame from the right singular vectors of the initial first-layer gradient in the library’s output-by-input convention. Retain singular values at least $10^(-7)$ of the largest, weight directions by the square root of their relative singular values and normalize the frame to Frobenius norm $0.006 sqrt(512)$. Propagate this frame analytically through the hidden derivatives at rest. For the mean proxy add the propagated quadratic trace to the resting state. Fold the head as above and pull the ordinary parameter gradients back through the map. The frame therefore depends on the labels through the initial gradient.

#tab(("Path","Steps","Hidden","Free head","Frame / bias"),(
("Joint I","6,300","0.0028","0.045","0.00012"),
("Joint II","12,600","0.00095","0.016","1.8 × 10⁻⁷"),
("Joint III","8,400","0.00062","0.012","8.6 × 10⁻⁸"),
("Gradient I","6,300","0.0028","0.045","0.00012"),
("Gradient II","13,800","0.00135","0.024","5.4 × 10⁻⁷"),
("Gradient III","19,500","0.00095","0.018","2.3 × 10⁻⁷")),pad:3.6pt,sz:8.5pt)
#caption("Table 6.",[Base learning rates. Restart from each phase’s validation winner. AdamW #cite("adamw") uses zero weight decay, moments 0.9 and 0.999 and epsilon $10^(-12)$. A uses the same epsilon.])

For normalized step $t=j/(n_"steps" - 1)$ the cosine multiplier decays from 1 to 0.003 for hidden and free-head rates. For frame and bias it reaches 0.0001 at half time and stays there. Joint III additionally ramps over 200 updates. Gradient II and III multiply by $min(1,0.015+90 t)$. Gradient I has no ramp.

#sub[Continuation J64]
For 64 steps starting at J, compute the hidden gradient $g_h$ of the half-sum of squares and the output derivative $L_h$ with respect to hidden parameters. Subtract $0.2 frac(norm(g_h)^2,norm(L_h g_h)^2) g_h$. Simultaneously regress residuals on centered final features with intercept, ridge $max(lambda_min,10^(-12) lambda_max)$ from their unnormalized Gram spectrum and damping 0.30. Subtract that correction from the head. Both directions use the same binary64 snapshot. We evaluate the endpoint.

#section("12","Methods")[Reconstructing decisions from the weights]
#sub[Compilation and information access]
At zero input we extract the preactivations, the first seven activation derivatives divided by their respective factorials, the affine response and the linear paths linking the inputs, layers and outputs. We permute and rescale the internal coordinates with compensating changes to the coefficients. The compiled file contains these derived arrays and alignment metadata for interventions. It retains substantial information about the original network.

A separate NumPy process receives only the compiled coefficients and input velocities. It computes truncated products by convolution of coefficient arrays, adding local nonlinear terms and propagating them along the linear paths. It never evaluates a GELU, calls the learned map or solves a flow equation. We record digests before comparing with either reference. This is a white-box functional reconstruction. Excluding permutation and scale metadata, the compiled evaluator stores 3,944,960 scalar entries. The original map has 1,313,280 parameters including biases. The reconstruction uses about three times as many scalars as the original map.

#tab(("Fit","C₃","E₃","I₃","C₇","E₇","I₇"),(
("A","3.33e−4","1.32e−2","2.11e−4","1.21e−10","4.81e−9","1.17e−10"),
("J","1.91e−4","7.56e−3","1.86e−4","3.26e−11","1.29e−9","5.61e−11"),
("B","1.97e−4","8.23e−3","1.99e−4","3.42e−11","1.44e−9","5.30e−11"),
("G","1.90e−4","8.22e−3","2.02e−4","3.28e−11","1.40e−9","4.54e−11")),sz:8.1pt,pad:4pt)
#caption("Table 7.",[Largest observed ratios across each family in the isolated evaluator, rounded. $C$ and $E$ use 2,048 fields per run. $I$ includes each of four local quadratic removals on 256 fields. These figures are fractions. The metric $I$ here uses the displacement under a hidden quadratic edit. The weight edits in #link(<sec18>)[Section 18] induce different displacements on other samples.])

#sub[Hidden interventions and complexity controls]
For the $j$th layer’s incident linear term $z_1$, subtract $c_2 z_1^2$ from its post-activation value and evaluate the remaining network. Supply the same disturbance to the compiled computation at degree two. All 48 layer-by-fit comparisons at each of degrees three and seven pass the four checks below. No weights change.

We require $I<=0.10$, cosine above 0.99, and under 5% of displacement energy on the least responsive quarter of coordinates predicted per input. On the first 64 fields the projection coefficient along the predicted change must be closer to one than any of eight signed permutations of the same per-field length. At degree three the lowest observed cosine exceeded 0.9999999. The quiet-quarter share peaked at 0.624% or less.

Reversing the cross contribution or cycling its incident quadratic coordinates makes a separate control. On the 512 fields with largest predicted discrepancy under reversal, each control produced at least 52.5 times the complete cubic’s reconstruction error. The selection rule uses differences between candidate calculations.

#sub[Decision fidelity]
The larger signed panels use the equivalent order recurrence in binary64. They test energy and enstrophy gains against the original model, separately from the calibration against the flow. Near a zero margin a faithful vector approximation can still give the wrong decision. #link(<sec16>)[Sections 16] and #link(<sec25>)[25] give the discrepancies. On the 205 of 2,048 fields with largest squared prediction error per fit, the largest $E_3$ over the twelve fits is 1.814% or less and the largest $E_7$ is below $8.30 times 10^(-9)$. Both orders match every gain decision on the full 2,048-field panels. The maps produced only two energy gains and 43 enstrophy gains in those panels combined.
