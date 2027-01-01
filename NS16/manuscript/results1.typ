#import "style.typ": *
#kicker("Scientific machine learning   /   Fluid dynamics") <sec01>
#block(above:2pt,below:14pt)[
  #set text(size:21.9pt,font:sans,weight:"bold",fill:navy,hyphenate:false,tracking:-.33pt)
  #set par(leading:.5em,justify:false)
  Dissipation errors in neural flow maps \
  at matched accuracy
]
#identity
#openhead([Abstract],first:true)
How do neural predictors with nearly identical average errors differ in the way they dissipate energy? Networks with four hidden layers predict one step of an unforced, truncated two-dimensional Navier–Stokes flow. Across three matched pairs and 1,572,864 fresh fields, mean relative update errors were 2.528% for alternating optimization and 2.525% for conditioned joint optimization. Energy fell in every reference solution. The networks predicted 29 and 202 energy gains, respectively, with only one field in common. In a post hoc intervention, removing just the local cubic term of each hidden activation reversed the ordering in every pair, yielding 88,125 and 1,553 gains. The ordering also reversed for enstrophy gains. Of 88,096 new energy gains in the alternating fits, 43,370 required removal in all four layers despite nearly additive velocity shifts. Separately, a seventh-degree Taylor expansion derived from the weights reproduced all 12,582,912 energy and enstrophy decisions across twelve fitted maps, including 8,914 erroneous gains. In intervention tests, weight rotations preserved the projected quadratic response and 34,000 individual losses to numerical tolerances. All eight requested signs were attained in 48 of 48 attempts on model-specific boundary cases and one of 48 on shared cases. Requiring preservation of the full quadratic response reduced the former count to 24. Matched accuracy can conceal large differences in reliance on a local computation, and the freedom to change decisions depends on which cases are targeted.

#openhead[1   What determines a sign error?]
Let $x$ be an input velocity field, $Y$ the solver’s next field and $e$ the network’s prediction minus $Y$. The predicted change in squared speed is
$ norm(Y + e)^2 - norm(x)^2 = (norm(Y)^2-norm(x)^2) + 2 ⟨Y, e⟩ + norm(e)^2. $
The first term is negative on every field studied in the primary comparison. At fixed squared loss, the direction of $e$ determines whether the last two terms overcome that loss of energy. A tiny displacement can change the sign when the prediction lies close to the boundary.

Which computations in the fitted networks produce such displacements? The networks use the Gaussian error linear unit (GELU) throughout their hidden layers. The analysis separates three objects. The original networks make predictions. A polynomial evaluator forecasts changes from the weights. Copies of the networks then undergo interventions to test those forecasts.

#lead[*One field, two different mistakes.* On the field in #link(<sec17>)[Section 17], the solver loses 225 parts per million of its energy. The joint fit predicts a gain of 8. The alternating fit predicts a loss of 36 but gets the sign of the enstrophy change wrong. The NumPy example includes this field.]

#guide((
  ("02","Prior work"),("03","Matched predictions"),("04","Cubic terms"),
  ("05","Activation edits"),("09","Weight edits"),("10","Methods"),
  ("17","Worked example"),("24","Inverse problem"),("25","Sign predictions"),
  ("26","Error severity"),("27","Verification"),("31","Cubic removal"),
  ("33","Layer interactions"),("34","Discussion"),("35","Data and disclosure")))

#section("02","Context")[What the experiment adds]
Neural operators learn maps between physical fields. Dissipative models can also be designed to control their long-time behavior #cite("fno","diss"). A different line of work examines nonlinear mode couplings in trained operators, stability and receptivity, spectral response, and the imprint of the numerical method #cite("ho","fluid","stability","spectral","num"). These studies motivate our choice to ask about a specific, falsifiable feature of a learned update. Our target is a direct velocity map on a fixed grid, with spatial locations permuted before fitting.

Fluid closures provide an instructive precedent. Portwood et al. used differential sensitivity to interpret neural scalar fluxes #cite("portwood"). Jakhar et al. traced errors in energy transfer to limitations of an inferred gradient closure #cite("jakhar"). Symmetry constraints can also guide inference of an interpretable closure for two-dimensional turbulence #cite("ugliotti"). In our setting the target is a complete truncated time step. We use the nonlinear interactions to examine the trained predictor itself.

#sub[Equal prediction errors leave other properties open]
Predictive multiplicity and underspecification describe how models with competitive scores can disagree on individual decisions or deployment properties #cite("multiplicity","under"). Time-series forecasts can even disagree about the direction of a change #cite("temp"). PDECheck shows that similar prediction scores can conceal differences in time-composition consistency #cite("pdecheck"). Here we pair networks on the same fields, count discrepancies in two dissipating quantities, and estimate the change in their ordering under an intervention defined in hidden units.

#sub[Mechanisms require tests on the original computation]
Sparse probes, learned dictionaries and steering experiments have already located physical features or modified behavior in fluid, reaction–diffusion and physics-informed networks #cite("murky","sae","pinn","gray"). Zheng and Xu edit weather models using physical diagnostics and test removed contributions by reinjection #cite("wx"). We isolate orders of the local activation in a small dense model. We ask whether a formula fixed by the original weights predicts the direction and magnitude of the resulting change.

Polynomial representations, high-order differentiation and expansions of neural computations have a substantial history #cite("n2p","hope","poly","jets"). Reproducing mistakes is also an established test for candidate mechanisms #cite("errors"). Other work addresses identification of hidden parameters in restricted architectures #cite("extract"). Hidden decompositions can be ambiguous, and some interventions can give a misleading account of how a model normally works #cite("ill","id","causal"). We therefore report task accuracy, the fidelity of a numerical reconstruction and direct tests on edited copies separately. The reported scores are finite-sample observations. They do not provide a sequential guarantee of intervention fidelity #cite("cert").

#sub[Which properties can stay fixed while decisions move?]
Previous work studies edits that preserve function, low-curvature directions, Fisher-guided protection, orthogonal updates and the deliberate selection of predictions within a class of accurate models #cite("paths","crisp","guard","ortho","adv"). In this experiment the protected quadratic is the second-order *input response of the predictor*. A curvature constraint on the loss with respect to parameters would protect a different quantity. We pair the input-response constraint with every training and validation loss and report the unsuccessful edits. 

#sub[What would count against the explanation?]
If the relevant displacement lies along the input, a radial shift of the same size and orientation should identify the affected fields. If the training losses and projected quadratic response determine the signs on training inputs, rotations that preserve those quantities should leave the signs unchanged. We test both predictions and report where the proposed alternatives succeed.

#section("03","Results")[Matched field errors, different dissipation]
Each network reads two components of velocity at 256 sites and predicts both components after one time step. The reference system is periodic, viscous, unforced and truncated to 120 real degrees of freedom. The networks see input–output pairs with a fixed permutation of sites. There are no derivative, energy or mode labels in the field loss.

The primary comparison uses three pairs of trained networks, S02–S04. Each pair shares a data draw, site permutation and initial hidden parameters. *A* alternates between a least-squares readout and hidden-weight updates. *J* updates all layers simultaneously in coordinates conditioned on the training inputs. We selected J by proximity to A’s validation error. *B* is the lowest-validation-error checkpoint in J’s last phase. *G* conditions joint optimization using an initial gradient. These comparisons allow different training budgets. #link(<sec10>)[Sections 10] and #link(<sec11>)[11] give the selection rules and schedules.

$ P = frac(norm(F(X)-Y)_F,norm(Y-X)_F), quad K(x)=norm(x)^2, quad Z(x)=sum_(j=1)^120 w_j (x v_j^T)^2 . $
For the relative update error $P$ we concatenate fields within a run. Copying the input gives 1. The $v_j$ form an orthonormal basis of the physical velocity space and $w_j$ is the squared wavenumber. $K$ uses the entire prediction, $Z$ its physical projection. Constant factors cancel in comparisons of signs. We count a gain when the predicted statistic strictly exceeds its input value.

#tab(("Fit","Val. P","Test P","New P","K gains","Z gains"),(
("A   Alternating","2.531%","2.520%","2.528%","29","648"),
("J    Joint, matched","2.528%","2.516%","2.525%","202","2,707"),
("B   Joint, best","2.405%","2.393%","2.402%","85","1,824"),
("G   Gradient frame","2.324%","2.319%","2.324%","185","3,234")),sz:8.95pt)
#caption("Table 1.",[The first three columns after the fit name average three within-run ratios. Counts pool 524,288 new fields per run. The reference solver decreased both quantities on every new field. Validation and test each use 6,000 fields per run. B shares a trajectory with J.])

#fig("matched",1,[Within each fixed pair, 95% percentile intervals resample 64 blocks of 8,192 new fields, jointly for A and J. The field error ratio is close to one in all three pairs. The energy contrast keeps its sign across pairs. The intervals quantify variation across inputs, conditional on each trained pair.],hgt:94%)

Of the 230 fields on which at least one matched model predicted an energy gain, 28 occurred only in A, 201 only in J and one in both. Projecting predictions before measuring energy left the aggregate counts unchanged. For enstrophy the respective counts were 201, 2,260 and 447. A lower mean error in B or G also did not ensure fewer energy mistakes than A.
