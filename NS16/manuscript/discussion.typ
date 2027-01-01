#import "style.typ": *
#section("34","Discussion")[What the comparison establishes]
At matched accuracy, each alternating fit made fewer energy errors than its conditioned joint partner. Yet removing the local cubic at each unit’s own operating point reversed that advantage in every pair. The reversal has a scale and a direction. The local cubic predicts *which* fields change sign much more closely than a fitted radial shift. The lower-accuracy pairs in #link(<sec30>)[Section 30] give the opposite baseline ranking, so the comparison cannot support a general preference for one training method.

#sub[An interpretation with two limits]
The cubic response has two sources. Local third derivatives supply one. Composing quadratic responses across layers supplies the other. The first can be scaled while the second is retained through degree three. This observation explains why an activation intervention and a projection-preserving weight change probe different aspects of the map. Under the single-layer restriction in #link(<sec24>)[Section 24] the measurable cubic effect of the rotation comes entirely from an interaction between layers. The restriction is essential to that inference.

First, the ease of polynomial approximation has several possible explanations, including GELU, small input units, the short prediction interval and the readout’s conditioning. A random hidden network can also be easy to approximate. The evidence for a learned property comes from the agreement with the dynamics, the organization of the wave couplings, and the predicted responses to internal changes. Second, the expansion uses privileged access to the trained parameters. Changing basis can change the interpretation of a hidden coordinate. Our tests establish the behavior of the stated interventions in the given representation.

#sub[Physical scope and statistical scope]
All primary comparisons use an unforced, truncated, periodic flow at one viscosity, one grid and one short time interval. A sign error is a specific violation, with severity depending on its margin. Eliminating positive changes by rescaling an output is inexpensive. The freedom to impose a few errors in carefully selected cases should not be read as a repair method or a statement about turbulence over many steps. Nor do the data show how an autoregressive forecast would behave once it leaves the training distribution.

A stricter check counts fields that decay by too little, even when the sign is correct. The same reversal survives this test in each pair (#link(<sec26>)[Section 26]). Meeting the bound is only a necessary condition. A model could satisfy it by damping the input and still miss almost the entire update. The intervention also changes signals reaching downstream units. Its effect measures dependence on the chosen local response. It cannot by itself establish that a neuron represents viscosity or that the network has identified a continuum equation.

Matching a validation statistic does not equalize exposure, conditioning or computational cost. The main joint models use a conditioned parameterization. The ordinary AdamW controls in #link(<sec22>)[Section 22] never reached the same accuracy. We cannot attribute the measured effects to a single choice of optimizer. The training comparison has three paired runs. The additional checkpoints B and J share a trajectory within each run. Replaying the same trajectories and sampling more inputs can check the measurements, but neither increases the number of independent training runs.

#lead[*Conclusion.* Nearly additive changes to the velocity can jointly cross a physical threshold that every smaller intervention misses. The local cubic predicts much of that displacement. A seventh-degree expansion reproduces the observed sign errors, but agreement on a finite panel cannot identify a unique internal algorithm. The weight edits show that even fixing the projected quadratic response and individual losses leaves some boundary decisions free to move.]

#section("35","Research record")[Project roles, data and verification]
#sub[Who did the work?]
#block(width:100%,fill:tint,inset:10pt,above:6pt,below:6pt)[
  #set text(size:10.7pt,fill:ink)
  #set par(justify:false,leading:.48em,spacing:.65em)
  *#author* #h(5pt) #affiliation #h(9pt) #link("https://orcid.org/" + orcid,[ORCID #orcid]) \
  Lee set the research direction, requested comparisons at matched accuracy and asked whether the fitted models’ errors and responses to interventions could be recovered. Lee decided what material to prepare for external review.

  *OpenAI ChatGPT and Codex.* The tools contributed to experimental design, literature searches, analysis, interpretation, figures and much of the writing and revision. Codex also worked autonomously on substantial parts of the investigation. It proposed follow-up tests, wrote and ran simulation, training and evaluation programs, interpreted outputs and designed further tests in response.

  *Status.* The numerical claims come from solver and model runs and the associated analysis programs. This report has had no peer review. Full manual verification by the project lead and independent replication have yet to be established.
]
#sub[How to check the claims]
Enter #raw("NS16/") in the repository or extract #raw("NS16_repro.zip") and enter the same directory. It contains the report, model checkpoints, evaluation records, a worked example and the source for the tables and figures. Use Python 3.12 and NumPy as specified in the README.

#block(width:100%,inset:(x:9pt,y:8pt),stroke:(left:1.5pt+teal),above:7pt,below:8pt)[
  #set text(size:10.75pt)
  #set par(justify:false,leading:.5em,spacing:.8em)
  #raw("python -B try_example.py") \
  Evaluate three stored fields with polynomial coefficients and compare the margins with recorded predictions (#link(<sec17>)[Section 17]).

  #raw("python -B run.py audit") \
  Verify file hashes and rebuild numerical summaries from saved results. Keep the four optional companion ZIP files in the parent directory to check them too.
]
The #raw("quick") mode reruns the solver and four frozen networks on 6,000 S02 test inputs, with expansion checks on 2,048 fields. Full training and intervention tests require a CUDA GPU (#link(<sec27>)[Section 27]).

#sub[What differed on a Windows CPU?]
On Python 3.12.2, NumPy 2.2.4 and PyTorch 2.4.1, all ten core checks met the $10^(-9)$ tolerance. The largest absolute difference was below $6.31 times 10^(-10)$. Exact comparison failed. The input block had a different digest and 159 of 162 margins on three distinct fields differed by up to $1.74 times 10^(-7)$ parts per million. Every sign and all 40 displayed values in #link(<sec17>)[Table 11] agreed. The records and a separate diagnostic are included.

#sub[Where to find the main results]
Under #raw("manuscript/numbers/"), see #raw("paired.csv") for fresh inputs, #raw("orders.csv") for the two local removals, #raw("subset_flags.csv") for joint crossings, #raw("decisions.csv") for sign tests and #raw("rotations.csv") for weight edits.

#note[*Research record v1.0.0.* The date identifies this revision. The checks and analysis plans are internal records without independent time certification. This report is licensed under CC BY 4.0. #link("https://creativecommons.org/licenses/by/4.0/")[License terms].]
