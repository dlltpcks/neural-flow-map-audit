#import "style.typ": *
#section("28","Information and identification")[What can one learn from outputs alone?]
The hidden interventions in #link(<sec12>)[Section 12] require internal access. To isolate the evidence available from ordinary input–output queries, we give a second implementation only a callable for the final velocity, 28,000 unlabelled training inputs and the fields to predict. It receives no derivatives, architecture, grid, simulator or fitted parameters. The restriction is imposed through the inputs to the routine.

#sub[Interpolating a cubic on the observed span]
Diagonalize the uncentered input second moment and retain eigenvalues above $10^(-8)$ of the largest. The resulting 120 orthonormal directions give a frame $B$ with directions as rows. In coordinates $z=frac(x B^T,h)$, use $h=0.5$ in physical velocity units. Query zero and both signs of the single directions at one and two units, all pair sums and differences, and all sums of three distinct directions. This costs 590,721 synthetic fields per fit. Many probes are outside the training distribution.

Write $O(v)=frac(F(h v B)-F(-h v B),2)$ and use $e_i$ for a unit coordinate. A cubic restricted to one axis has a cubic coefficient $frac(O(2 e_i)-2 O(e_i),6)$. Subtract this from $O(e_i)$ to obtain the linear term. For a pair, remove the two univariate responses from the odd sum and difference. Half the sum and half the difference of those residuals separate the two mixed cubics. For a triple, subtract the three odd pair sums and add back the three single terms. The even part supplies squares directly after subtracting rest. Half the difference of the even pair sum and pair difference supplies the mixed quadratic.

#tab(("Fit","Quadratic C","Cubic C","Cubic E","Reversed C"),(
("A","0.01646","0.000333","0.01321","0.02161"),
("J","0.01410","0.000191","0.00755","0.01783"),
("B","0.01438","0.000197","0.00823","0.01854"),
("G","0.01320","0.000189","0.00822","0.01767")),sz:8.8pt,pad:4.4pt)
#caption("Table 24.",[Largest ratios across three runs on the 2,048 fields of #link(<sec12>)[Section 12]. The last control reverses just the coefficients with three distinct indices. All entries are fractions.])

We accumulated predictions as the 295,240 degree-three monomials were generated. Each implementation committed to its predictions before scoring. The earlier calculation used the even sum with the two square terms subtracted. Both rules agree for a true cubic. The largest absolute change in $E_3$ after reimplementation was below $2.4 times 10^(-7)$. The setting of $h$ was exploratory on S02.

#fig("endpoint",11,[Horizontal velocity on the first S02 field. Blue is negative, orange positive. The field errors relative to the solver share a scale. The last column is magnified. $E$ here uses both components on this single field.],hgt:92%)

#lead[*Implication.* A dense functional surrogate can predict the field error closely without ever observing an internal layer. This interpolation does not identify how the network divides its cubic response between $D$ and $H$.]

#section("29","Information and identification")[What a cubic cannot identify]
There is a separate obstruction even for one centered GELU. Suppose its incident and outgoing scales are unknown. Write $g(b)=b Phi(b)$ and let $phi$ be the standard normal density. For $b in {0,2}$ take
$ r_b = frac(2 g'(b),g''(b)), quad a_b = frac(1,r_b g'(b)), quad
  f_b (z) = a_b (g(b+r_b z)-g(b)). $
Both scales are well defined since $g'(b)=Phi(b)+b phi(b)$ and $g''(b)=(2-b^2) phi(b)$. The constant, linear and quadratic coefficients of both functions are $0,1,1$. The cubic is zero because $g'''(b)=b (b^2-4) phi(b)$. But the fourth coefficient is
$ frac(g'(b)^2 g^((4)) (b),3 g''(b)^3)
  = cases(-frac(pi,12) &"for " b=0, -frac(g'(2)^2,3 phi(2)^2) &"for " b=2). $
The second value is less than $-4/3$. The same low-order record thus permits different analytic functions. This example concerns a scalar with free signed scales. It gives no count of indistinguishable fits satisfying the loss constraints of #link(<sec14>)[Section 14].

The ambiguity does not depend on roundoff. More generally, for coefficients $d,c_2,c_3$ in ascending order and nonzero $c_2$, eliminating the two scales gives
$ frac(3 d c_3, 2 c_2^2) = (Phi(b)/phi(b) + b) frac(b(b^2-4),(2-b^2)^2) . $
Knowing this ratio need not select a unique center. An additional measurement can discriminate between candidates. The scalar example is distinct from the inverse problem in #link(<sec24>)[Section 24], where the parent network is known and the allowed weight changes are restricted.

#sub[Adding measurements inside a network]
An earlier study in this project used 4,096 synthetic directions, both signs at six radii and rest, for 49,153 queries. It recorded all 2,048 hidden activations on the first 1,024 directions with channel identities shuffled but tracked. Symmetric differences and least squares supplied unoriented response lines. Additional endpoint data included 120 projections at 64 direction pairs. Fourth-order information helped a decoder select one of four possible operating points per unit, alongside recovering the hidden layers and connections. This requires privileged measurements and assumptions about the activation family.

#tab(("Fit","Layer errors","Branch errors","Largest C","Largest I"),(
("A","0","1","3.40 × 10⁻⁷","2.56 × 10⁻⁷"),
("J","0","0","4.33 × 10⁻⁸","3.84 × 10⁻⁸"),
("B","0","0","7.60 × 10⁻⁷","6.67 × 10⁻⁷"),
("G","0","0","1.73 × 10⁻⁶","1.59 × 10⁻⁶"),
("A with 128","0","0","3.40 × 10⁻⁷","2.56 × 10⁻⁷")),sz:8.65pt,pad:4pt)
#caption("Table 25.",[Archived measurements. Each row covers 6,144 units in three fits. The 2,048 evaluation fields per fit rotate through the four local quadratic interventions of #link(<sec12>)[Section 12], one layer per field.])

The errors count incorrect assignments after comparing the reconstruction to the known network. Each point in the evaluation receives one intervention, with 512 points assigned to each of the four layers in turn. The first A row includes an error on S02. Keeping 128 pairs after observing that failure reused the queries but retained additional information. We checked the linked predictions, measurement records and scores. Acquisition and discrete inference were not repeated. Small output discrepancies can coexist with a mistaken internal assignment.

#section("30","Scope")[The ordering changes across accuracy levels]
The 1,500-step alternating models of #link(<sec21>)[Section 21] use a different learning-rate schedule from A. For each such reference we took the first-phase joint checkpoint closest in validation error on a log scale. These were steps 2,600, 2,480 and 2,440 in run order. Both procedures had test errors near 9% of the update. We evaluated these fits and the high-accuracy comparison on exactly the same fields.

#tab(("Run","Early A","Early joint","A","J"),(
("S02","28,224","20,295","10","73"),
("S03","30,654","21,858","7","65"),
("S04","33,087","22,507","9","45")),sz:9pt,pad:4pt)
#caption("Table 26.",[Energy gains among 524,288 signed evaluations per run on the dose panel. Each of 262,144 fields was included with its negative. This sample differs from the new panel of #link(<sec03>)[Section 3].])

We replayed all four maps in each run and compared their decisions field by field with the archived energy and enstrophy indicators. Every bit agreed. The solver dissipated both quantities on the union of all flagged fields. The joint model had fewer energy errors in all three earlier comparisons and more in all three high-accuracy comparisons. The schedules and update counts change together. These data cannot identify a training step at which the difference must reverse.

#sub[Which quadratic is protected?]
Some operator inference methods impose energy preservation on the quadratic part of a reduced differential equation #cite("epoi","skew"). To see why our constraint has a different meaning, write a finite-dimensional generator as $L x + Q(x,x)$, in column convention. Its quadratic nonlinearity preserves energy if $x^T Q(x,x)=0$ for every $x$. Expansion of the exact solution at rest by variation of constants gives a second-degree term
$ T_2^h (x) = integral_0^h e^((h-s)L) Q(e^(s L)x, e^(s L)x) dif s . $
Damping acts on both inputs and on the propagated output over a finite interval. We preserve the network’s measured projected second-degree term under an edit. The projection need not equal this exact expression, and the edit supplies no energy guarantee.

#sub[Can the generating law be inferred?]
An earlier calculation supplied planar periodic geometry, a model of quadratic advection and isotropic damping, physical units and a hypothesis about input statistics. It inferred a coordinate system from the network and projected its quadratic response onto the advection template. The coefficient magnitude estimates a time step. A linear damping fit included a correction from contracting the difference of the physical and neural cubics against an assumed spectrum proportional to $norm(k)^(-2)$ with unknown amplitude. With fitted logarithmic damping $beta$ per squared wave number, the viscosity proxy is $-beta / abs(hat(t))$.

#tab(("Fit","Time proxy","Viscosity proxy","Worst viscosity error"),(
("A","0.0099958","0.0024704","1.25%"),
("J","0.0099939","0.0024740","1.15%"),
("B","0.0099953","0.0024727","1.25%"),
("G","0.0099958","0.0024793","1.01%"),
("J64","0.0099955","0.0024742","1.10%")),sz:8.6pt,pad:3.65pt)
#caption("Table 27.",[Recalculated summaries of archived estimates. First two columns of numbers are means over three fits. Reference values are 0.01 and 0.0025.])

The inferred frame reversed the advection sign for S04. We report magnitudes and used prior knowledge to choose the spectrum. We checked the stored fits and recomputed their ratios. These conditional estimates leave the inverse problem of determining a unique continuum law open.
