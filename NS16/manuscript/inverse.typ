#import "style.typ": *
#section("24","Extended results")[Can an observer recover a hidden change?]
#sub[What is given]
The forward calculation takes edited weights as given. Here we ask whether the weight change can be inferred from observations of the edited network. In an earlier test an observer knows the parent, the units of velocity and the family of fourth-layer rotations from #link(<sec14>)[Section 14]. It receives values of either the projected velocity or the projected homogeneous cubic of an edited copy. The observations give the signed values on the edited map without subtracting the parent. Both methods receive 120 binary32 numbers per input. Access to a cubic component is a stronger observation model than access to a velocity alone.

Let $p$ be the unedited first-order incident row at layer four and $h_(3,2)$ the degree-two output of layer three. For a weight change $Delta W$ in this family, the projected cubic changes by
$ Delta T_3 V^T = [g''(q_4) p (h_(3,2) Delta W)] L_4 . $
The bracket denotes componentwise multiplication. Indeed, the term from the third-order input to this layer vanishes after taking the difference and projecting, since $Delta W D_4 L_4=0$. The linear input and hence the local cubic are fixed. The remaining cross term gives the equation above. Thus the signal for identifying this change comes from an interaction between layers. A quadratic projected observation provides no such signal.

#sub[Replaying a conditional inverse]
We repeated a recorded test on five developmental parents, three using a transported readout and two using minibatch AdamW. Each supplies four fourth-layer rotations, one for each sign pair at a single target. The reader starts at the identity, whitens the observations and approximately solves the weighted normal equations on skew directions by conjugate gradients. A Cayley update uses $(I-frac(alpha,2) S)^(-1) (I+frac(alpha,2) S)$ for a skew direction $S$, testing step lengths 1, 1/2, 1/4 and 1/8 by observed discrepancy. A separate comparison fits an unrestricted change in the known 271-dimensional coordinates. No target velocities from the solver enter these estimates.

#tab(("Observation","Inputs","Steps","Weight error","Effect error","Signs"),(
("Cubic","384","5 × 190","7.99e−6","1.07e−5","20 / 20"),
("Velocity","384","5 × 190","5.09e−2","4.33e−2","20 / 20"),
("Cubic","768","4 × 120","2.70e−6","3.69e−6","20 / 20"),
("Velocity","768","4 × 120","1.44e−2","1.37e−2","20 / 20"),
("Cubic, unrestricted","1,024","1 × 180","4.42e−6","5.55e−6","20 / 20")),sz:8.55pt,pad:4.1pt,highlight:(0,2))
#caption("Table 20.",[Worst relative errors in the weight displacement and the change of the velocity over 1,024 held-out probes per parent, rounded to three significant digits. Steps give outer iterations and the inner iteration cap. Signs count jointly reproduced target signs. The same 20 edits are reused.])

Here the cubic supports a much finer estimate than the ordinary velocity. Both recover the target decisions. Passing a sign check alone would hide the large difference in resolution. These examples do not establish uniqueness of the inverse, identifiability from arbitrary observations or recovery of the three simultaneous rotations used in the main study.
