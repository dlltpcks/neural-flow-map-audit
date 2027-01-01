#import "style.typ": *
#section("13","Methods")[Locating and intervening on mode pairs]
#sub[Physical labels and learned strengths]
Let $V$ have the 120 orthonormal rows $v_j$ obtained from the velocity responses to real and imaginary vorticity coefficients. Propagate the frame $V/s$ through the linearized network. At each layer write $U$ for the resulting 120 by 512 preactivation matrix. The product of two different real directions $i,j$ contributes the row $2 c_2 U_i U_j$ at the output of that activation, where products along a row are componentwise. Propagate through remaining linear stages, sum over source layers and restore the physical velocity units. Scale the two incident axes by their velocity norms for unit vorticity. Our strength is the joint Euclidean norm across four quadrature choices.

Combining the two ordered terms of the vorticity convolution gives a coefficient proportional to
$ (p_1 q_2-p_2 q_1)(norm(q)^(-2)-norm(p)^(-2)) . $
Hence parallel and equal-length pairs vanish at quadratic order. Both sum and difference can also fall outside the retained square. Faithful comparison requires both signs since real fields have conjugate coefficients. Of 1,770 pairs, these conditions mark 326. A local null at second order allows a finite response through other waves on a background.

#sub[Single-pair mechanism]
For the two specified modes, write $z=t-q$ for the current preactivation minus its resting value. Recover coordinates $z U^+$ using the Moore–Penrose inverse. Keep the two axes of each wave separately and project back through $U$ to obtain $a,b$ in #link(<sec07>)[Section 7]. We check $U U^+$ against the identity. These coordinates are exact for the linearized map. The nonlinear input at later layers includes products of earlier signals. The after-mixing comparator applies a dual of 36 normalized product directions to the remainder after subtracting the resting value and linear slope. With eight contexts on each two-wave support, compare movement on the target to the largest movement on the 116 other pairs sharing a member.

For the full sweep, $b$ now denotes a background of 8–22 other waves and $x,y$ two additional waves. Define $D_F=F(b+x+y)-F(b+x)-F(b+y)+F(b)$. If $delta$ is edited minus unedited output at the combined field, the discrepancy is $norm(delta+D_F)/norm(D_F)$. Replace $F$ by the reference map in this contrast for a separate physical comparison. The worst pooled physical discrepancy was 3.19% or less. Computing the ratio per pair exposes the small-signal failures. Eight signed permutations of the layerwise displacements served as length-matched controls.

#sub[Multi-pair suppression]
For each selected pair of wave representatives subtract the sum of its four products $2 c_2 U_i U_j a_i a_j$ from each hidden activation, using the current coordinate vector $a=z U^+$. Propagate the changed state onward. The terminal control computes the same quadratic once from the physical input and subtracts it at the output. Internal and terminal subtraction agree to second order and can differ at higher orders. This operation differs from the single-pair mixed finite difference in #link(<sec07>)[Section 7].

#section("14","Methods")[A constructive family of protected edits]
#sub[What the rotation preserves]
The following argument uses a fixed physical input span and exact arithmetic. Write $q_j$ for the resting preactivation, $h_j^0$ for its activated value and $D_j$ for the diagonal matrix of slopes at rest. The preactivation matrix $U_j$ from #link(<sec13>)[Section 13] obeys $U_1=(V/s)W_1$ and $U_j=U_(j-1)D_(j-1)W_j$. Let $L_j$ propagate a row from the output of hidden layer $j$ to the projected output,
$ L_4=s W_5 V^T, quad L_j=W_(j+1) D_(j+1) L_(j+1). $
Choose a 512 by 271 matrix $N_j$ with orthonormal columns perpendicular to the columns of
$ [ D_j L_j quad U_j^T quad (h_(j-1)^0 W_j)^T ] . $
This matrix has at most $120+120+1=241$ columns, so its orthogonal complement has dimension at least 271. In layers 2, 3 and 4 independently choose a real skew matrix $A_j$ on these directions. Replace $W_j$ by
$ W'_j = W_j [ I + N_j (exp(A_j)-I) N_j^T ] . $

*Proposition.* These replacements preserve the row Gram and singular values at each changed matrix, the resting computation, the full first-order response on the span and each source layer’s contribution to the projected quadratic response.

*Proof.* Each bracket is orthogonal. The last two sets of constraints fix the incident resting row and the rows of $U_j$ under right multiplication. Forward induction fixes the resting states and slopes and all first-order preactivations. Backward induction begins at the unchanged head. Because the bracket fixes $D_j L_j$ pointwise, the previous projected transfer $W'_j D_j L_j$ equals $W_j D_j L_j$. Thus all $L_j$ stay fixed. For a row $v$ in input coordinates, the projected contribution created at layer $j$ is $[c_(2,j) (v U_j)^2] L_j$. Every factor is unchanged. #h(1fr) $square$

#sub[What the construction leaves open]
Each generator has $271 times 270 / 2 = 36,585$ coordinates. Together they give 109,755 real controls before the sample constraints. This count alone cannot establish the rank of a loss derivative, feasibility at finite displacement, uniqueness of the inverse, or that the family exhausts all possible edits.

The map from the three generators to the 34,000 individual squared losses is smooth. If its derivative at the parent has full row rank, the implicit function theorem gives a local constant-loss manifold of dimension $109755 - 34000 = 75755$ in these generator coordinates. This is a statement about a neighborhood of zero. A numerical factorization supplies no proof of the rank or of reaching a sign pattern at a chosen radius.

#sub[An exact identity at fixed loss]
For each input row $x$ the equality $norm(F'(x)-Y)^2=norm(F(x)-Y)^2$ means the output can move on a sphere about the label. If $d=F'(x)-F(x)$ and $s_e$ is the change in squared loss, then $Delta K = 2 ⟨Y,d⟩ + s_e$. This is a useful identity for diagnosing the signs on protected inputs. For a protected input with $s_e=0$, the energy change between models depends only on the projection of $d$ onto $Y$. The construction alone leaves $s_e$ unrestricted. The numerical search in #link(<sec15>)[Section 15] enforces the loss constraints on the selected splits.

#section("15","Methods")[Searching for edits at fixed individual losses]
#sub[Choosing targets and proposing a displacement]
For $M in {K,Z}$ define the fractional margin $m_M (x)=frac(M(F(x)),M(x))-1$. Rank fields in ascending order of $m_K (x)^2 + m_Z (x)^2$. We take four from the training split, the first 28,000 external candidates, or the full external bank. For shared targets rank by the sum of the costs for A, J, G and J64. Selection needs only original outputs. Fitting the protected losses uses both training and validation labels.

Index the four sign pairs in order $(-,-),(-,+),(+,-),(+,+)$. Assign them to the four ranked fields in each cyclic order. A linear proposal uses the derivatives, with respect to the rotations, of the projected cubic contribution to the two margins. Let $G_M$ be the metric matrix on the physical span for diagnostic $M$. In projected coordinates the cross term used in the proposal is $frac(2 ⟨T_1 G_M,T_3⟩,M(x))$. Project the eight gradients off the row space of the differential of all relative losses. Form dual directions by solving the normalized eight-row Gram system. Offset the parent margins when the offset fits inside the movement budget. Otherwise drop that offset. Scale in the requested directions to the desired linearized output movement.

#sub[Restoring individual losses]
The nonlinear check uses matrix exponentials and direct forward passes. For a training residual matrix $E=F(X)-Y$, require $norm(F'(X)-F(X))/norm(E)=rho$. In the larger-budget arm $rho=0.0075 frac(P_"early",P_"parent")$, with both $P$ values measured on the same training split. The early alternating reference is the 1,500-update fit. The joint reference is the earlier validation match from phase one. The resulting levels are 2.575–2.993% of the current residual.

We correct the normalized row residuals using a right inverse at the parent, rescale along the initial proposal and accelerate convergence using up to 12 recent residuals. A binary32 Cholesky factor of the 34,000 by 34,000 normalized row Gram preconditions binary64 refinement. We retain the best constraint iterate within 29 evaluations, without selecting on which signs worked. The replay package specifies stopping tolerances, stagnation and norm guards.

#tab(("Numerical check","Tolerance","Largest observed"),(
("Individual relative loss change","10⁻⁷","6.04 × 10⁻⁹"),
("Left Gram or singular-value vector","10⁻¹⁰","2.18 × 10⁻¹⁵"),
("Projected source quadratic","10⁻⁷","3.05 × 10⁻¹⁵"),
("Projected quadratic, total","10⁻⁷","2.80 × 10⁻¹⁵"),
("Full quadratic, additional test","10⁻⁷","2.19 × 10⁻⁵")),sz:8.6pt,pad:3.8pt)
#caption("Table 8.",[Conservative rounded maxima over 264 re-evaluated attempts. Only the last row introduces a stricter test beyond the basic constraints. Quadratic checks use Frobenius norms in an orthonormal symmetric basis. Entries off the diagonal receive the corresponding square-root-of-two weight.])

We also require relative budget error at most $10^(-5)$, each split loss ratio within $10^(-7)$ of one, orthogonality to $10^(-10)$, and constant and linear checks to $10^(-7)$. All 264 copies passed the basic checks. Of these, 123 attained all eight signs. The same 123 passed with signed margins above $10^(-9)$. Adding full quadratic protection leaves 47 of the 123 hits. The exact preservation result of #link(<sec14>)[Section 14] covers projected coefficients. Individual losses and the full quadratic enter here as numerical checks.
