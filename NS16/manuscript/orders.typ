#import "style.typ": *
#section("31","Mechanism check")[Which part of the odd response matters?]
In a post hoc test we split the nonlinear odd response of #link(<sec05>)[Section 5] into the local cubic and a remainder. At each hidden unit let
$ L(z)=c_3 z^3, quad U(z)= frac(g(q+z)-g(q-z),2)-c_1 z-L(z). $
The four settings subtract neither term, $U$ alone, $L$ alone or both from $g(q+z)$. The incoming deviation $z$ is recomputed in every layer. Removing $L$ changes higher orders of the composed network, even though each local edit is cubic. Removing $U$ preserves the composed map through degree four.

#fig("orders",12,[Each point shows the ratio of the number of increases in A to that in J, on a logarithmic scale. Within each row S02, S03 and S04 appear from top to bottom. Labels give the component removed. Each run uses the same 524,288 fields as in #link(<sec03>)[Table 1].])

#tab(("Fit","Removed","P","K gains","Z gains","K diff.","Z diff.","Gap"),(
("A","Cubic","2.624%","88,125","10,960","28","1","0.01880%"),
("J","Cubic","2.538%","1,553","4,214","0","0","0.01053%"),
("A","Higher odd","2.528%","29","648","0","0","0.01880%"),
("J","Higher odd","2.525%","202","2,707","0","0","0.01053%")),sz:8.38pt,pad:3.9pt,cols:(auto,1fr,auto,auto,auto,auto,auto,auto),left:(0,1))
#caption("Table 28.",[The comparator for cubic removal is removing both terms. For higher odd removal the comparator is the parent. Differences count all disagreeing decisions. Gap is the largest within-run output distance to that comparator divided by the norm of the full removal shift. Each row pools 1,572,864 fields for counts and averages three ratios for $P$.])

Removing only $L$ reversed both rankings in every pair. Removing only $U$ left all observed signs unchanged. Yet in the absence of $L$ the higher odd terms changed 28 energy decisions and one enstrophy decision. Two implementations agreed on all signs for each separate removal. The displacement forecast $-D$ had relative error below 2.243% for cubic removal alone.

*Correct signs can hide a missed displacement.* There was a nonzero velocity response to removing $U$ in all six fits. It was less than 0.019% of the shift from removing both terms. The cubic calculation predicts exactly zero for this change, giving $I=1$ even though it gets every tested sign right. The tail begins above the degree retained by the calculator.

We retested the first 2,048 fields per run by zeroing the local coefficients of orders five and seven in a separate NumPy worker. For the tail shift, maximum $I$ fell from 100% at degree three to 2.886% at degree five and 0.0120% at degree seven. With identical forecast bytes and a 64-bit significand in the nonlinear reference, the last two values were 2.886% and 0.00283%. Numerical precision matters at this scale.

#sub[Why the joint change is close to additive]
For an input scaled by $s$, the mixed difference $F_(L U)-F_L-F_U+F$ begins no earlier than degree seven. The subscripts denote the terms removed. The two single shifts start at orders three and five. The derivative of the cubic is of order two and multiplies a shift of order five. The derivative of the tail times the cubic shift has order $4+3$. The ordinary activation’s mixed product starts at $3+5$. Linear propagation therefore preserves the claim by induction. The observed mixed norm divided by the full removal shift was below $9.72 times 10^(-8)$ in each run.
