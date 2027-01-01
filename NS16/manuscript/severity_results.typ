#import "style.typ": *
#section("26","Numerical sensitivity")[How large are the increases?]
Any increase counts as a violation. After inspecting the primary results we recorded stricter cutoffs and then measured the positive margins again on the same fields.

#fig("severity",10,[Fields above each threshold on the new panel. The ordinate is logarithmic in one plus the number of fields, labelled in counts. Each curve samples the empirical distribution at intervals of one part per million (ppm), including zero. Dashed curves suppress the local nonlinear odd terms.])

#tab(("Fit","Measure","Median (ppm)","Peak (ppm)","> 10","> 50","> 100"),(
("A","Energy","11.95","55.26","15","1","0"),
("J","Energy","14.94","100.90","128","25","1"),
("A, removed","Energy","38.48","347.93","74,836","34,714","10,299"),
("J, removed","Energy","16.37","150.86","1,020","220","27"),
("A","Enstrophy","76.36","611.99","582","413","235"),
("J","Enstrophy","76.02","902.76","2,464","1,729","1,111"),
("A, removed","Enstrophy","93.84","989.59","10,202","7,632","5,226"),
("J, removed","Enstrophy","84.22","974.67","3,878","2,793","1,820")),sz:8.25pt,pad:3.55pt,left:(0,1),cols:(1fr,auto,auto,auto,auto,auto,auto))
#caption("Table 22.",[Median and maximum conditional on a positive margin. The three rightmost columns count all predictions strictly above each cutoff in ppm of the input statistic. The measure is the predicted increase, excluding the magnitude of the reference decrease.])

The two fits had similar median enstrophy gains despite different counts. At 50 ppm the pooled energy ordering still reversed after removal. The gains are small in absolute terms. This calculation does not estimate long-term loss.

#sub[Checking the physical measurement]
We used direct trigonometric synthesis, the complementary error function for activation, and a spectral curl in place of the original enstrophy projection. All 1,536 block comparisons in binary64 agreed on both counts across the four parents and two edits each of A and J.

#sub[Too little dissipation]
#link(<sec10>)[Section 10] requires a decrease of at least 49.99875 ppm. The smallest solver decreases were 81.61 ppm for $K$ and 245.99 ppm for $Z$. In a post hoc check, both implementations agreed on every decision at this bound.

A and J failed this bound on 466 and 2,072 energy predictions, rising to 168,019 and 10,487 after removing the nonlinear odd response. The enstrophy counts rose from 1,072 and 4,121 to 15,600 and 6,242. Each pair reversed on both measures. At double strength A still had no energy violations, but failed the enstrophy bound on 43 fields.
