#import "style.typ": *
#section("32","Mechanism check")[Which layers change the ordering?]
A single deletion can act differently when other layers have changed. We therefore evaluated all subsets of the four hidden layers on the same inputs. At each listed layer, we removed only the local cubic $L$ of #link(<sec31>)[Section 31]. We used the current signal at that layer and recomputed every downstream response. The weights, biases and higher local terms were kept.

#tab(("Layers","K in A","K in J","Z in A","Z in J","I in A","I in J","K rev.","Z rev."),(
("None","29","202","648","2,707","—","—","0","0"),
("1","1,393","693","2,150","3,661","2.796%","1.922%","3","0"),
("2","264","304","1,264","2,960","2.491%","2.237%","1","0"),
("3","364","257","1,311","2,836","2.388%","1.792%","3","0"),
("4","391","243","1,347","2,718","1.774%","2.130%","3","0"),
("1, 2","8,716","1,026","3,756","4,005","2.592%","2.005%","3","1"),
("1, 3","10,624","853","3,879","3,858","2.572%","1.921%","3","1"),
("1, 4","10,581","842","4,044","3,682","2.251%","2.029%","3","2"),
("2, 3","3,053","381","2,450","3,113","2.427%","2.095%","3","1"),
("2, 4","3,178","365","2,531","2,971","2.045%","2.168%","3","1"),
("3, 4","4,066","307","2,641","2,858","1.900%","2.071%","3","1"),
("1, 2, 3","36,706","1,287","6,578","4,197","2.502%","1.979%","3","3"),
("1, 2, 4","36,586","1,254","6,764","4,014","2.262%","2.078%","3","3"),
("1, 3, 4","41,080","1,067","6,933","3,901","2.210%","2.018%","3","3"),
("2, 3, 4","18,476","452","4,572","3,129","2.090%","2.106%","3","3"),
("1, 2, 3, 4","88,125","1,553","10,960","4,214","2.242%","2.045%","3","3")),sz:8.16pt,pad:3.26pt,cols:(1fr,auto,auto,auto,auto,auto,auto,auto,auto),highlight:(15,))
#caption("Table 29.",[Layers are listed from input to output. Each count uses all 1,572,864 fields. The two $I$ columns give the largest within-run error in predicting a displacement. Reversals count paired runs with more increases in A than J, out of three. The first and last rows reproduce the original and cubic-only masks of #link(<sec31>)[Section 31].])

Removing the cubic from layer 1, 3 or 4 alone reversed the energy ranking in every pair. Layer 2 alone did so in one pair. All six two-layer settings reversed the energy ranking throughout. Enstrophy behaved differently. No single layer reversed its ranking in any pair. No two-layer setting did so consistently, while every three-layer setting did.

#sub[Testing the displacement at each subset]
Let $D_i$ denote the emission of the local cubic at layer $i$, propagated through the remaining linearized layers. For a set $S$ we use $-sum_(i in S) D_i$ as the displacement forecast. We add that shift to the parent output to predict signs. This test uses the observed parent, in contrast to the isolated forecast in #link(<sec25>)[Section 25]. The largest $I$ was 2.796%. Adding measured singleton shifts instead gave a maximum relative discrepancy of 0.019% over combined removals.

Each nonempty subset gives twelve sign tests across runs, models and diagnostics. All 180 met the criterion in #link(<sec25>)[Section 25]. None had fewer than 20 increases. The largest error count relative to actual increases occurred for A in S03, removing layer 2 alone. The forecast added two energy increases and missed one out of 89, or 3.37% combined. A pass therefore need not mean agreement on every field.
