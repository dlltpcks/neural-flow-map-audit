#import "style.typ": *
#section("33","Mechanism check")[When several small shifts cross a threshold]
We selected fields for which the parent predicted no increase but the removal of the local cubic at all four layers caused an increase. Within each model and diagnostic we asked how many of those layers had to be changed. On each selected field we computed
$ m(x)=min_(S subset.eq {1,2,3,4}) { abs(S) : M(F_S (x))>M(x) } , $
where $M$ is energy or enstrophy and $F_S$ is the predictor after the listed removals. Every included field has a minimum between one and four. We chose this question after seeing the first paired subset counts.

#fig("crossings",13,[Each bar shows the share of a row. Its label gives the number of fields and the percentage. The four columns partition the new increases. Each model selects its own fields. Two rows can therefore describe different inputs even on the same diagnostic.])

A had 88,125 energy gains after removing all four local cubics. All 29 original gains persisted. Of the 88,096 new gains, 43,370 (49.2%) required all four removals. The fraction ranged from 48.1% to 51.8% across runs. In J it ranged from 10.3% to 16.1%. A single removal sufficed for 1.6% and 36.3% of the respective totals. Gains can also disappear. For example, J gained 1,508 enstrophy errors and lost one.

#sub[Does this require a large nonlinear interaction?]
For an individual input let $y$ denote the parent output and $d_i$ the measured change from removing only the local cubic in layer $i$. Our additive control uses $y+sum_(i in S)d_i$. It knows all singleton edits and has no access to any multi-layer edit. For energy the change under this control is
$ 2 ⟨y, sum_(i in S)d_i⟩ + norm(sum_(i in S)d_i)^2 . $
Even perfectly additive changes in velocity leave a quadratic contribution to energy. Several changes can jointly overcome a negative margin while each acting alone would fall short.

For all four removals the additive control missed 46 energy increases and three enstrophy increases in A. It added none and agreed with J on every sign. Missing a joint decision in a single-layer search is therefore compatible with near-additive changes in the field itself. Component interactions can also limit activation patching #cite("joint"). Related studies examine cumulative ablation #cite("cum") and output contributions #cite("codec"). Here we compare the vector and the threshold on exactly the same interventions.

#note[*Second implementation within this study.* We re-evaluated every subset using direct trigonometric synthesis, an explicit third derivative, a different activation routine, iteratively doubled batches and a spectral curl. The two implementations agreed on 100,663,296 binary decisions. The decisions reuse inputs, including the parent. They are not independent observations.]
