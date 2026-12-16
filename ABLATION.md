# The component ablation, read off the candidates the loop failed on

This file is the long form of **Section S13.1 of the supplementary material**
(`sec:component`), which states the result, Table S35, which carries the
decomposition, and Figure S40. Section 6.1 of the article states the net
difference. The supplement states what was found; this
file states how it was computed, what was checked against an independent
implementation, and what the design cannot settle. Every number in both is
produced by `analysis/scripts/s81_component_ablation.py`, written to
`analysis/results/s81_component_ablation.json`, and re-derived from that report
by `verify_article_numbers.py` like every other number in the article.

## What is being ablated, and why this is an ablation at all

Section S12.1 of the supplement (`sec:ablation`) and `s79` already carry something
called an ablation, and it is not this one. They ablate the **log**: a column is deleted
from `data/params_onepoch.dat`, `fill_ledger.py` is run on what is left, and the
rows it can still fill are recorded. That measures observability. No component
of the loop is removed, so it says nothing about what any part of the pipeline
is worth.

The project ships the one control that does remove a component. The
frozen-generator arm runs the same loop with the same settings, the same seeds,
the same scorer, the same archive and the same corpus, and the learner frozen.
The contrast between the two arms is therefore a deletion of the fine-tuning
and of nothing else, which is what an ablation is.

The evidence it is read from is the record of unsuccessful experiments. Of the
3,082 nonduplicate candidates of the two arms, **1,740 failed** — 742 with the
component present and 998 with it ablated — and the pipeline recorded the
category of the first failure of each: a shape mismatch, an unsatisfied
interface, an answer with no code in it, a syntax or import error, a floor
violation, or something else. That record is what makes the ablation
decomposable. A scalar yield cannot be decomposed, and in this loop it is
actively misleading, because the deletion moves the categories in opposite
directions and they partly cancel.

## What this adds to what the project already reported

`s4` reports the failure composition of the two arms and `s16` reports it per
generator. Both are descriptive, and three things that change a conclusion were
missing:

1. **The intervals counted candidates, not runs.** Every per-category interval
   in `s4` and `s16` is a Wilson interval on candidate counts. Candidates are
   not independent: they arrive in runs, and `s13` measures the design effect of
   that clustering at 5.38 in the fine-tuned arm and 10.18 in the frozen one.
   Every one of those intervals is therefore narrower than the data support by a
   factor of 2.3 to 3.2. The project applies this correction in Sections 6 and 8
   and did not apply it here.
2. **Seven categories were contrasted with no multiplicity control.** `s44` puts
   two of the seven into a family and corrects those; the seven arm contrasts
   were not a family at all. They are one here, with Holm inside it.
3. **Direction consistency was reported in place of an interaction test.**
   "The sign agrees in all three generators" is not a test of whether the
   effect differs between generators. Breslow-Day and a log-linear
   likelihood-ratio test are.

Nothing here contradicts `s4` or `s16`. The point estimates are theirs; what
changes is how much of each survives being held to the project's own standard.

## The design, and the unit of independence

|  | fine-tuning present | fine-tuning ablated |
|---|---|---|
| runs | 12 (four per generator) | 3 (one per generator) |
| nonduplicate candidates | 1,553 | 1,529 |
| unsuccessful | 742 | 998 |
| valid share | 0.5222 | 0.3473 |

The 2 x 3 x 7 table is recovered **exactly** from the shipped `s4` report: the
per-generator shares multiplied by the arm sizes are integers to within
1.4e-14, and they sum to the pooled counts `s4` states independently. The
recovery is checked in the script and recorded in the JSON, so no number here
rests on a reconstruction.

The ablated arm has one run per generator. The run and the generator are
therefore the same unit in that arm, and the honest unit of the arm contrast is
**the generator family: three units, two degrees of freedom**. No correction
makes three clusters into more than three. The exact sign test over them has a
floor of p = 0.25, whatever the size of the effect. This is stated before the
results rather than after them, and it is the reason the headline is quoted at
the generator and not at the candidate.

## The primary endpoint: what deleting the fine-tuning costs

| generator | present | ablated | difference | risk ratio | odds ratio | Fisher exact |
|---|---|---|---|---|---|---|
| qwen | 0.5430 | 0.3378 | +0.2052 | 1.607 | 2.329 | 2.9e-12 |
| deepseek | 0.6244 | 0.5294 | +0.0950 | 1.179 | 1.478 | 8.6e-03 |
| mistral | 0.4281 | 0.2448 | +0.1832 | 1.748 | 2.309 | 5.2e-11 |

Stratified by generator, the Mantel-Haenszel common odds ratio is **2.058
[1.775, 2.385]** with the Robins-Breslow-Greenland interval, CMH chi-square
92.32 on 1 df. Corrected for the measured design effect the interval is
[1.285, 3.296] and p = 0.0026. The Breslow-Day test of homogeneity gives
chi-square 6.97 on 2 df, p = 0.031, so the three odds ratios are not quite one
odds ratio and the pooled value is never quoted here without it.

**At the design's own unit**, the mean log risk ratio over the three generator
families is **+0.3994 [-0.1156, +0.9145]**, t = 3.34 on 2 df, p = 0.079, sign
test p = 0.25 (its floor). The direction agrees in 3 of 3 generators. The
ablation is directionally consistent and large, and it is not significant at the
unit the design supplies. Both halves of that sentence are the result.

## The ablation decomposed over the failure modes

This is what the record of unsuccessful experiments buys, and it is the part
that a scalar yield cannot give. The validity difference is minus the sum of
the six failure differences — an identity, residual 8.3e-17 — so each failure
mode carries a signed share of what the component is worth.

| channel | points of validity | 95% cluster interval | share of the net |
|---|---|---|---|
| shape | +12.75 | [+3.42, +22.08] | +72.9% |
| other | +7.24 | [+0.31, +14.17] | +41.4% |
| syntax/import | +1.95 | [-2.50, +6.39] | +11.1% |
| interface | +1.74 | [-5.48, +8.96] | +9.9% |
| floor | -0.06 | [-1.62, +1.51] | -0.3% |
| **no code** | **-6.12** | **[-11.81, -0.43]** | **-35.0%** |
| net | +17.49 | [+6.50, +28.48] | 100% |

**The fine-tuning does not raise validity by one mechanism.** It closes the
shape-mismatch failure, which alone is 72.9% of the net gain, and at the same
time it *opens* a failure mode: answers with no code in them rise from 3.92% to
10.05%, giving back 35.0% of what the other channels win. The gross movement is
29.85 points against a net of 17.49, a cancellation factor of **1.71**. A
pipeline report that quotes only the yield reports the difference of two
opposing effects as though it were one effect, and a reader cannot tell from it
that the component has a cost at all.

Conditioned on having failed, a candidate fails *differently* in the two arms:
total variation distance 0.1876 [0.1204, 0.2906] over generator resamples,
Hellinger 0.1756, G-squared 104.68 on 5 df (design-corrected p = 0.068). The two
arms differ in kind and not only in rate.

## Multiplicity, clustering, and what survives both

Seven contrasts, one family, Holm inside it, at the design effect the project
measured:

| outcome | difference | 95% cluster CI | p (clustered) | Holm | BH | deff breakdown |
|---|---|---|---|---|---|---|
| valid | +0.1749 | [+0.0650, +0.2848] | 0.0021 | **0.0150** | 0.0150 | 25.0 |
| shape | -0.1275 | [-0.2208, -0.0342] | 0.0080 | **0.0482** | 0.0281 | 18.6 |
| no code | +0.0612 | [+0.0043, +0.1181] | 0.0370 | 0.1850 | 0.0724 | 11.5 |
| other | -0.0724 | [-0.1417, -0.0031] | 0.0414 | 0.1850 | 0.0724 | 11.0 |
| syntax/import | -0.0195 | [-0.0639, +0.0250] | 0.3910 | 1.0000 | 0.5474 | 2.0 |
| interface | -0.0174 | [-0.0896, +0.0548] | 0.6369 | 1.0000 | 0.7431 | 0.6 |
| floor | +0.0006 | [-0.0151, +0.0162] | 0.9429 | 1.0000 | 0.9429 | 0.0 |

Five of the seven reject when candidates are treated as independent; **two of
the seven survive the clustering and Holm together**. The last column is the
design effect at which each contrast would stop being significant on its own,
and it is given because the size of the correction is itself uncertain: the
validity contrast survives any design effect below 25, the shape contrast below
18.6, and the two 0.185 rows below about 11, which is just under the measured
10.18 for the frozen arm. `figures/fig_ablation_deff.pdf` sweeps the whole
range rather than resting on one chosen value.

Of the intervals that cover zero, only **floor** is equivalent to zero at the
stated bound of 0.05 (TOST p < 1e-4). `interface` (TOST p = 0.188) and
`syntax/import` (0.089) are **not** demonstrated to be small: they are
undetermined, and are reported as undetermined rather than as nulls.

## Does the ablation act the same way in every generator?

Not entirely. Breslow-Day per outcome, Holm over the seven:

| outcome | common OR | 95% CI | Breslow-Day p | Holm |
|---|---|---|---|---|
| shape | 0.470 | [0.394, 0.561] | 0.0001 | **0.0009** |
| syntax/import | 0.600 | [0.413, 0.871] | 0.0023 | **0.0137** |
| other | 0.460 | [0.361, 0.587] | 0.0042 | **0.0208** |
| valid | 2.058 | [1.775, 2.385] | 0.0306 | 0.1226 |
| no code | 2.936 | [2.138, 4.030] | 0.4595 | 1.0000 |
| interface | 0.853 | [0.681, 1.068] | 0.3599 | 1.0000 |
| floor | 1.197 | [0.432, 3.313] | 0.9795 | 1.0000 |

Three of seven are heterogeneous after Holm. The log-linear likelihood-ratio
test of the arm-by-generator term over the whole table gives G-squared 45.23 on
12 df (p = 9.4e-06 uncorrected, 0.974 design-corrected), so at the candidate
level the interaction is unmistakable and at the run level the design cannot
resolve it.

The reading that survives both: **how much the deletion costs, and through
which failure mode, depends on the generator.** The direction of the headline
does not — all three generators lose validity — but `no code` is the one
channel whose odds ratio is homogeneous across them, and `shape`, the largest
channel, is the one that varies most. A common odds ratio is reported here only
with its homogeneity test beside it.

## The second leg: the same channels against the dose

The component is applied cycle after cycle, so its dose rises inside a run.
That gives a second ablation axis with **twelve units and eleven degrees of
freedom** instead of three and two, and it is the better-powered leg.

| outcome | pooled rho | 95% CI | p | Holm | I-squared | positive |
|---|---|---|---|---|---|---|
| no code | +0.328 | [+0.195, +0.448] | 2e-06 | **0.0000** | 24% | 10/12 |
| shape | -0.373 | [-0.532, -0.189] | 0.0001 | **0.0008** | 62% | 2/12 |
| syntax/import | +0.193 | [+0.042, +0.335] | 0.0126 | 0.0631 | 34% | 10/12 |
| valid | +0.165 | [-0.060, +0.375] | 0.1504 | 0.6015 | 70% | 6/12 |
| interface | +0.062 | [-0.162, +0.279] | 0.5902 | 1.0000 | 70% | 7/12 |
| other | -0.012 | [-0.181, +0.158] | 0.8914 | 1.0000 | 47% | 6/12 |
| floor | -0.041 | [-0.164, +0.083] | 0.5168 | 1.0000 | 0% | 5/12 |

**The two legs agree on the mechanism.** The two channels the arm contrast
identifies — shape closing, no code opening — are exactly the two whose
dose-response survives Holm at eleven degrees of freedom, and each moves in the
direction the arm contrast predicts. The scalar valid share has no significant
dose-response at all (rho +0.165, Holm p = 0.60), which is the cancellation
again: the two channels move strongly and in opposite directions, and their sum
does not move.

## What this design settles and what it does not

Against a frozen baseline of 0.3473, the difference in valid share detectable at
80% power is 0.0488 treating candidates as independent, **0.1587 at the measured
design effect**, and 0.3092 at the pessimistic whole-arm value. The observed
difference is +0.1749. So the headline is detectable at the design effect the
project measured and would not be at the pessimistic one — a margin of about
10%, which is the honest width of this result.

- **Settled.** The fine-tuning raises validity in all three generators; the
  deletion is decomposable over failure modes; shape is the dominant channel;
  no code is a real cost of the component and not noise, in that its
  dose-response is the strongest in the whole table; the failure composition of
  the two arms differs in kind.
- **Not settled.** Whether the arm contrast is significant at its own unit (p =
  0.079, floor 0.25); whether the effect is homogeneous across generators at
  the run level; whether `interface` and `syntax/import` are small or merely
  unmeasured.
- **What would settle it.** One further frozen run per generator would halve the
  standard error of the arm contrast. **Five generator families** are needed for
  80% power on the observed log risk ratio, against the three the design has. A
  fourth family would supply the degree of freedom the interaction test needs
  at the design's own unit.

## What could not be done, and why

- **The per-candidate table is not part of the release.** `s4` reads
  `per_candidate_all.csv` (14,464 rows) and `per_candidate_frozen.csv` from a
  `supplementary_min` directory that the project does not ship. No
  candidate-level mixed-effects model with a run random effect can therefore be
  fitted here. The first-order design-effect correction is used instead, with
  the sweep that makes its uncertainty visible. Shipping those two files would
  let the clustering be modeled rather than bounded, and would turn the
  sweep into a single estimate.
- **The ablated arm has one run per generator**, so no within-generator variance
  of the ablation is estimable and the run and the generator cannot be
  separated in that arm.
- **The frozen control was not replicated across seeds**, so the arm contrast
  carries the seed variance of the fine-tuned arm only.

## Verification

Every hand-rolled statistic in `s81_component_ablation.py` was checked against
an independent implementation before this file was written:

| statistic | checked against | agreement |
|---|---|---|
| Fisher exact, two-sided | `scipy.stats.fisher_exact` | 8 significant figures, zero-cell case included |
| Mantel-Haenszel common OR | `statsmodels StratifiedTable` | 2.05760608 both |
| Robins-Breslow-Greenland SE | `statsmodels` | 0.07531888 both |
| CMH chi-square | `statsmodels` | 92.319060 both |
| Breslow-Day | `statsmodels` | 6.970711 both |
| log-linear LRT by IPF | Poisson GLM, `statsmodels` | G-squared 45.233402 on 12 df both |
| omnibus Pearson and G-squared | `scipy.stats.chi2_contingency` | 104.112023 / 104.680389 both |
| two-proportion MDE | `statsmodels NormalIndPower` | power 0.801 at the returned MDE, target 0.80 |

The script itself imports only the standard library and the project's own
`lib_stats`, as every other script in `analysis/scripts/` does; SciPy and
statsmodels were used for the check and are not a dependency of the project.

## Running it

    python3 analysis/scripts/s81_component_ablation.py
    python3 analysis/scripts/fig_ablation_patch.py

The first writes `analysis/results/s81_component_ablation.json` and the four
plot-data files `data/ablation_strata.dat`, `data/ablation_components.dat`,
`data/ablation_decomp.dat` and `data/ablation_dose.dat`. The second writes
`figures/fig_ablation.pdf` and `figures/fig_ablation_deff.pdf`. Neither needs a
GPU, a network or any part of the pipeline.

## Where it sits in the article

In the supplement, as Section S13.1, framed
against Section S12.1: that section ablates the log and measures observability;
this one removes a component and prices it. Section 6.1 of the article states
the net validity difference and points to it, and Section 14 of the article
records its limits beside the article's own.

The tests of Section S13.1 were specified after these data were seen, so they are
**not** added to the analysis register of Section 4.1. That register still
holds 33 tests in six families with its counts unchanged; Section S13.1's
contrasts form a family of their own and carry Holm inside it. The article says
so in both places, so the accounting is deliberate rather than an omission.
