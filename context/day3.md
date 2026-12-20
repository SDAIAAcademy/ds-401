---
course: "Bayesian Modelling and Decisions under Uncertainty"
code: "DS-401"
version: "2027.4.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-401/slides/day3.html"
---

# Bayesian Modelling and Decisions under Uncertainty

## Day 3: Is the model good enough

Check the model against its own data, compare candidates by prediction, prove the code right and measure what the priors decide

#### [day3#title] Is the model good enough

*SDAIA Academy · Bayesian Modelling and Decisions under Uncertainty*

Day 3: Check the model against its own data, compare candidates by prediction, prove the code right and measure what the priors decide

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-401

#### [day3#agenda] Is the model good enough

*Today*

- **Session 1 · Posterior predictive checks**: Replicated data from the posterior, and the test statistics that expose a misfit
- **Session 2 · Comparing models by predictive accuracy**: Expected log predictive density, approximate leave-one-out and its diagnostics
- **Session 3 · Is the code right**: Parameter recovery and simulation-based calibration as tests of a model implementation
- **Session 4 · How much the priors matter**: Prior sensitivity by refitting and by power-scaling, reported on the quantities the decision uses

#### [day3#review-day2] What a pooled estimate rests on

*Review of Day 2*

**Question:** A rural district of 1.5 km recorded one burst in five years. Its posterior rate under the Lab 2.4 model is 0.21. What contributes most to that number?

- A. Its own record: 1 burst over 7.5 km-years
- B. The rate predicted for its material and age, plus the audit prior on reporting
- C. The sampler's starting values
- D. The common rate of all 140 districts

### Session 1: Posterior predictive checks

#### [day3#s1] Posterior predictive checks

*Session 1*

- Simulate replicated data from a fitted model
- Choose test statistics that target the decision, such as the share of zeros
- Replace a model whose checks fail and check the replacement

Course map: Day 3 of 4, session 1 of 4

#### [day3#ppc-idea] A model that fits should be able to produce data like yours

*Ask the model for data*

1. **1 · Draw** parameters from the posterior
2. **2 · Replicate** 700 district-years from the model with those parameters
3. **3 · Compare** a statistic of the replicates with the same statistic of the data

This is a posterior predictive check: Day 1's check of the prior, now with the posterior.

> **Choose the statistic for the decision.** The total number of bursts fits almost any model; the variation from year to year decides how sure Day 4 can be.

#### [day3#two-statistics] Two statistics of the records, against the model's replicates

*The Poisson model of Day 2, checked*

| Districts over 10 km | Observed | Poisson replicates, 90% | Replicates as extreme |
| --- | --- | --- | --- |
| Dispersion: variance of the five yearly counts over their mean | 2.32 | 0.87 to 1.13 | 0.000 |
| Share of district-years with no burst | 0.048 | 0.021 to 0.050 | 0.12 |

The records are overdispersed: they vary more than a Poisson, whose variance equals its mean. The quiet years sit at the edge of the range without leaving it: **not every statistic exposes a misfit.**

#### [day3#ppc-pvalue] Where do the data sit among the replicates?

*Reading the last column*

- The share of replicates at least as extreme as the data is the posterior predictive p-value, p.
- Near 0 or 1: the model rarely produces data like these. The dispersion's p of 0.000 is that case.
- Near 0.5: no evidence against the model on this statistic. It is not proof that the model is right.
- The data are used twice, to fit and to check, so these p-values are cautious: a misfit has to be clear to show.

#### [day3#negbin] Let each year vary more than a Poisson allows

*Room for good and bad years*

> **Recap.** A negative binomial is a count distribution with one parameter more than the Poisson: the shape φ. Its variance is mean + mean² / φ.

```python
# file: Lab 3.1
phi = numpyro.sample("phi", dist.Gamma(2.0, 0.2))
numpyro.sample("y", dist.NegativeBinomial2(mean, phi), obs=y)
# variance = mean + mean**2 / phi
```

- Weather, pressure surges and repair campaigns move a district's year; the Poisson has no room for them.
- φ = 7.0, 90% interval 5.6 to 9.0 (the generating value was 6).
- Both statistics now sit inside the replicates: p = 0.34 and 0.48.

#### [day3#rootogram] Both models against all 700 district-years

*One more statistic*

Figure: Square root of the frequencies (a rootogram), from the course's quick run.

**This histogram cannot tell the two models apart.** The dispersion within each district, 2.32 against Poisson replicates of 0.87 to 1.13, separates them at once.

#### [day3#statistics-for-decision] Choose the statistics before looking, from what the decision needs

*Choosing the statistics*

| Statistic | The decision it protects |
| --- | --- |
| Variation within a district from year to year | how wide every interval is on Day 4 |
| Share of quiet years in busy districts | whether a district with no recorded burst is called safe |
| Largest year of each district | whether one event, such as a trunk main, drives a ranking |
| Total bursts in the network | none: the fit forces it |

Written down first, a check cannot be chosen because it passes.

#### [day3#check-ppc] Choosing a test statistic

*Checkpoint*

**Question:** The pipe network engineer proposes checking the Poisson model on the total number of bursts per year across the network. What do you tell him?

- A. The model was fitted to reproduce totals; check the variation within districts from year to year instead
- B. A good check: if the totals match, the model fits
- C. Checks are only valid on data the model has not seen
- D. If p is near 0.5 the model is proven correct

#### [day3#lab-3-1] Zeros and dispersion

Lab 3.1 · 25 min

Expose the Poisson model’s misfit on district-years without a burst and on dispersion, then fit a negative binomial and check it the same way.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D3_1_expose_poisson_misfit.ipynb)

- [ ] Replicated data from the Poisson model (6 min)
- [ ] Share of zeros and dispersion (6 min)
- [ ] Fit a negative binomial (6 min)
- [ ] The same checks for the negative binomial (5 min)
- [ ] A verdict in two sentences (2 min)
- [ ] ✱ Stretch: Draw a rootogram of both models

### Session 2: Comparing models by predictive accuracy

#### [day3#s2] Comparing models by predictive accuracy

*Session 2*

- Estimate expected log predictive density by Pareto-smoothed importance sampling
- Compare models by the difference and its standard error, not by the ranking alone
- Find influential observations from Pareto k and decide what to do about them

Course map: Day 3 of 4, session 2 of 4

#### [day3#loo-idea] Which model should we use?

*Three models of the same 700 district-years*

A colleague proposes the one that fits the data best.

- Adding parameters usually improves the fit to the data already seen. Predicting unseen data is the fair contest.
- Leave one district-year out, refit, predict it; repeat for all 700. This is leave-one-out cross-validation.
- The score is the expected log predictive density of a new district-year, elpd; higher is better.

#### [day3#elpd-meaning] elpd adds up the log probability given to each held-out district-year

*What elpd measures*

```
elpd_loo = sum over i of log p(y_i | all data except i)
```

- In Lab 3.2 the negative binomial leads the hierarchical Poisson by 110 over 700 district-years: 0.16 per district-year.
- e0.16 = 1.17: it gives each held-out count about 17% more probability, as a geometric mean.
- The log score punishes a model that is too sure of a wrong count, which is the Poisson's failing here.

#### [day3#psis-how] Reweight the draws of one fit as if each point had been left out

*Avoiding 700 refits*

1. **1 · Weight** each draw by 1 / p(y_i | draw): draws that predicted point i badly count more
2. **2 · Smooth** replace the largest weights by a fitted Pareto tail
3. **3 · Check** Pareto k, the shape of that tail, says whether the weights can be trusted

Reweighting draws is importance sampling; with the smoothing, the method is PSIS-LOO.

> **Above 0.7**, leaving the point out would move the posterior too far for reweighting to follow.

#### [day3#loo-table] Three models, scored on district-years they did not see

*Reading the comparison*

| Model | elpd | Effective parameters (p_loo) | Difference from best | SE of difference |
| --- | --- | --- | --- | --- |
| Hierarchical negative binomial | -1,393 | 66 | 0 | – |
| Hierarchical Poisson | -1,503 | 158 | -110 | 23 |
| Complete pooling, Poisson | -1,710 | 22 | -317 | 54 |

**The negative binomial hierarchy predicts best, by far more than its error:** about 5 standard errors. Read the difference against its own standard error, not against the elpd's.

#### [day3#pareto-k] D017 had 54 bursts in 2023, against 18 to 27 in its other years

*A point that sways the comparison*

- The Poisson hierarchy flags six district-years with k above 0.7, this one among them.
- The pipe network engineer confirms that a trunk main failed. The year is real; deleting it would understate risk.
- The negative binomial expects some unusual years: it flags one, at 0.71. Choose a model that one year does not overturn.

- **A flagged point is a question.** Ask what happened before deciding what to do. An error is corrected; an event is modelled.

#### [day3#when-k-high] Three questions about the same model

*Choosing the cross-validation*

| The question | Leave out | Tool |
| --- | --- | --- |
| Next year of a known district | one district-year | PSIS-LOO; refit the few points above 0.7 |
| A district the model has not seen | a whole district | K-fold by district: split the districts into K parts, refit without each. Under PSIS, dozens exceed 0.7 |
| A region added next year | a group of districts | K-fold by group |

**Leave out what the decision will meet next.** Day 4 decides for known districts, so leaving out district-years is the right contest here.

#### [day3#check-loo] Reading a model comparison

*Checkpoint*

**Question:** Model A has elpd -1,402 (SE 35) and model B -1,408 (SE 36). The difference is 6 with a standard error of 5. The capital planning lead asks which to use.

- A. A: it has the higher elpd
- B. Neither can be told apart because 6 is small next to 35
- C. No clear winner on prediction: choose by the checks, simplicity and what the decision needs
- D. The one with more parameters

#### [day3#lab-3-2] Three models by leave-one-out

Lab 3.2 · 25 min

Compare three candidate models by approximate leave-one-out, inspect the influential district-years, and choose one for the decision.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D3_2_compare_three_models.ipynb)

- [ ] Three candidates and their log likelihoods (5 min)
- [ ] Approximate leave-one-out for each (5 min)
- [ ] The difference and its standard error (5 min)
- [ ] Pareto k: the influential district-years (6 min)
- [ ] Choose a model for the decision (4 min)
- [ ] ✱ Stretch: Leave out whole districts instead of district-years

### Session 3: Is the code right

#### [day3#s3] Is the code right

*Session 3*

- Recover known parameters from data simulated by the model
- Run a short simulation-based calibration and read its rank histograms
- Locate and fix an implementation error from the parameter that fails

Course map: Day 3 of 4, session 3 of 4

#### [day3#one-run-proves-little] One simulated dataset, and both parameters recovered

*A colleague tested the model*

- Simulate from known values, fit, and look for them in the posterior: parameter recovery. Here α and β fall inside their 90% intervals.
- **One successful recovery proves little.** The model still has an error; one run can pass by luck.
- A correct model misses the truth 10% of the time; a wrong one can cover it often.

- **Lab 3.3's starting point.** 20 northern districts, 445 km, a Poisson rate with an age effect. The simulator is right; one line of the model is not.

#### [day3#recovery-vs-sbc] How would you make luck less likely?

*Testing model code*

Repeat the recovery with many truths drawn from the prior: simulation-based calibration.

|  | Parameter recovery | Simulation-based calibration |
| --- | --- | --- |
| Truths tested | one, chosen by you | 100, drawn from the prior |
| Fits | 1 | 100 |
| Passes by luck | often | rarely |
| Finds an error that shows only for some true values | only if you chose such a value | usually: the truths cover the prior |

#### [day3#sbc-steps] Where does the truth rank among the draws?

*Calibration, step by step*

1. **1 · Simulate** parameters from the prior, then data
2. **2 · Fit** the model to those data: 99 draws
3. **3 · Rank** count draws below the true value: 0 to 99
4. **4 · Repeat** 100 times; plot each parameter's ranks

> **If the code is right, every rank is equally likely.** The rank histogram is flat.

#### [day3#rank-shapes] Each shape points to a different mismatch

*Reading a rank histogram*

| Shape | The posterior is | A typical cause |
| --- | --- | --- |
| Flat | right | – |
| U: piles at both ends | too narrow | a prior in the model narrower than the simulator's |
| Hump in the middle | too wide | a prior in the model wider than the simulator's |
| Slope to one side | biased | a wrong sign, offset or exposure |

Read the shape, not single bars: with 100 simulations, a bin of a tenth expects 10 ranks, give or take 3.

#### [day3#sbc-limits] What a flat histogram tells you, and what it does not

*After a passed calibration*

- **It finds.** Coding errors, wrong parameterisations, a sampler that cannot fit the model.
- **It misses.** The same mistake in both the simulator and the model; a model that is wrong about the water authority. **It tests the code against the simulator, not the model against the world.**
- **It costs.** 100 fits per calibration. Small models and short chains make it a few minutes on a laptop.

#### [day3#check-sbc] Reading rank histograms

*Checkpoint*

**Question:** In a calibration of 200 simulations, a parameter's ranks form a hump: few near 0 or 99, many in the middle. What does it say?

- A. The posterior is approximately normal, as expected
- B. The posterior is too narrow
- C. The posterior is too wide: the truth sits near its middle too often
- D. The sampler needs more warm-up

#### [day3#lab-3-3] Simulation-based calibration

Lab 3.3 · 25 min

Run a short simulation-based calibration of a supplied model, locate its seeded coding error from the ranks, fix it and show the corrected model passes.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D3_3_locate_seeded_error.ipynb)

- [ ] Parameter recovery on one dataset (5 min)
- [ ] The calibration loop (8 min)
- [ ] Ranks for each parameter (5 min)
- [ ] Find and fix the line (4 min)
- [ ] Calibrate again (3 min)
- [ ] ✱ Stretch: Calibrate a derived quantity: the rate of a district whose pipes average 40 years

#### [day3#sbc-result] The ranks before and after the fix

*What the calibration found*

| Share of ranks in the outer fifth (expected 20%) | α | β |
| --- | --- | --- |
| Colleague's model | 33% (p = 0.09) | 69% (p < 0.001) |
| Fixed model | 23% (p = 0.44) | 25% (p = 0.66) |

p, from a chi-square test: how often flat ranks would give ten bins at least this uneven. It tests all ten bins, not the share.

**β's ranks pile up at both ends: its prior is five times too narrow.**

```python
# file: the line
beta = numpyro.sample("beta", dist.Normal(0.3, 0.2 ** 2))   # a variance where the scale belongs
```

### Session 4: How much the priors matter

#### [day3#s4] How much the priors matter

*Session 4*

- Run a power-scaling sensitivity diagnostic
- Refit with alternative priors that someone could defend
- Summarise what changes for the decision and what does not

Course map: Day 3 of 4, session 4 of 4

#### [day3#power-scaling] Make the priors a little weaker and a little stronger, and see what moves

*How much the priors matter*

- Power-scaling raises the prior density to a power: 0.8 weakens it, 1.25 strengthens it.
- Reweight the existing draws by importance sampling: no refit needed.
- Report the shift of each decision quantity in posterior standard deviations.

**0.03** largest shift, in posterior sd (rural rate)

#### [day3#prior-vs-likelihood] Scaling the likelihood too separates three different situations

*Two kinds of sensitivity*

| Prior moves it | Likelihood moves it | Reading |
| --- | --- | --- |
| no | yes | the data dominate: τ and the rural rate here, prior shifts of 0.03 sd or less |
| yes | no | the data say little; the prior carries the answer, as the reporting share did in Lab 2.4 |
| yes | yes | prior and data disagree: a conflict to explain, not to hide |

#### [day3#three-priors] Refit with three priors on the spread between districts

*Priors someone could defend*

| Prior on τ | τ (median) | Rural, no sensors, rate | Top 15 shared with base |
| --- | --- | --- | --- |
| HalfNormal(0.2) | 0.31 | 0.235 | 15 |
| HalfNormal(0.5), base | 0.32 | 0.232 | 15 |
| HalfNormal(2.0) | 0.32 | 0.229 | 15 |

**Three priors, one list of districts.** With 140 districts, the data pin τ; the prior on the spread does not change the plan.

#### [day3#which-prior-matters] Three sentences about the priors

*The summary for the director*

1. The priors on spread and shape barely move the decision quantities.
2. **The prior that matters is the one on reporting, and it rests on one audit.** It moves the rural no-sensor rates almost one for one (Lab 2.4's stretch).
3. So the money for better information goes to reporting, not to refining the model: Day 4, session 3.

#### [day3#sensitivity-in-memo] The memo states the priors tested and the one that carries its answer

*Writing it up*

1. What was varied, and how: power-scaling at 0.8 and 1.25; three priors on τ.
2. What moved, and by how much: at most 0.03 posterior sd; the 15 highest-rate districts unchanged.
3. The prior the data cannot check: the reporting share, Beta(14, 6) from one audit, and what the plan would do at the ends of its interval.

#### [day3#check-sensitivity] Reporting sensitivity

*Checkpoint*

**Question:** Power-scaling shows that no quantity shifts by more than 0.03 posterior sd. The director of asset management asks whether the priors can now be ignored in the memo.

- A. Yes: the analysis is insensitive to its priors
- B. Yes, and the analysis could have used maximum likelihood instead
- C. No: sensitivity cannot be known until new data arrive
- D. No: state the priors tested, and name the reporting prior, which the data cannot check

#### [day3#lab-3-4] Prior sensitivity

Lab 3.4 · 25 min

Run a power-scaling diagnostic, refit with two other priors on the district spread, and summarise what changes for the rural rates and the ranking of districts.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D3_4_run_prior_sensitivity.ipynb)

- [ ] The base fit and the power-scaling diagnostic (6 min)
- [ ] Two alternative priors on the spread (7 min)
- [ ] What changes: spread, rural rates, top 15 (7 min)
- [ ] A summary for the director (5 min)
- [ ] ✱ Stretch: Do the same for the prior on the negative binomial shape

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Check what the decision needs.** Choose statistics the fit does not force; the variation from year to year sank the Poisson.
- **Test the code, not one run.** Calibration over many simulations found a line that one recovery missed.
- **Name the prior that matters.** Spread and shape priors barely move the plan; the reporting prior does.

#### [day3#next] Day 4: Bayesian decisions

*Next*

Tomorrow turns the posterior into decisions: an action for each district, honest rankings and the price of more data. Read the consultant's report in labs/data/review before you come: Lab 4.4 reviews it.
