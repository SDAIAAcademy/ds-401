---
course: "Bayesian Modelling and Decisions under Uncertainty"
code: "DS-401"
version: "2027.5.1"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-401/slides/day2.html"
---

# Bayesian Modelling and Decisions under Uncertainty

## Day 2: Pooling across districts

Let districts with little data borrow strength from the others, and say what that borrowing does to the rural ones

#### [day2#title] Pooling across districts

*SDAIA Academy · Bayesian Modelling and Decisions under Uncertainty*

Day 2: Let districts with little data borrow strength from the others, and say what that borrowing does to the rural ones

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-401

#### [day2#agenda] Pooling across districts

*Today*

- **Session 1 · No, complete and partial pooling**: Three ways to treat 140 districts, the shrinkage a hierarchy implies, and how much of the variation lies between districts
- **Session 2 · Group-level predictors**: Shrinking towards a prediction instead of towards one grand mean
- **Session 3 · The funnel and non-centred models**: Why hierarchical models diverge when data are thin, and the reparameterisation that repairs them
- **Session 4 · Under-reporting as measurement error**: Bursts that happen but are not recorded, modelled instead of ignored

#### [day2#review-day1] Before reading a fit

*Review of Day 1*

**Question:** A colleague's fit reports R-hat 1.004 and bulk ESS 900, but 23 divergences. She wants to publish the rate ratios. What do you advise?

- A. Not yet: find where the divergences sit and change the model or its form, then refit
- B. Publish: R-hat and ESS are fine
- C. Run twice as many draws and publish
- D. Drop the divergent draws and publish the rest

### Session 1: No, complete and partial pooling

#### [day2#s1] No, complete and partial pooling

*Session 1*

- Fit no-pooling, complete-pooling and partial-pooling models of the same counts
- Compute a district’s shrinkage from its data and the spread between districts
- Check whether pooling pulls one group of districts towards another’s average

Course map: Day 2 of 4, session 1 of 4

#### [day2#recall-clustered] Five years of one district are alike

*Counts that come in groups*

> **Recap.** Repeated counts from one group carry less information than separate ones. Clustered standard errors widen the intervals for that.

- The correction leaves every estimate as it was. It says nothing about each district's own rate.
- Today: 140 district rates, each estimated. How far the districts differ becomes a parameter of the model.

#### [day2#three-poolings] Three ways to estimate 140 district rates

*140 rates to estimate*

- **Each district alone.** One rate per district, from its own record. Tiny districts get wild estimates; 13 with no recorded burst look perfectly safe. This is no pooling.
- **One rate for all.** Every district is average, including the old asbestos-cement ones. This is complete pooling.
- **One population.** District rates drawn from a common distribution. The data decide how much each district borrows from the others. This is partial pooling.

#### [day2#population] Each district's rate is a draw from a population of districts

*Partial pooling from first principles*

```
# file: the model
log rate_j = α + η_j
η_j ~ Normal(0, τ)
bursts_jt ~ Poisson(rate_j × km_j)
```

- α: the log rate of a typical district. τ: how far districts differ from it.
- τ = 0 is complete pooling; τ very large is no pooling.
- τ is estimated from all 140 districts, so the data decide how much each one borrows.
- A model whose parameters come from a population with its own parameters is a hierarchical model.

#### [day2#hierarchy-code] One line makes the districts a population

*The hierarchy as code*

```python
# file: Lab 2.1
alpha = numpyro.sample("alpha", dist.Normal(np.log(0.10), 1.0))
tau = numpyro.sample("tau", dist.HalfNormal(0.5))
with numpyro.plate("district", J):
    eta = numpyro.sample("eta", dist.Normal(alpha, tau))   # the population
numpyro.sample("y", dist.Poisson(jnp.exp(log_km + eta[d])), obs=y)
```

In the code, `eta` is a district's whole log rate: α + η_j of the last slide.

The spread τ has a prior like any other unknown. Its posterior sets the pooling between the two extremes.

#### [day2#shrinkage-factor] Weight on a district's own record = τ² / (τ² + its own noise)

*How far a district is pulled*

The estimate is a weighted average, on the log scale, of the district's own log rate and the population's. The population's weight is the shrinkage.

| Typical district, τ = 0.56, τ² = 0.31 | Bursts in 5 years | Noise, about 1 / bursts | Weight on own record | Shrinkage |
| --- | --- | --- | --- | --- |
| Rural | 2 | 0.50 | 0.38 | 0.62 |
| Suburban | 20 | 0.05 | 0.86 | 0.14 |
| Urban | 57 | 0.018 | 0.95 | 0.05 |

#### [day2#shrinkage-by-kind] Shrinkage in the fitted model, by kind of district

*The formula was an approximation*

| Item | Value |
| --- | --- |
| Rural | 0.55 |
| Suburban | 0.12 |
| Urban | 0.04 |

Median shrinkage towards the common rate (0: own estimate, 1: common rate). τ = 0.56, 90% interval 0.49 to 0.65 (quick run).

**Rural districts borrow most of their estimate; urban ones keep their own.**

#### [day2#share-between] Share between districts = τ² / (τ² + the variation of one year's count)

*How much of the variation is between districts*

| Typical district | Bursts a year | Within, ln(1 + 1/bursts) | Share between |
| --- | --- | --- | --- |
| Rural | 0.4 | 1.25 | 0.20 |
| Suburban | 4.0 | 0.22 | 0.58 |
| Urban | 11.4 | 0.084 | 0.79 |

A rural year is mostly chance; an urban year mostly reflects the district. The same share is what makes clustered standard errors wider.

#### [day2#rural-pull] How much of the real rural difference does the pooled model keep?

*Against the true rates*

- **0.725** true gap of rural districts above the common rate (log scale)
- **0.113** the gap the estimates keep
- **16%** of the real difference survives

> **Pooling towards one rate hides how much riskier the rural districts are.** Most kilometres are urban, so the common rate is an urban rate. A plan built on these estimates under-invests where the pipes are oldest.

#### [day2#defend-pooling] Not "is pooling allowed?" but "what does it do, and to whom?"

*Defending the choice*

1. **Why partial pooling:** 51 districts recorded fewer than five bursts; alone, their estimates are noise.
2. **What it does:** small districts borrow from the population, here more than half of a typical rural estimate.
3. **Whom it affects:** the rural districts, whose risk it understates while one urban-dominated rate is the target.
4. **What changes next:** shrink towards a prediction for each district's material and age.

#### [day2#check-pooling] A district with no recorded burst

*Checkpoint*

**Question:** D120 is a rural district of 2.2 km with no burst recorded in five years. What does each model say about its rate?

- A. No pooling and complete pooling both give it a rate near zero
- B. Partial pooling gives it exactly the common rate
- C. No pooling: near zero; complete: the common rate; partial: between, close to the common rate
- D. No model can say anything until it has a burst

#### [day2#lab-2-1] Three poolings and the rural districts

Lab 2.1 · 25 min

Fit the three models, plot how far each district’s estimate moves, and test whether partial pooling pulls rural districts towards the urban average.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D2_1_fit_all_three.ipynb)

- [ ] Three models from one function (5 min)
- [ ] Fit no, complete and partial pooling (6 min)
- [ ] The shrinkage plot (5 min)
- [ ] Are rural districts pulled towards the urban average? (6 min)
- [ ] A defence of the pooling in three sentences (3 min)
- [ ] ✱ Stretch: Plot shrinkage against each district’s number of recorded bursts

### Session 2: Group-level predictors

#### [day2#s2] Group-level predictors

*Session 2*

- Add district-level predictors to the mean of a hierarchical model
- Compare the between-district spread before and after
- Explain why predictors change who is shrunk towards what

Course map: Day 2 of 4, session 2 of 4

#### [day2#shrink-to-prediction] Shrink each district towards what its pipes predict, not towards the average

*What the pipes say*

```python
# file: Lab 2.2
mu = alpha + X @ beta          # material and age
eta = mu + tau * z             # district effect around it
```

- Material and age are group-level predictors: one value per district, known for all 140.
- A rural asbestos-cement district of 40 years is now pulled towards the rate of such networks.
- τ now measures what material and age leave unexplained.

#### [day2#tau-falls] How much of the difference between districts do the pipes explain?

*The spread between districts*

- **0.56** τ without predictors
- **0.41** τ with material and age
- **47%** of the variance between districts explained

#### [day2#rural-bias-table] Is the rural bias gone?

*Estimates against the truth*

| Mean log(estimate / true rate) | Without predictors | With material and age |
| --- | --- | --- |
| Rural | -0.61 | -0.25 |
| Suburban | -0.11 | -0.12 |
| Urban | -0.06 | -0.07 |

**The predictors remove much of the rural bias, not all of it.** Rural estimates are still about 22% below the truth.

Most rural districts have no sensors: session 4.

#### [day2#rural-indicator] Add a "rural" predictor: do the rural estimates get closer to the truth?

*One more predictor*

- Its coefficient comes out negative: -0.21, 90% interval -0.48 to 0.04.
- Rural estimates move further from their true rates: -0.32 on the log scale.
- It fits the records better and the truth worse: it learns the low *reported* counts of rural districts, most without sensors.

- **A predictor that stands for a missing variable.** "Rural" here means "no sensors". Model the recording process instead (session 4).

#### [day2#group-predictor-cost] Which of these would you add to the model?

*Choosing group-level predictors*

- **Material, age.** Already in the model.
- **Pressure, soil.** Plausible; the case organisation, a water authority, has them for urban districts only. A missing value is a modelling problem of its own.
- **District kind.** Known for all, but stands for several things at once, including how bursts are recorded.

**A good group-level predictor is known for every group and plausibly causal.** Material and age pass both tests.

#### [day2#check-predictors] What τ means now

*Checkpoint*

**Question:** After adding material and age, τ fell from 0.56 to 0.41. The director of asset management asks what that means for a rural asbestos-cement district with 3 recorded bursts.

- A. It is now pulled towards the rate predicted for old asbestos-cement networks, and somewhat more strongly
- B. It is pooled less because the model now knows more
- C. Its own three bursts no longer matter
- D. Its rate has fallen by 0.15

#### [day2#lab-2-2] Material and age at the district level

Lab 2.2 · 25 min

Add pipe material and age to the hierarchical model and compare the spread between districts and the rural shrinkage with Lab 2.1.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D2_2_add_pipe_material.ipynb)

- [ ] District-level predictors in the mean (6 min)
- [ ] Fit and diagnose (5 min)
- [ ] The spread between districts, before and after (4 min)
- [ ] The rural districts again (6 min)
- [ ] What the predictors explain (4 min)
- [ ] ✱ Stretch: Add the district kind as a predictor and discuss what it stands for

### Session 3: The funnel and non-centred models

#### [day2#s3] The funnel and non-centred models

*Session 3*

- Recognise the funnel geometry behind divergences in a hierarchical model
- Rewrite a centred model in non-centred form
- Show that the repaired model gives a trustworthy answer

Course map: Day 2 of 4, session 3 of 4

#### [day2#the-funnel] The draws of one small district's effect, against the spread τ

*The shape the sampler must follow*

Figure: Sketch. In Lab 2.3's quick run, every one of this model's 59 divergences had τ below its median; in full mode, all 108.

This shape is a funnel. A step size that suits the mouth is far too large for the neck.

#### [day2#centred-vs-noncentred] Sample standard district effects, then scale them by τ

*Same model, different coordinates*

The centred form samples each district's effect directly.

```python
# file: centred
eta = sample("eta", Normal(mu, tau))
```

The non-centred form samples z, then builds the effect.

```python
# file: non-centred
z = sample("z", Normal(0, 1))
eta = deterministic("eta", mu + tau * z)
```

The joint distribution is identical. In z, the posterior has no funnel: its shape no longer depends on τ.

#### [day2#repair-numbers] The 49 districts under 4 km, fitted in both forms

*After the rewrite*

|  | Divergences | R-hat | Bulk ESS | E-BFMI |
| --- | --- | --- | --- | --- |
| Centred | 59 | 1.037 | 49 | 0.10 |
| Non-centred | 0 | 1.004 | 563 | 0.82 |

Same priors, same 300 warm-up iterations, 2,000 kept draws (quick run).

**The repair is the model's form, not more draws.**

#### [day2#tau-interval] What each form says about τ

*Did the answer change?*

| Item | Value |
| --- | --- |
| Centred | 0.095 to 0.491 |
| Non-centred | 0.018 to 0.514 |

90% intervals of τ for the small districts; a bar shows the length of its interval.

**The centred fit missed the small values of τ.** So it pools these districts less than the data allow.

#### [day2#target-accept-trap] The centred form again, with a much smaller step

*Target acceptance rate 0.99*

- **0** divergences at target_accept 0.99
- **1.144** R-hat, still far above 1.01

- A smaller step reaches a little further into the neck, slowly.
- The chains still disagree, and τ's interval still starts at 0.061.
- **The divergences went, the problem stayed.** Change the geometry; do not only shrink the step.

#### [day2#when-centred] The centred form on 49 small districts, and on all 140

*The same form, more data*

- **49 small districts, centred.** 59 divergences in the quick run: little data per district, the prior's funnel dominates.
- **All 140 districts, centred.** No divergence, bulk ESS above 1,000 in Lab 2.1: large districts pin their own effects, so there is no funnel.

> **Choose the form by the data, then check.** With strong data in every group, the centred form can be the better one. The diagnostics, not a habit, decide.

#### [day2#check-funnel] A divergent hierarchical model

*Checkpoint*

**Question:** A hierarchical model of 50 small districts gives 60 divergences, all at small τ. What is the best first step?

- A. Raise target_accept to 0.99 until the divergences stop
- B. Drop the districts with fewer than three bursts
- C. Switch to complete pooling, which never diverges
- D. Rewrite the district effects in non-centred form and refit

#### [day2#lab-2-3] Repair a divergent model

Lab 2.3 · 25 min

Reproduce the divergences of the centred model on the small districts, locate them in the funnel, and repair the model by non-centred parameterisation.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D2_3_repair_divergent_model.ipynb)

- [ ] Reproduce the divergences (5 min)
- [ ] Where they sit: the spread against one district (5 min)
- [ ] Write the non-centred model (7 min)
- [ ] Refit and compare the diagnostics (5 min)
- [ ] The same answer, now trustworthy? (3 min)
- [ ] ✱ Stretch: Raise the target acceptance rate of the centred model instead, and compare

### Session 4: Under-reporting as measurement error

#### [day2#s4] Under-reporting as measurement error

*Session 4*

- Write reported counts as true counts thinned by a reporting share
- Use an audit to set an informative prior on what the data cannot identify
- Report corrected rates for districts without sensors with their wider uncertainty

Course map: Day 2 of 4, session 4 of 4

#### [day2#reported-not-happened] Rural districts without sensors report 29% fewer bursts per kilometre

*With and without sensors*

| Item | Value |
| --- | --- |
| With sensors | 0.244 |
| Without sensors | 0.173 |

Reported bursts per km-year, rural districts only.

- Real difference, or bursts nobody recorded?
- The counts alone cannot say: rate λ with reporting share p gives the same counts as rate λp fully reported. The two are not identified by the data.

#### [day2#measurement-model] Model what was recorded as a share of what happened

*From a burst to a record*

1. **True bursts** Poisson(km × rate)
2. **Each one reported** with probability p
3. **Recorded bursts** Poisson(km × rate × p)

A record that differs from what happened has a measurement error; here the model includes it.

```python
# file: Lab 2.4
p = jnp.where(sensors, 1.0, p_raw)      # p_raw: prior from the audit, next slide
y ~ Poisson(exp(log_km + eta[d] + log(p)[d]))
```

#### [day2#audit-prior] The 2024 audit sets the prior the data cannot replace

*An informative prior, with its source*

- The leak detection team listened to 6 districts without sensors for a season: 28 of 40 bursts found had been reported.
- Beta(14, 6), a distribution over shares: mean 0.70, 90% interval 0.52 to 0.85. That is the audit at half weight.
- Half weight because six districts in one season may not represent all 76.

- **The reason for this prior.** Cites a measurement, its size and why it was discounted: the standard of Day 1, applied to an informative prior.

#### [day2#bias-removed] Districts without sensors, before and after the reporting term

*Estimates against the truth, again*

| Without sensors, mean log(estimate / truth) | Lab 2.2 model | With reporting term |
| --- | --- | --- |
| Rural | -0.28 | -0.02 |
| Suburban | -0.27 | 0.03 |
| Urban | -0.37 | -0.05 |

**The bias is gone, and the uncertainty shows.** Urban districts without sensors had precise counts; their relative interval widens from 0.55 to 0.69. The reporting share is now their main uncertainty.

#### [day2#prior-carries-it] The counts taught the model almost nothing about reporting

*What the correction rests on*

**0.98** posterior sd of the reporting share over its prior sd, districts without sensors

- The correction is exactly as good as the audit.
- The memo must say so, and name the districts that depend on it.
- Better data on reporting is what Day 4's survey would buy.

#### [day2#check-reporting] Reading the correction

*Checkpoint*

**Question:** After adding the reporting term, a rural district without sensors moves from 0.18 to 0.26 bursts per km-year. The capital planning lead asks what the increase rests on.

- A. On the district's own burst counts, which reveal its reporting rate
- B. Mainly on the audit prior: the counts cannot separate rate from reporting
- C. On the sampler having more draws
- D. On an error in the burst register that the model fixed

#### [day2#lab-2-4] A reporting rate for districts without sensors

Lab 2.4 · 25 min

Add a reporting-rate term with an audit-based prior for districts without sensors and compare their corrected rates with the uncorrected ones.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D2_4_add_reporting_rate.ipynb)

- [ ] Reported bursts with and without sensors (4 min)
- [ ] The audit prior on the reporting share (5 min)
- [ ] Add the reporting term (7 min)
- [ ] Corrected rates for districts without sensors (6 min)
- [ ] What the data cannot tell apart (3 min)
- [ ] ✱ Stretch: Change the audit prior and watch the corrected rates follow it

#### [day2#wrap-up] Three things to keep

*Day 2 · wrap-up*

- **Say whom pooling moves.** Small districts borrow most; check whether they borrow from the right population.
- **Fix the geometry.** Divergences at small τ: non-centre the model, then check again.
- **Model the recording.** What was reported is not what happened; an audit-based prior carries what the counts cannot.

#### [day2#next] Day 3: Is the model good enough

*Next*

Tomorrow's first lab is AI-off: you write a version of today's model that lets one district's years vary more. Reread Lab 2.4's model before you come.
