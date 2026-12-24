---
course: "Bayesian Modelling and Decisions under Uncertainty"
code: "DS-401"
version: "2027.5.1"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-401/"
---

# Bayesian Modelling and Decisions under Uncertainty

Build Bayesian models of uneven data, prove the computation and the code are sound, and turn the posterior into a decision with a price on further data

Participants build Bayesian models that support decisions and judge models built by others. On synthetic burst records from 140 districts of a fictional water utility, they test priors by simulation, fit and diagnose Hamiltonian Monte Carlo, pool small districts hierarchically, check and compare models by predictive accuracy, and verify code by simulation-based calibration. The last day turns posteriors into a replacement plan by its expected loss, the Bayes action, and prices a proposed leak survey by its value of information.

- **Audience:** Practitioners. Data scientists who have completed the level 300 core or can show equivalent work: a defended analysis with a validated model or a causal estimate that they can explain.
- **Prerequisites:** DS-301 Regression and Generalised Linear Modelling; Fits and interprets generalised linear models in code; Simulates from probability distributions and computes a likelihood
- **Case study:** A water authority with 140 districts: The case organisation is a fictional water authority with 140 districts, from 200 km urban networks to rural networks of one or two kilometres, some with burst sensors and most rural ones without. Participants model five years of synthetic burst records with known generating parameters (seed 401), with planted problems to find: very unequal districts, under-reporting where no sensors listen, extra year-to-year variation, a trunk-main failure year, a seeded coding error and a consultant analysis with six flaws; the posterior then decides a re-piping plan within a capital budget and the price of an acoustic leak survey.

## Outcomes

- LO1 (Applied): Implement a Bayesian workflow from prior predictive simulation to sampler diagnosis, given a burst-count model with network length as exposure
- LO2 (Performance): Design a hierarchical model for districts with very unequal data and defend the pooling it implies, given 140 districts, a third with fewer than five recorded bursts
- LO3 (Performance): Evaluate competing models by posterior predictive checks and approximate leave-one-out cross-validation and choose one for the decision, given three candidate models of the same data
- LO4 (Performance): Diagnose an error in a model implementation by parameter recovery and simulation-based calibration, given a model with a seeded coding error
- LO5 (Performance): Choose a replacement plan as the Bayes action, the plan with the lowest expected loss under the posterior, and price further data by its value of information, given costs, a capital budget and an offered acoustic leak survey
- LO6 (Performance): Review another analyst's Bayesian analysis for priors, computation, checking and reporting, given an analysis with six planted flaws

## Day 1: From priors to posteriors

Write the story that makes the data, test the priors by simulation, fit with Hamiltonian Monte Carlo and read whether the computation can be trusted

#### [day1#title] From priors to posteriors

*SDAIA Academy · Bayesian Modelling and Decisions under Uncertainty*

Day 1: Write the story that makes the data, test the priors by simulation, fit with Hamiltonian Monte Carlo and read whether the computation can be trusted

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-401

#### [day1#agenda] From priors to posteriors

*Today*

- **Session 1 · Models that generate data**: A burst count as a generative story, and Bayes’ rule computed on a grid
- **Session 2 · Priors you can defend**: Priors judged by what they predict, before any outcome is seen
- **Session 3 · Fitting with Hamiltonian Monte Carlo**: Why sampling replaces the grid, and how HMC and NUTS move through a posterior
- **Session 4 · Reading the computation**: The diagnostics that decide whether a fit can be read, and when an approximation is enough

#### [day1#course-map] The course at a glance

*Bayesian Modelling and Decisions under Uncertainty*

#### [day1#the-decision] Every model this week ends in one decision about pipes

*The case organisation: a water authority*

- **The question.** The water authority's director of asset management must choose which of 140 districts to re-pipe or repair within a capital budget.
- **The data.** Five years of reported bursts, 2021 to 2025, from networks of 1.2 km to 198 km. Synthetic, with known generating values.
- **The difficulty.** A third of the districts recorded fewer than five bursts in five years, and most rural districts have no sensors.

#### [day1#prework-classification] May the authority's real files go into a hosted notebook?

*From the pre-work*

The pre-work asked you to classify them under the national data classification levels.

- **Burst counts per district:** propose Restricted, or Public if the data owner finds no impact.
- **Burst tickets with customers' addresses:** Restricted, and personal data under the Personal Data Protection Law.
- **So not before they are classified.** The classification decides where a notebook may run, and the data protection officer signs off before a real extract leaves the authority's systems. This course's files are synthetic, so Colab is allowed here.

#### [day1#setup-check] One notebook proves your setup: run it now

*Before the first lab*

```bash
# file: terminal
cd ds-401/labs
uv sync
uv run jupyter execute 00_setup_check.ipynb
```

- Or open `00_setup_check.ipynb` in Colab and run all cells.
- It imports NumPyro, JAX and ArviZ, fits a tiny model and prints the versions.
- Everything runs on a laptop processor. No model is downloaded and no key is needed.

> **AI policy.** The first model of each day (Labs 1.1, 2.1, 3.1, 4.1) is written without AI. In the other labs the tutor explains diagnostics and errors; it writes no model code.

### Session 1: Models that generate data

#### [day1#s1] Models that generate data

*Session 1*

- Write a generative model of burst counts with network length as exposure
- Compute a posterior on a grid from a prior and a likelihood
- Explain why the posterior of a small district leans on its prior

Course map: Day 1 of 4, session 1 of 4

#### [day1#recap-glm] What this course assumes

*Five ideas in one line each*

- **Exposure.** A count depends on how much was watched. That amount is the exposure; here, km of main over one year.
- **Poisson.** The Poisson is the usual distribution for a count when events come at a steady rate. Its variance equals its mean.
- **Offset.** An offset puts exposure into a count model: log E[bursts] = log km + α + Xβ. The coefficient of log km is fixed at 1.
- **Likelihood.** The likelihood of a candidate rate is how probable it makes the recorded counts.
- **One best value.** Maximum likelihood keeps the rate that makes the counts most probable. This week each unknown gets a distribution instead.

#### [day1#generative-story] Write the story that produces the bursts, then run it forwards

*From a rate to a record*

1. **1 · Rate** bursts per km of main per year
2. **2 · Exposure** times the district's km, for one year
3. **3 · Count** a Poisson draw with that mean
4. **4 · Register** the bursts somebody noticed (Day 2)

A model that can simulate its data is a generative model. You can test every later step against a truth you chose.

#### [day1#bayes-rule] Two sources say which burst rates are believable

*What engineers know, and what was counted*

- Before the data: the engineers expect about one burst per 10 km a year. Written as a distribution over the rate, that is the prior.
- For each candidate rate, multiply the prior by the likelihood.
- Scale the results to add up to 1: the posterior, what you believe after the data. This is Bayes' rule.
- Work in logs and subtract the maximum: products of many probabilities underflow to zero.

```python
# file: Lab 1.1, task 3
lp = log_prior(grid) + log_lik(grid, counts, km)
w = np.exp(lp - lp.max())
w = w / w.sum()   # posterior weights on the grid
```

#### [day1#small-and-large] The same calculation for the shortest network and the longest

*One prior, five years, two lengths*

| District | km | Bursts, 5 years | Median rate | 90% interval |
| --- | --- | --- | --- | --- |
| D011, urban | 198.0 | 87 | 0.087 | 0.073 to 0.104 |
| D043, rural | 1.2 | 2 | 0.194 | 0.058 to 0.523 |

A 90% posterior interval (or credible interval) holds the rate with probability 0.90.

**Five years say little about a 1.2 km district.** Its interval is 15 times wider, and its median still leans on the prior's centre.

#### [day1#grid-limit] A grid works for one rate and fails for 140

*From one rate to 140*

- **100** grid points for one rate
- **10^280** grid points for 140 rates at 100 points each

- The grid grows exponentially with the number of unknowns, and almost all of its points have negligible posterior weight.
- A sampler draws values of all the unknowns together, and draws more often where the posterior weight is high.

#### [day1#workflow-map] Where each day's work fits

*The week in five steps*

1. **Test the prior** Day 1
2. **Fit, and check the fit** Days 1 and 2
3. **Check and compare models** Day 3
4. **Test the code** Day 3
5. **Decide** Day 4

> **A Bayesian workflow is a loop, not a fit.** A failed check sends you back: the model is expanded or replaced, and every step runs again.

#### [day1#check-grid] A narrow posterior

*Checkpoint*

**Question:** Two districts share the prior. District P has 200 km and 90 bursts in five years; district Q has 2 km and 3 bursts. Which statement about their posteriors holds?

- A. P's posterior depends more on the prior than Q's
- B. Q's posterior is wider and closer to the prior's centre
- C. Both have the same width because the prior is the same
- D. Q's posterior is narrow because 3 bursts is a small number

#### [day1#lab-1-1] Simulate and recover a burst rate

Lab 1.1 · 25 min

Simulate burst counts from a rate you choose, recover it on a grid, then compare the posteriors of a small and a large district.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D1_1_simulate_burst_counts.ipynb)

- [ ] The generative story as a simulator (6 min)
- [ ] The log likelihood on a grid of rates (5 min)
- [ ] Prior times likelihood: the grid posterior (5 min)
- [ ] A small district and a large one (6 min)
- [ ] Where the grid stops working (3 min)
- [ ] ✱ Stretch: Simulate with year-to-year variation and see the grid posterior become too sure

### Session 2: Priors you can defend

#### [day1#s2] Priors you can defend

*Session 2*

- Translate a prior on a log scale into the units the engineers use
- Run a prior predictive simulation for every district
- Write a reason for each prior a model carries

Course map: Day 1 of 4, session 2 of 4

#### [day1#log-scale] A prior on the log rate means something only on the rate scale

*Reading a prior*

| Prior on the log rate | 5th percentile | Median | 95th percentile |
| --- | --- | --- | --- |
| N(0, 10), a contractor's | 0.00000013 | 0.78 | 17,000,000 |
| N(log 0.1, 1), from the engineers | 0.019 | 0.10 | 0.52 |
| N(log 0.5, 0.05), a vendor's | 0.46 | 0.50 | 0.54 |

N(centre, spread) is a normal distribution. Bursts per km of main per year, from 1,000 prior draws (quick run).

#### [day1#flat-not-harmless] A contractor calls the flat prior N(0, 10) "harmless"

*Letting the data speak*

No district in the region has ever had 500 bursts in a year.

**37%** of district-years simulated from N(0, 10) pass 500 bursts

- With little data, such a prior pulls small districts towards absurd values.
- With a lot of data it hardly matters, which is how it hides.

#### [day1#prior-predictive] Simulate data from the prior alone, then ask an engineer

*Before any data*

1. **1 · Draw** parameters from the prior
2. **2 · Simulate** a year in all 140 districts
3. **3 · Compare** with statements written before the data

This is a prior predictive check.

> **Not the burst counts.** Tuning a prior to the observed data uses the data twice and makes the posterior too sure.

#### [day1#too-tight] The vendor's prior against the engineers' second statement

*Two statements, three priors*

| Prior | District-years above 500 | Network totals in 300 to 3,000 |
| --- | --- | --- |
| N(0, 10), contractor | 37% | 10% |
| N(log 0.1, 1), engineers | 0% | 73% |
| N(log 0.5, 0.05), vendor | 0% | 0% |

**A prior can also be wrong by being too sure.** The vendor's never breaks the first statement, yet it rules out every network total the engineers call plausible.

#### [day1#reason-per-prior] Every prior in the notebook carries one sentence of reason

*Writing the reason down*

- **α ~ Normal(log 0.1, 1).** Centred on the engineers' "one burst per 10 km a year"; 73% of simulated network totals within their plausible range.
- **β age ~ Normal(0, 0.5).** exp(β) is a rate ratio: what the rate is multiplied by, here for 10 more years. Median 1.0, 95th percentile 2.3: "might double, never five times".

> **A reason quotes a number or a statement.** "It is the usual choice" is a label, not a reason.

#### [day1#weakly-informative] Rule out the impossible, stay open on the plausible

*How much a prior says*

- **Too vague.** Puts weight on rates no pipe ever had. Harms small districts.
- **Open on the plausible.** Spans every rate an engineer would accept, and little beyond: weakly informative.
- **Carries a measurement.** An audit, an earlier study: an informative prior. Day 2 uses one.

#### [day1#check-prior] Choosing the prior

*Checkpoint*

**Question:** A colleague sets the prior on the log burst rate by fitting it to the five years of observed counts, then fits the model to the same counts. What is the problem?

- A. Priors may never use data of any kind
- B. Nothing: with 700 counts the prior does not matter
- C. The data are used twice, so the posterior is too sure
- D. The sampler cannot handle a prior estimated from data

#### [day1#lab-1-2] Prior predictive checks

Lab 1.2 · 25 min

Simulate a year of bursts in all 140 districts from three candidate priors, compare with the engineers’ statements, keep one and reject two with reasons.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D1_2_run_prior_predictive.ipynb)

- [ ] Three priors in bursts per km-year (5 min)
- [ ] Simulate a year in every district from each prior (6 min)
- [ ] Compare with what the engineers know (5 min)
- [ ] Keep one prior, reject two, with a reason each (5 min)
- [ ] The prior of the age effect (4 min)
- [ ] ✱ Stretch: Prior predictive share of district-years without a burst

### Session 3: Fitting with Hamiltonian Monte Carlo

#### [day1#s3] Fitting with Hamiltonian Monte Carlo

*Session 3*

- Explain how Hamiltonian Monte Carlo uses the gradient of the log posterior
- Write a Poisson model with an offset in a probabilistic programming language
- Report rate ratios with posterior intervals

Course map: Day 1 of 4, session 3 of 4

#### [day1#draws-not-formulas] A pile of posterior draws answers any question you can compute

*Working with draws*

- A median, an interval, a probability: functions of the draws.
- Next year's expected bursts in D017: compute them in every draw, then summarise.
- The decision on Day 4 is a cost computed in every draw, then averaged.

```python
# file: Lab 1.3, task 5
mu = np.exp(a + b @ X[j]) * km[j]   # one value per draw
np.quantile(mu, [0.5, 0.05, 0.95])
```

#### [day1#hmc-intuition] How can a sampler move far and still stay where the weight is?

*A puck on a landscape*

- **Position.** The current values of all parameters.
- **Gradient.** The slope of the log posterior steers the path towards high density.
- **Momentum.** A random push, drawn fresh at each iteration.

This is Hamiltonian Monte Carlo (HMC). It follows the path in small leapfrog steps; the end point is accepted or rejected so that the draws come from the posterior.

#### [day1#nuts] Three settings, and none of them set by hand

*Settings of the path*

| Setting | When it is wrong | Who sets it |
| --- | --- | --- |
| Path length | too short: draws too alike; too long: slow | the No-U-Turn sampler (NUTS): doubles the path until it turns back; the number of doublings is the tree depth |
| Step size | too large for a curved region: the path breaks | warm-up, iterations that are then discarded: tuned to a target acceptance rate |
| Scale of each parameter | very different scales: slow | tuned in warm-up |

#### [day1#numpyro-model] The model is the generative story, written as code

*The model as code*

```python
# file: Lab 1.3
def pooled_model(d, log_km, X, y=None):
    alpha = numpyro.sample("alpha", dist.Normal(np.log(0.10), 1.0))
    beta = numpyro.sample("beta", dist.Normal(0.0, 0.5).expand([4]).to_event(1))
    eta = alpha + X @ beta                      # log rate per district
    numpyro.sample("y", dist.Poisson(jnp.exp(log_km + eta[d])), obs=y)
```

The same function simulates data when `y` is missing and conditions on it when `y` is given.

#### [day1#tool-slot] The labs use NumPyro; the workflow is the same in every tool

*Interchangeable examples*

In a probabilistic programming language you write the model; the tool supplies the sampler.

- **Stan.** Through CmdStanPy or CmdStanR; compiles a model to C++.
- **PyMC.** With Bambi for formula-style models.
- **NumPyro.** On JAX; installs without a compiler, runs on a laptop or Colab.
- **brms.** Formula models in R, fitted by Stan.

Diagnostics and comparison: ArviZ in Python; loo and bayesplot in R. Your capstone may use any of them.

#### [day1#pooled-result] Burst rates of each material against PVC of the same age

*Reading the posterior*

| Item | Value |
| --- | --- |
| Asbestos cement | 1.85 (1.71 to 2.02) |
| Cast iron | 1.33 (1.23 to 1.43) |
| Ductile iron | 1.22 (1.13 to 1.31) |
| Age, per 10 years | 1.35 (1.30 to 1.40) |

Rate ratios, posterior medians with 90% intervals; one Poisson rate per material and age (full run).

**Asbestos cement bursts nearly twice as often as PVC of the same age.**

#### [day1#check-offset] The offset

*Checkpoint*

**Question:** The capital planning lead asks why the model does not estimate a coefficient for log km, as it does for age. What do you answer?

- A. Because bursts are assumed proportional to length, so its coefficient is fixed at 1
- B. Because network length does not affect the number of bursts
- C. Because the sampler cannot estimate a coefficient on a logarithm
- D. Because its prior is centred on 1 and the data agree

#### [day1#lab-1-3] A Poisson model with an offset

Lab 1.3 · 25 min

Write the burst model with network length as exposure in NumPyro, run four chains, and read material and age effects as rate ratios with intervals.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D1_3_fit_poisson_model.ipynb)

- [ ] Write the model (8 min)
- [ ] Run four chains (4 min)
- [ ] Rate ratios with intervals (6 min)
- [ ] Against the generating values (3 min)
- [ ] Expected bursts next year for two districts (4 min)
- [ ] ✱ Stretch: Remove the offset and see what the model then says

### Session 4: Reading the computation

#### [day1#s4] Reading the computation

*Session 4*

- Read R-hat, bulk and tail effective sample size and divergences
- Tell an efficiency warning from a validity failure
- Judge when approximate inference is good enough for a question

Course map: Day 1 of 4, session 4 of 4

#### [day1#four-checks] Four numbers decide whether a fit can be read

*Before reading any posterior*

The labs run four chains: independent runs of the sampler from different starts.

| What can go wrong | The number | Course threshold |
| --- | --- | --- |
| the chains disagree | rank-normalised R-hat | below 1.01 |
| too few independent draws, for the centre (bulk) or the tails | bulk and tail effective sample size (ESS) | at least 400 |
| a path the leapfrog steps could not follow | divergences | zero, or explained |
| a push too weak to reach every region | E-BFMI | above 0.3 |

#### [day1#rhat-story] Four chains of one fit, and no divergences

*A supplied fit*

| Chain | Mean of α |
| --- | --- |
| 1 | -2.417 |
| 2 | -2.411 |
| 3 | -2.403 |
| 4 | -1.229 |

**1.60** R-hat of this fit

Chains 1 to 3 alone would have looked fine. That is why the default is four chains from different starts.

#### [day1#divergences] 741 divergences in 4,000 draws

*Paths that broke*

A model with a separate effect for each small district.

- A divergence is a path whose energy blew up: the step size was too large for the curvature there.
- The draws then miss that region, and every summary is biased. Deleting the 741 does not bring the region back.

> **Do not just raise the target acceptance rate.** It shrinks the step size, often leaving fewer divergences and the same bias. Lab 2.3 changes the model instead.

#### [day1#efficiency-validity] A third of the draws reached the cap

*To save time, you capped the tree depth*

- **33%** of draws hit the tree-depth cap of 4
- **1.002** R-hat
- **1,452** smallest bulk ESS

**A capped tree costs time; it does not make the draws wrong.** The chains still mixed, so this fit can be read.

#### [day1#rank-plots] Rank the draws of all chains together

*A picture of the chains*

- Rank all draws of one parameter, then plot each chain's ranks as a histogram: a rank plot.
- Chains from the same distribution: flat, similar histograms.
- A chain stuck high or low: a histogram piled at one end. This shows more clearly than in a plot of the draws over time.

```python
# file: Lab 1.4, task 4
pc = az.plot_rank(fits[name], var_names=["alpha", "tau"])
pc.savefig(f"artifacts/rank_{name}.png")
```

#### [day1#approximate-inference] Can a faster approximation replace the sampler here?

*Without a sampler*

Variational inference fits a simple distribution to the posterior instead of sampling it.

| 90% interval of β | NUTS | Variational (AutoNormal) |
| --- | --- | --- |
| Age per 10 years | 0.265 to 0.334 | 0.253 to 0.326 |
| Asbestos cement | 0.533 to 0.699 | 0.551 to 0.698 |

Five parameters and 700 counts: close enough for a rate ratio. **For 140 district effects, skewed spreads and tail decisions, sample.**

#### [day1#check-diagnostics] Which fit to send back

*Checkpoint*

**Question:** A fit reports R-hat 1.003, bulk ESS 2,100, no divergences, and 40% of draws at the maximum tree depth. Another reports no divergences and R-hat 1.21. Which do you send back?

- A. The first, because 40% of trees are capped
- B. Neither, because neither has divergences
- C. Both, because each has a warning
- D. The second, because its chains disagree

#### [day1#lab-1-4] Four fits, two untrustworthy

Lab 1.4 · 25 min

Compute the diagnostics of four supplied fits, flag the two that cannot be trusted and write the reason for each verdict.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D1_4_flag_two_untrustworthy.ipynb)

- [ ] Load the fits and read the run log (3 min)
- [ ] R-hat and effective sample sizes (6 min)
- [ ] Divergences, tree depth and energy (6 min)
- [ ] Rank plots of the two suspects (5 min)
- [ ] A verdict per fit, with its reason (5 min)
- [ ] ✱ Stretch: Fit Lab 1.3’s model with a variational approximation and compare the intervals with NUTS

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **Simulate first.** A model you can run forwards can be tested against a truth you chose, and its priors against what engineers know.
- **Diagnose before reading.** R-hat, ESS, divergences and E-BFMI, every fit, before any number leaves the notebook.
- **Small districts lean on the prior.** Five years of 2 bursts say little; tomorrow they borrow from the other districts.

#### [day1#next] Day 2: Pooling across districts

*Next*

Finish any lab you did not complete; each one starts from the supplied files. Read the run log of fit B again: tomorrow you repair it.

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

## Day 4: Bayesian decisions: expected loss and the value of information

Choose each district’s action by expected loss, rank districts without the optimiser’s curse, price the survey that would sharpen the plan, and review someone else’s analysis

#### [day4#title] Bayesian decisions: expected loss and the value of information

*SDAIA Academy · Bayesian Modelling and Decisions under Uncertainty*

Day 4: Choose each district’s action by expected loss, rank districts without the optimiser’s curse, price the survey that would sharpen the plan, and review someone else’s analysis

Data Science Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DS-401

#### [day4#agenda] Bayesian decisions: expected loss and the value of information

*Today*

- **Session 1 · Expected loss and the Bayes action**: Actions and their losses, and the Bayes action that minimises expected loss over posterior draws
- **Session 2 · Rankings and the optimiser’s curse**: The probability that a district is among the worst, and why a plan chosen on raw estimates promises more than it delivers
- **Session 3 · The value of information**: Expected value of perfect information, and of a survey by preposterior simulation, against the price of the data
- **Session 4 · Reviewing a Bayesian analysis**: A checklist for priors, computation, checking and reporting, and flaws ranked by their effect on the decision

#### [day4#review-day3] What the model choice rests on

*Review of Day 3*

**Question:** Day 4 uses the hierarchical negative binomial with the reporting term. Which piece of yesterday's evidence would most change today's plan had it gone the other way?

- A. The replicated network total matching 3,894 bursts
- B. The power-scaling of the prior on τ
- C. The dispersion check: a Poisson would make every district look more certain than it is
- D. The calibration of the colleague's model

### Session 1: Expected loss and the Bayes action

#### [day4#s1] Expected loss and the Bayes action

*Session 1*

- Write a decision table of actions, costs and consequences
- Find the Bayes action by averaging each action’s loss over posterior draws
- Show where a decision on the posterior mean differs from one on the whole posterior

Course map: Day 4 of 4, session 1 of 4

#### [day4#recall-ev] What does an action cost when the rate is uncertain?

*From rates to riyals*

> **Recap.** The expected value of an action is the average of its results, each weighted by its probability.

- Here the futures are 2,000 posterior draws, equally likely, so the weighted average is a plain mean.
- The result is a cost in riyals. Its mean over the draws is the action's expected loss: lower is better.

#### [day4#decision-table] Three actions, one loss each, computed for every posterior draw

*What each action costs*

```python
# file: Lab 4.1
loss(action) = cost_per_km * km + rate * km * 80_000 * (20 - years * reduction)
```

| Action | SAR per km | Fewer bursts | For |
| --- | --- | --- | --- |
| Wait | 0 | 0% | – |
| Repair weak joints, manage pressure | 40,000 | 30% | 10 years |
| Re-pipe the mains | 400,000 | 90% | 20 years |

Synthetic planning numbers (data/costs.json); a burst costs SAR 80,000; horizon 20 years.

10 km at 0.10 bursts per km-year, SAR million: wait 1.60, repair 1.76, re-pipe 4.16.

#### [day4#bayes-action] Which action would you fund for this district?

*A worked example*

| 10 km district, three equally likely draws | Rate 0.10 | Rate 0.20 | Rate 0.45 | Expected loss |
| --- | --- | --- | --- | --- |
| Wait | 1.60 | 3.20 | 7.20 | 4.00 |
| Repair | 1.76 | 3.12 | 6.52 | 3.80 |
| Re-pipe | 4.16 | 4.32 | 4.72 | 4.40 |

SAR million over 20 years.

> **Average the loss, then choose.** Each action wins one draw, so a vote is a tie. The action with the lowest expected loss is the Bayes action: here, repair.

#### [day4#eu-steps] The same rule for 140 districts and 2,000 draws

*Step by step*

1. **1 · Draws** 2,000 posterior rates for each of 140 districts
2. **2 · Losses** each action's loss in each draw: 3 × 2,000 × 140
3. **3 · Choose** the action with the lowest expected loss in each district

> **Result.** Wait in 87 districts, repair 38, re-pipe 15.

#### [day4#plug-in] What if you decide on the median rate alone?

*Deciding on one number per district*

Putting a single estimate into the loss is a plug-in decision. It agrees with the Bayes action except here:

| District | Kind | Sensors | Median plug-in | Bayes action | Mean / median |
| --- | --- | --- | --- | --- | --- |
| D045 | rural | yes | wait | repair | 1.05 |
| D069 | rural | no | repair | re-pipe | 1.03 |
| D091 | rural | no | wait | repair | 1.03 |

The mean plug-in agrees everywhere: these losses are straight lines in the rate. The median of a skewed posterior sits below its mean.

#### [day4#three-rules] Three rules on one posterior

*A more cautious rule*

| Rule | Districts that differ from the Bayes action | What it costs |
| --- | --- | --- |
| Lowest expected loss (Bayes action) | – | the reference |
| Lowest loss at the median rate | 3 | under-serves skewed rural districts |
| Lowest 90th percentile of loss (cautious) | 43 | SAR 11.6 million more expected loss |

> **When the loss bends.** A service target makes the loss curved in the rate; then even the mean plug-in fails, and only the whole posterior gives the Bayes action.

#### [day4#check-eu] Expected loss or loss at the estimate

*Checkpoint*

**Question:** An extra cost applies only when a district exceeds 40 bursts in a year: a fine from the regulator. Does deciding on the posterior mean rate still give the Bayes action?

- A. Yes: the mean plug-in is always the same as expected loss
- B. Not in general: the fine is not linear in the rate, so its expectation depends on the whole posterior
- C. No, but the median plug-in would
- D. No decision can be made with a threshold cost

#### [day4#lab-4-1] Replace, repair or wait

Lab 4.1 · 25 min

Compute the expected 20-year cost of replacing, repairing or waiting for every district over the supplied posterior and compare with decisions made on the posterior mean.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D4_1_compute_expected_utility.ipynb)

- [ ] Load the posterior and the costs (3 min)
- [ ] The cost of each action in each draw (7 min)
- [ ] Expected cost and the best action per district (6 min)
- [ ] Plug-in decisions against the Bayes action (6 min)
- [ ] Where the two disagree (3 min)
- [ ] ✱ Stretch: Decide on the 90th percentile of cost instead of the mean, and say who would choose that

### Session 2: Rankings and the optimiser’s curse

#### [day4#s2] Rankings and the optimiser’s curse

*Session 2*

- Compute each district’s probability of being among the worst from posterior draws
- Compare what a plan promises with what the posterior expects it to deliver
- Report avoided bursts with an interval, and who carries the remaining risk

Course map: Day 4 of 4, session 2 of 4

#### [day4#rank-every-draw] A ranking is a quantity like any other: compute it in every draw

*Ranking under uncertainty*

```python
# file: Lab 4.2
ranks = (-rate).argsort(axis=1).argsort(axis=1) + 1   # 2,000 draws × 140 districts; 1 = worst
p_top10 = (ranks <= 10).mean(axis=0)                  # probability of being among the 10 worst
```

- Each draw ranks all 140 districts, so "among the 10 worst" becomes a probability, not a yes or no.
- Over all districts these probabilities add up to 10: each draw has exactly ten places.
- The consultant's list is one ranking, with no measure of doubt.

#### [day4#p-worst] How sure are we that a district is among the 10 worst?

*The 10 worst districts*

| District | Raw rank | Median rank | P(10 worst) |
| --- | --- | --- | --- |
| D010, rural | 1 | 8 | 0.63 |
| D017, suburban | 2 | 7 | 0.75 |
| D073, rural | 3 | 26 | 0.09 |
| D027, rural | 7 | 4 | 0.80 |
| D061, rural | 10 | 6 | 0.74 |

- **8** of 140 districts above 0.5
- **0** districts above 0.9

#### [day4#two-plans] One simple rule, two beliefs about the rates

*SAR 40 million to spend*

1. Give each district the action with the largest expected net saving against waiting.
2. Rank districts by that saving per riyal invested.
3. Fund down the list, skipping what no longer fits, until SAR 40 million is spent.

- **26** districts on raw rates: 16 repairs, 10 re-pipings, SAR 39.7 million
- **44** districts on the posterior: 30 repairs, 14 re-pipings, SAR 40.0 million

#### [day4#promise-vs-delivery] What each plan promises, and what to expect of it

*Holding a plan to its word*

| Bursts avoided over 20 years | Promised | Posterior expects (90%) | True rates |
| --- | --- | --- | --- |
| Plan on raw rates | 824 | 704 (583 to 845) | 589 |
| Plan on the posterior | 721 | 721 (598 to 866) | 615 |

> **The raw plan promises 17% more than the posterior expects of it.** The interval is part of the plan.

#### [day4#optimisers-curse] The errors are random. Why is the shortfall not?

*Why the raw plan falls short*

1. **1 · Noise** short records make some raw rates too high, some too low
2. **2 · Selection** the plan picks the highest, so it picks many that are too high
3. **3 · Surprise** the chosen districts fall back to their true rates

This is the optimiser's curse: what is chosen because it looks best was partly luck.

> **The cure.** Choose on estimates that already allow for the noise. The posterior shrinks short records before the plan sees them.

#### [day4#curse-not-reporting] Correct the raw rates for under-reporting: is the curse gone?

*The same plan, corrected*

- **901** avoided bursts promised, with raw rates divided by 0.7 where there are no sensors
- **699** what the posterior expects of the same 24 districts
- **583** what the true rates give

**No.** The correction fixes the level of the rates, not their noise: the plan selects on luck as before, and now promises even more.

#### [day4#remaining-risk] Name who carries the risk the plan leaves, and where the model knows least

*What the plan does not fund*

- **Largest unfunded risks.** Large urban districts with sensors (D116, D087, D014): many bursts expected, few per kilometre. Their residents and crews carry the bursts the plan does not prevent.
- **Least known.** Rural districts without sensors, with intervals wider than their median: their rates rest on the audit prior. The memo names them.

#### [day4#check-curse] Whose promise falls short

*Checkpoint*

**Question:** Two analysts fund the 20 districts that look worst. One ranks by raw rates, the other by posterior means. Whose plan is more likely to deliver less than it promised?

- A. The posterior plan: shrinkage pulls estimates down, so it promises too little
- B. Neither: both used the same data, so both promises are fair
- C. Both equally: any plan misses its promise by chance
- D. The raw plan: it chose districts partly for luck, so it promises too much

#### [day4#lab-4-2] Which districts are worst, and what a plan promises

Lab 4.2 · 25 min

Rank districts by their probability of being among the 10 worst, build plans on raw rates and on the posterior with the same simple budget cut-off, and compare each plan’s promise with what it delivers.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D4_2_choose_districts_re.ipynb)

- [ ] Raw rates and the posterior’s ranks (5 min)
- [ ] The probability of being among the 10 worst (4 min)
- [ ] Two plans for one budget (6 min)
- [ ] What each plan promises and what it delivers (6 min)
- [ ] Who carries the remaining risk (4 min)
- [ ] ✱ Stretch: Correct the raw rates for under-reporting and check whether the curse goes away

### Session 3: The value of information

#### [day4#s3] The value of information

*Session 3*

- Compute the expected value of perfect information for a decision
- Compute the expected value of a survey by preposterior simulation
- Give a verdict on an offer of data by comparing its value with its price

Course map: Day 4 of 4, session 3 of 4

#### [day4#voi-idea] What is a survey worth before you have seen its result?

*What more data is worth*

1. **Perfect information** Decide in each draw knowing the true rate; average; subtract today's best
2. **The real survey** Simulate its result (15% error), update, decide, average
3. **Against its price** Buy where the value exceeds SAR 45,000 per district

> **No change, no value.** The value of information is the loss it is expected to save by changing the decision.

#### [day4#evpi-by-hand] What is it worth to know the true rate of the 10 km district?

*The worked example again*

| If you knew the true rate | 0.10 | 0.20 | 0.45 | Average |
| --- | --- | --- | --- | --- |
| Best action | wait | repair | re-pipe | – |
| Its loss, SAR million | 1.60 | 3.12 | 4.72 | 3.15 |

Deciding now (repair) has an expected loss of 3.80; knowing first, 3.15. The difference, 0.65, is the expected value of perfect information, EVPI.

> **An upper bound.** No survey of this district, however good, is worth more than SAR 0.65 million.

#### [day4#evpi-settles] Could the full offer be worth its price?

*A cheap first screen*

- **3.42** SAR million: the full survey's price, 76 × 45,000
- **2.38** SAR million: perfect information on all 76
- **18** districts whose EVPI exceeds the price per district

Even perfect knowledge of all 76 rates saves less than the offer costs. Only the 18 can be worth surveying.

#### [day4#evsi-steps] Simulate the survey before buying it

*A survey with 15% error*

1. **1 · Pretend** take one posterior draw as the truth
2. **2 · Survey** simulate its result: the log rate plus noise of sd 0.15
3. **3 · Update** reweight every draw by that result; choose again
4. **4 · Score** the new choice's loss under the pretended truth, against today's

The average saving over many pretended truths is the expected value of sample information, EVSI. Working it out before the data exist is preposterior simulation.

#### [day4#reweight-code] The updated posterior is the same draws with new weights

*The update step as code*

```python
# file: Lab 4.3
obs = L[outer, j] + rng.normal(0, SD, N_OUTER)           # one survey result per pretended truth
lw = -0.5 * ((obs[:, None] - L[None, :, j]) / SD) ** 2    # its log likelihood under every draw
w = np.exp(lw - lw.max(axis=1, keepdims=True))
w /= w.sum(axis=1, keepdims=True)
post_cost = w @ C[:, :, j].T                              # expected loss of each action after the survey
```

It fails when the survey is much sharper than the posterior: a few draws would carry all the weight.

#### [day4#survey-numbers] What would you answer to the survey offer?

*Value against price*

|  | Price, SAR million | Value, SAR million |
| --- | --- | --- |
| Perfect information, 76 districts | – | 2.38 |
| Full survey as offered, 76 districts | 3.42 | 1.81 |
| Targeted survey, 16 districts | 0.72 | 1.21 |

**Decline the full survey; propose 16 districts.** Two thirds of the value for a fifth of the price.

#### [day4#where-value-sits] Why is a survey worth so much in these four districts?

*Where the value sits*

| District | Kind | km | EVPI, SAR | EVSI, SAR |
| --- | --- | --- | --- | --- |
| D134 | suburban | 78 | 167,000 | 143,000 |
| D138 | rural | 3 | 135,000 | 119,000 |
| D046 | suburban | 20 | 174,000 | 101,000 |
| D060 | rural | 5 | 127,000 | 98,000 |

- D134 is long: a small change in its rate moves millions between actions.
- D138 is short, but its rate sits where the best action changes.
- **Value = how likely the result changes the action × how much is at stake.**

#### [day4#voi-budget] Does a survey keep its value when the budget is fixed?

*SAR 40 million, again*

- Lab 4.3 values each district's survey as if its action were free to change.
- Within SAR 40 million, a district that moves up must push another below the funding line.
- So the targeted survey's expected net value, SAR 0.49 million, is a ceiling to discuss, not a promise.

#### [day4#check-voi] Which district to survey

*Checkpoint*

**Question:** Two districts without sensors. X: rate very uncertain, but re-piping is best in every draw. Y: rate moderately uncertain, and repair or wait each wins in about half the draws. Where is a survey worth more?

- A. Y: the survey can change its decision; X's decision is already settled
- B. X: it is the more uncertain
- C. Both the same: a survey costs the same in each
- D. Neither: surveys only confirm a model

#### [day4#lab-4-3] The price of the leak survey

Lab 4.3 · 25 min

Price the acoustic leak survey offered for districts without sensors by its value of information and give a verdict on the offer.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D4_3_price_leak_survey.ipynb)

- [ ] The districts the survey covers (3 min)
- [ ] Perfect information, district by district (6 min)
- [ ] Simulate the survey before buying it (8 min)
- [ ] The survey’s value against its price (5 min)
- [ ] The verdict (3 min)
- [ ] ✱ Stretch: Buy the survey only where its value exceeds its price, and price that smaller offer

### Session 4: Reviewing a Bayesian analysis

#### [day4#s4] Reviewing a Bayesian analysis

*Session 4*

- Review an analysis against a checklist of priors, computation, checking and reporting
- Rank flaws by their effect on the decision
- Choose and scope a capstone brief

Course map: Day 4 of 4, session 4 of 4

#### [day4#review-checklist] Six questions, in the order of the workflow

*Reviewing a Bayesian analysis*

- **Priors.** Stated, justified, checked by prior predictive simulation?
- **Computation.** Four chains, R-hat under 1.01, ESS, divergences explained?
- **Structure.** Pooling suited to unequal groups, and defended?
- **Measurement.** Is what was recorded what happened?
- **Checking.** Predictive checks and a comparison of models?
- **Decision.** Losses, uncertainty, remaining risk, value of data?

#### [day4#finding-form] Quote the report, show the evidence, say what it changes

*How to write a finding*

- **Quote.** "All R-hat values were below 1.1, which shows convergence."
- **Evidence.** Two chains of 500 draws; the threshold is 1.01; 37 divergences were dismissed.
- **Consequence.** The fit is unproven, yet a sound fit of the same no-pooling model would rank the same districts.

#### [day4#consultant-top] The consultant's top six, raw and pooled

*The consultant's list*

| District | Kind | Sensors | Raw rate | Posterior median (90%) |
| --- | --- | --- | --- | --- |
| D010 | rural | no | 0.51 | 0.39 (0.26 to 0.60) |
| D017 | suburban | yes | 0.50 | 0.40 (0.30 to 0.54) |
| D073 | rural | yes | 0.50 | 0.25 (0.15 to 0.39) |
| D113 | rural | no | 0.42 | 0.32 (0.19 to 0.53) |
| D067 | rural | no | 0.41 | 0.38 (0.23 to 0.60) |
| D118 | rural | no | 0.40 | 0.41 (0.25 to 0.67) |

D073's short record halves its rate. D118 holds: the reporting term gives back what pooling takes.

#### [day4#rerun-claim] Rerun a claim instead of arguing with it

*When you doubt a sentence*

- **The claim.** 13 districts with no recorded burst "need no action for the foreseeable future".
- **The rerun.** All 13 are rural without sensors. In 4 of them the posterior gives more than 0.7 probability to a rate above 0.2. The Bayes action of Lab 4.1 is repair in 9 and re-pipe in 1.

A number recomputed from the report's own data ends the argument.

#### [day4#rank-flaws] Rank the flaws by what they do to the decision, not by how wrong they look

*Six flaws, one page of the director's time*

1. **Structure.** No pooling: small districts top the list on noise; 13 zero-burst districts are declared safe.
2. **Measurement.** Unrecorded bursts read as low risk in 76 districts.
3. **Decision.** A ranking of means taken as the plan: no losses, intervals, remaining risk or survey price.
4. **Computation.** Two chains, R-hat against 1.1, 37 divergences dismissed.
5. **Priors** and **checking**: Normal(0, 100) called uninformative; R² as fit.

#### [day4#capstone-brief] Every capstone brief is a choice of a few among many, under uncertainty

*Choosing your brief*

| Brief | Choose | The small groups |
| --- | --- | --- |
| Water losses | 12 of 60 metered zones for pressure valves | zones with few measured nights |
| School inspections | 30 follow-up visits among 200 schools | schools with one visit on record |
| Clinic waiting times | an extra doctor in 5 of 40 clinics | clinics with few recorded waits |

Bring today's habits: the Bayes action, probabilities of being among the worst, an honest promise, and a price on more data.

#### [day4#check-review] Writing one finding

*Checkpoint*

**Question:** Which sentence is a usable review finding?

- A. The priors are not good enough
- B. The report uses Normal(0, 100)
- C. Each district is estimated alone, so D073 (a few bursts on a short network) ranks third; pooled, its rate halves and it leaves the list
- D. The analysis should have used NumPyro

#### [day4#lab-4-4] Review an analysis, choose a brief

Lab 4.4 · 25 min

Review a consultant’s Bayesian analysis of the water authority’s bursts by checklist, rank the flaws you find by their effect on the decision, and choose your capstone brief.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ds-401/blob/main/labs/D4_4_review_supplied_analysis.ipynb)

- [ ] Read the analysis (6 min)
- [ ] The checklist, item by item (8 min)
- [ ] Rank the flaws by their effect on the decision (6 min)
- [ ] Choose your capstone brief (5 min)
- [ ] ✱ Stretch: Rerun one of the consultant’s claims and show the number changes

#### [day4#wrap-up] Four things to keep

*Day 4 · wrap-up*

- **Average the loss, then choose.** A plug-in of the mean is right only when the loss is a straight line.
- **Rank with probabilities, promise honestly.** Choosing on raw estimates selects luck; check every promise against the posterior.
- **Price information by the decision.** Data are worth buying only where they can change what you do.
- **Review by effect.** Quote, show the evidence, say what changes.

#### [day4#next] Capstone: your own model and decision memo

*Next*

Start your capstone repository on the brief you chose in Lab 4.4. Read labs/capstone/README.md for the structure and the rubric.

## Capstone: Capstone project presentations

An eight-minute presentation of the model and the decision, then seven minutes of questions: the assessor changes a prior or a cost, and a peer reviews the model

#### [capstone#title] Capstone project presentations

*SDAIA Academy · Bayesian Modelling and Decisions under Uncertainty*

Capstone: An eight-minute presentation of the model and the decision, then seven minutes of questions: the assessor changes a prior or a cost, and a peer reviews the model

Data Science Track · 4 teaching days + capstone day · 8 min talk and demo · 7 min Q&A · DS-401

#### [capstone#agenda] How the orals run

*Capstone*

- **Expectations and final prep**: the rubric, the oral's two questions, a last rehearsal
- **Orals**: a presentation, then questions with a changed prior or cost and the peer's review
- **Review and closing**: the trainer's review and the follow-up task

#### [capstone#rubric] The rubric

*How the repository is scored*

| Item | Value |
| --- | --- |
| Model and priors | 20% |
| Computation | 20% |
| Checking | 25% |
| Decision | 25% |
| Reproducibility | 10% |

> **Every claim carries a number from the run log.** R-hat, divergences, a predictive p-value, an elpd difference with its standard error, an interval on the decision.

#### [capstone#format] 8 minutes to present, 7 to defend

*Format*

- **1 · Brief and model.** The decision maker's question; the structure and the priors you would defend.
- **2 · Evidence.** Diagnostics, the check that mattered, the comparison of models.
- **3 · Decision.** The choice, its interval, the remaining risk, what more data is worth.

> **The questions.** The assessor changes one prior or one cost; you predict the effect on the decision, then rerun. Then your peer asks the question from their review of your model.

#### [capstone#what-good-looks-like] Predict in words first, then check with the model

*What a strong defence sounds like*

- **Weak.** "The results should be robust." Or: rerunning before saying anything, then describing what changed.
- **Strong.** "Doubling the value of a serious finding raises the stakes in schools with one visit; I expect three or four of them to enter the 30 visits, at the cost of large schools with known moderate rates." Then the rerun.

#### [capstone#running-order] Who presents when, and who reviews whom

*Running order*

| # | Presenter | Brief | Peer reviewer |
| --- | --- | --- | --- |
| 1 |  |  |  |
| 2 |  |  |  |
| 3 |  |  |  |
| 4 |  |  |  |
| 5 |  |  |  |
| 6 |  |  |  |
| 7 |  |  |  |
| 8 |  |  |  |

#### [capstone#final-prep] Final prep · 20 minutes

*Before the first oral*

Rehearse once; check that one cell of your notebook reruns in under two minutes with a changed prior or cost.

#### [capstone#now-presenting] Presentation

*Now presenting*

##### Questions

#### [capstone#review] What the orals showed

*Trainer review*

- **Strongest patterns.** What several participants got right.
- **Common gaps.** What most repositories would fix next.
- **One surprise.** A prediction that the rerun overturned.

#### [capstone#what-next] The follow-up task, within three weeks

*After the course*

- **Review one real uncertainty analysis** from your workplace or a public report, with the checklist of Lab 4.4.
- **Submit at most 800 words:** the findings, quoting the analysis, ranked by their effect on the decision, and a three-sentence verdict. labs/followup/README.md has the details.
- **Keep your capstone repository reproducible:** it is the evidence of the course's outcomes.

#### [capstone#thanks] Thank you

*SDAIA Academy*

Bayesian Modelling and Decisions under Uncertainty
