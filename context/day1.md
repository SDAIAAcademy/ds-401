---
course: "Bayesian Modelling and Decisions under Uncertainty"
code: "DS-401"
version: "2027.5.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-401/slides/day1.html"
---

# Bayesian Modelling and Decisions under Uncertainty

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
