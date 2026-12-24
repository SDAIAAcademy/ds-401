---
course: "Bayesian Modelling and Decisions under Uncertainty"
code: "DS-401"
version: "2027.5.1"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ds-401/slides/day4.html"
---

# Bayesian Modelling and Decisions under Uncertainty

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
