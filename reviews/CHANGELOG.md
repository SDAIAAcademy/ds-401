# Changes

## 2027.5.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Specialists". Who the course is for has not changed.

## 2027.5.0 (2026-12-22)

Source: SDAIA's official texts, read on 22 December 2026. No outcome, figure, data file, checkpoint key or practice question changed.

- Corrected: "internal" is not a level of the national Data Classification Policy, whose four levels are Top Secret, Secret, Restricted and Public. For the burst counts per district, the day 1 slide `prework-classification` and the model answer to pre-work task B1 now propose Restricted, or Public if the data owner finds that disclosure has no impact.
- Completed: the model answer to B1 now names a level for all four files, as the task asks: the tickets are Restricted, the capital plan is Restricted (proposed) until the board decides, and the course's synthetic files are Public.

## 2027.4.0 (2026-12-20)

The course now promises only what it holds.

- Assessment: the supervised check is no longer promised, because the course holds no items for it. Its 20% is shared between the other two parts: the capstone counts for 75% and the oral with the peer-model review for 25%. Passing is 70% overall and at least 60% on the capstone rubric; the second 60%, on the check, goes with it. Changed in the README, the labs' README, the tutor instruction, the capstone brief and the notes of `rubric` (capstone day) and of one checkpoint on day 1.
- Pre-work: the notebook stays. The entry quiz it announced did not exist and is no longer promised; Day 1 starts from the answers to task B1, and the notebook no longer mentions an "entry session" with the data protection officer.
- AI policy: the first model of each day is still written without AI.
- No slide id, checkpoint key, outcome, practice question, data file or lab code changed.

## 2027.3.1 (2026-12-20)

Corrections after an audit of the figures and statements against full runs of the labs. No topic, dataset, lab result, checkpoint key or practice-bank key changed.

- Fixed: `pooled-result` shows the full run of Lab 1.3, and its notes say that four of the five generating values fall inside the 90% intervals (they said three).
- Fixed: the notes of `lab-1-1` give the full run's coverage, 78% (they gave the quick run's 85%); the notes of `four-checks` name the Stan page that holds the E-BFMI threshold.
- Fixed: the notes of `bias-removed` say that the five rural districts with sensors rise by about 16%; the notes of `rural-bias-table` count the suburban and urban districts without sensors; the notes of `check-ppc` give the right reason why yearly network totals are a weak check.
- Fixed: the notes of `tau-interval`, `three-priors`, `survey-numbers`, `where-value-sits` and `voi-budget` name the quick run where they did not, and give the full-mode values.
- Fixed: Lab 1.3 says 500 and 500 draws in quick mode; Lab 3.2 names the hierarchical Poisson model as the one that D017's 2023 influences; Lab 4.4's example finding says 3 to 12 bursts, and its stretch no longer calls 0.2 the rate at which repair starts to pay (that is about 0.17).
- Fixed: the capstone brief on clinics says 22 to 157 patients each; `q-why-not-r2` says that more parameters usually, not always, raise R².

## 2027.3.0 (2026-12-20)

Pacing pass: each term is introduced where the course first needs it, and slides reveal their points in the order the trainer speaks them. No topic, dataset, measured number, lab, checkpoint key or practice-bank key changed.

- Added: day 1 opens with a map of the course (`course-map`), and `recap-glm` now gives one line on each idea the course assumes (exposure, the Poisson, offset, likelihood, maximum likelihood). Recap lines for clustered standard errors (`recall-clustered`), the negative binomial (`negbin`) and the expected value (`recall-ev`).
- Changed: a slide that asks the room to predict no longer shows the answer first: its heading is a question or names the topic, and the finding is the last reveal. Kickers name ideas, not lab tasks, and the trainer notes follow the presses.
- Changed: each method is named after the problem it solves (for example the prior predictive check, shrinkage, the funnel, PSIS-LOO, simulation-based calibration, the optimiser's curse, EVPI and EVSI).
- Moved: `sbc-result` now follows Lab 3.3, because it shows the coding error the lab asks participants to find; `one-run-proves-little` and `recovery-vs-sbc` no longer name it.
- Changed: the day 1 slides on the supplied fits no longer name the fit, so Lab 1.4's verdicts stay open.
- Changed: `p-worst` lists its districts by raw rank; the net-saving figures of `promise-vs-delivery` are in the trainer notes.
- Fixed: README outcome LO5 now matches the manifest; `defend-pooling` gives the typical rural shrinkage as more than half, as `shrinkage-by-kind` shows.
- Fixed: `draws-not-formulas` says next year's expected bursts, which is what its code computes; `sbc-result` says that its p-values test all ten bins and not the outer share; `reported-not-happened` says 29% (it said 30%); `loo-idea` and `one-run-proves-little` no longer overstate their first point; `hierarchy-code` says how `eta` relates to the previous slide's η_j.

## 2027.2.0 (2026-12-14)

Source: the 2027 track alignment of the Data Science path (concept ownership, pace and exam-style practice).

- Re-titled: day 4 is now "Bayesian decisions: expected loss and the value of information"; session 1 "Expected loss and the Bayes action", session 3 "The value of information".
- Re-aimed: day 4 session 2, from "Choosing under a budget" to "Rankings and the optimiser's curse". Removed `budget-bind`, `the-plan` and `check-budget`; added `rank-every-draw`, `p-worst`, `two-plans`, `promise-vs-delivery`, `optimisers-curse`, `curse-not-reporting` and `check-curse`. Lab 4.2 rewritten: probability of being among the 10 worst, plans on raw rates and on the posterior with one greedy budget cut-off, promise against delivery; the dynamic-programming stretch replaced by a reporting-bias stretch.
- Added on day 4: `recall-ev` (one slide recalling expected value from DS-201), `bayes-action`, `three-rules`, `evpi-by-hand`, `evpi-settles`, `evsi-steps`, `reweight-code`, `where-value-sits`, `voi-budget`, `finding-form`, `rerun-claim`, `capstone-brief`.
- Day 2 session 1 now builds partial pooling from first principles: `recap-random-intercepts` replaced by `recall-clustered` (DS-301's clustered standard errors); added `population`, `shrinkage-factor` and `share-between`.
- Added on day 3: `ppc-pvalue`, `statistics-for-decision`, `elpd-meaning`, `psis-how`, `when-k-high`, `recovery-vs-sbc`, `rank-shapes`, `prior-vs-likelihood`, `sensitivity-in-memo`.
- Notes: neighbouring courses are cited by course and topic, not by day or session (`recap-glm`, `recall-clustered`, `ppc-idea`, `recall-ev`).
- Questions: 20 exam-style practice items added (two of them "Choose TWO"); `q-budget-increment` replaced by `q-curse-cause`; `q-plan-interval` now points to `promise-vs-delivery`; options of 14 earlier items reworded so that the key is no longer the longest option.
- Changed: the case organisation is described rather than named (a water authority with 140 districts); the lab helper module is now `labs/water.py` and the tutor has no name.
- Review: LO5, the description, the capstone brief and rubric, Lab 4.1 and two items now say "the Bayes action" and "expected loss" instead of "expected utility", matching day 4 (Lab 4.1's file name is unchanged); `q-hmc-gradient-why` rewritten so that it no longer repeats `q-hmc-gradient` (it now asks why HMC accepts or rejects each path's end point).
- Review: slides that quote run-dependent counts (Lab 2.3's divergences, Lab 3.2's districts above k = 0.7) now name the run mode and give the full-mode values; the answer key gains a table of what participants see in full mode.
