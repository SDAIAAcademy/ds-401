# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "matplotlib>=3.9", "jax>=0.7", "numpyro>=0.19", "arviz>=1.0"]
# ///
# %% [markdown]
# # Lab 4.2 · Which districts are worst, and what a plan promises
#
# Day 4 · Session 2 (Rankings and the optimiser's curse) · 25 min.
#
# The consultant ranked districts by their raw burst rates and called the ranking the decision. You rank them from the posterior instead: for each district, the probability that it is among the 10 worst. Then you build two plans for the same capital budget, one on the raw rates and one on the posterior, and compare what each plan promises with what the posterior expects it to deliver. In this synthetic course you can also check both against the true rates, which real data never gives you.
#
# **AI policy.** The tutor Mirsad may explain; it writes no code for the ranking or the plans.
#
# **Reference state.** `data/posterior/rates.npz`, `data/costs.json`, `data/bursts.csv` and `data/districts.csv`; the costs of Lab 4.1 are recomputed below, so Lab 4.1 need not be finished.
#
# **Tasks**
# - [ ] 1 · Raw rates and the posterior's ranks (5')
# - [ ] 2 · The probability of being among the 10 worst (4')
# - [ ] 3 · Two plans for one budget (6')
# - [ ] 4 · What each plan promises and what it delivers (6')
# - [ ] 5 · Who carries the remaining risk (4')
# - [ ] ✱ Stretch · Correct the raw rates for under-reporting and check whether the curse goes away

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ds-401.git"
    if not Path("/content/ds-401").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ds-401"], check=True)
    os.chdir("/content/ds-401/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("yanabi.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import yanabi as U
print("mode:", U.MODE)

ACTIONS = ["wait", "repair", "replace"]
rate, ids = U.posterior_rates()
c = U.costs()
dist_tbl = U.districts().set_index("district_id").loc[ids]
km = dist_tbl["network_km"].to_numpy()
H, B = c["horizon_years"], c["cost_per_burst"]
BUDGET = c["capital_budget"]
invest = {a: c["actions"][a]["cost_per_km"] * km for a in ACTIONS}


def avoided(a, r):
    """Bursts that action a avoids over the horizon at rate r (per km-year): any shape that broadcasts with km."""
    A = c["actions"][a]
    return r * km * A["years"] * A["reduction"]


reported = U.bursts().groupby("district_id")["bursts_reported"].sum().loc[ids].to_numpy()
years = U.bursts()["year"].nunique()
print(f"{rate.shape[0]} posterior draws × {rate.shape[1]} districts; capital budget SAR {BUDGET / 1e6:.0f} million")

# %% [markdown]
# ## 1 · Raw rates and the posterior's ranks (5')
#
# The raw rate is what the consultant used: reported bursts divided by kilometre-years, each district on its own record. The posterior gives a rate in every draw, so it also gives a ranking in every draw.
#
# ✏️ **Exercise** · Return the raw rate of every district (an array of 140), and an array of shape (draws, 140) with each district's rank in each draw: 1 for the highest rate in that draw, 140 for the lowest.

# %%
def raw_and_ranks():
    # BEGIN SOLUTION
    raw = reported / (years * km)
    ranks = (-rate).argsort(axis=1).argsort(axis=1) + 1
    return raw, ranks
    # END SOLUTION


# %%
try:
    raw, ranks = raw_and_ranks()
except NotImplementedError:
    U.safety("raw_and_ranks")
    raw = reported / (years * km)
    ranks = (-rate).argsort(axis=1).argsort(axis=1) + 1
tbl = pd.DataFrame({"kind": dist_tbl["kind"], "km": km, "sensors": dist_tbl["sensors"], "reported": reported,
                    "raw": raw, "post_median": np.median(rate, axis=0), "rank_median": np.median(ranks, axis=0)}, index=ids)
print("the raw top 10, as the consultant ranked them:")
print(tbl.sort_values("raw", ascending=False).head(10).round(3).to_string())
U.check(ranks.min() == 1 and ranks.max() == 140 and (np.sort(ranks[0]) == np.arange(1, 141)).all(), "every draw ranks the 140 districts once")

# %% [markdown]
# ## 2 · The probability of being among the 10 worst (4')
#
# ✏️ **Exercise** · Return, for every district, the share of draws in which it is among the 10 highest rates, as a Series indexed by district id.

# %%
def p_worst(k=10):
    # BEGIN SOLUTION
    return pd.Series((ranks <= k).mean(axis=0), index=ids)
    # END SOLUTION


# %%
try:
    p10 = p_worst()
except NotImplementedError:
    p10 = U.reference("d4_2", "p10")
U.keep("d4_2", "p10", p10)
tbl["p_top10"] = p10
print(tbl.sort_values("p_top10", ascending=False).head(12).round(3).to_string())
print(f"\ndistricts with a probability above 0.5: {(p10 > 0.5).sum()}; above 0.9: {(p10 > 0.9).sum()}; the probabilities add up to {p10.sum():.1f}")
U.check(abs(p10.sum() - 10) < 1e-6 and p10.max() < 0.95, "ten places shared over many districts: no district is surely among the worst")

# %% [markdown]
# **Look at** D073. The consultant put it third on its raw rate (7 bursts on 2.8 km); the posterior gives it a small chance of being among the 10 worst. A list of 10 names hides how uncertain the order is; the probabilities show it.
#
# ## 3 · Two plans for one budget (6')
#
# The same simple rule for both plans. Give each district the action with the largest expected net saving against waiting (bursts avoided × SAR 80,000 − investment). Rank the districts by that saving per riyal invested, and fund down the list, skipping a district that no longer fits, until the budget runs out. The only difference is the rate each plan believes: the raw rate as if it were known, or the whole posterior.
#
# ✏️ **Exercise** · Write `plan_for(r)`, where `r` is either a vector of 140 rates or the (draws, 140) posterior, returning a dict `district_id -> action` and the investment.

# %%
def plan_for(r):
    # BEGIN SOLUTION
    r = np.atleast_2d(r)
    saving = np.stack([(avoided(a, r) * B).mean(axis=0) - invest[a] for a in ACTIONS])
    best = saving.argmax(axis=0)
    rows = [(saving[k, j] / invest[ACTIONS[k]][j], j, ACTIONS[k]) for j, k in enumerate(best) if k > 0 and saving[k, j] > 0]
    plan, spent = {}, 0.0
    for _, j, a in sorted(rows, reverse=True):
        if spent + invest[a][j] <= BUDGET:
            plan[ids[j]] = a
            spent += invest[a][j]
    return plan, spent
    # END SOLUTION


# %%
try:
    plan_raw, spent_raw = plan_for(raw)
    plan_post, spent_post = plan_for(rate)
except NotImplementedError:
    (plan_raw, spent_raw), (plan_post, spent_post) = U.reference("d4_2", "plans")
U.keep("d4_2", "plans", [[plan_raw, spent_raw], [plan_post, spent_post]])
best_all = np.stack([(avoided(a, rate) * B).mean(axis=0) - invest[a] for a in ACTIONS]).argmax(axis=0)
need = sum(invest[ACTIONS[k]][j] for j, k in enumerate(best_all))
print(f"every district's best action together would need SAR {need / 1e6:.1f} million")
for name, p, s in [("raw rates", plan_raw, spent_raw), ("posterior", plan_post, spent_post)]:
    acts = pd.Series(p).value_counts().to_dict()
    print(f"plan on the {name}: {len(p)} districts {acts}, SAR {s / 1e6:.1f} million")
U.check(spent_raw <= BUDGET and spent_post <= BUDGET and len(plan_post) > len(plan_raw),
        "both plans fit the budget; the posterior plan spreads it over more districts")

# %% [markdown]
# ## 4 · What each plan promises and what it delivers (6')
#
# A plan's **promise** is the bursts it avoids according to the rates it was built on. What it **delivers** is uncertain: apply the plan in every posterior draw. Here, and only because the data are synthetic, you can also apply it to the true rates in `data/truth.json`.
#
# ✏️ **Exercise** · Return a DataFrame with one row per plan (`raw`, `posterior`) and columns `promised`, `posterior_mean`, `low90`, `high90` and `truth`: bursts avoided over the 20 years.

# %%
true_rate = np.array([U.truth()["true_rate_per_km_year"][i] for i in ids])


def plan_total(p, r):
    """Bursts a plan avoids at rates r: one number per row of r (a vector of 140 rates is one row)."""
    r = np.atleast_2d(r)
    return sum(avoided(a, r)[:, ids.index(d)] for d, a in p.items())


def promise_and_delivery():
    # BEGIN SOLUTION
    rows = {}
    for name, p, believed in [("raw", plan_raw, raw), ("posterior", plan_post, rate)]:
        post = plan_total(p, rate)
        rows[name] = {"promised": float(plan_total(p, believed).mean()), "posterior_mean": float(post.mean()),
                      "low90": float(np.quantile(post, 0.05)), "high90": float(np.quantile(post, 0.95)),
                      "truth": float(plan_total(p, true_rate)[0])}
    return pd.DataFrame(rows).T
    # END SOLUTION


# %%
try:
    pd_tbl = promise_and_delivery()
except NotImplementedError:
    pd_tbl = U.reference("d4_2", "promise")
U.keep("d4_2", "promise", pd_tbl)
print(pd_tbl.round(0).to_string())
gap_raw = pd_tbl.loc["raw", "promised"] / pd_tbl.loc["raw", "posterior_mean"] - 1
print(f"\nthe raw plan promises {gap_raw:.0%} more than the posterior expects of it")
for name, s in [("raw", spent_raw), ("posterior", spent_post)]:
    net = pd_tbl.loc[name] * B / 1e6 - s / 1e6
    print(f"net saving of the {name} plan, SAR million: promised {net['promised']:.1f}; posterior expects {net['posterior_mean']:.1f} "
          f"(90% {net['low90']:.1f} to {net['high90']:.1f}); true rates {net['truth']:.1f}")
U.check(gap_raw > 0.1 and abs(pd_tbl.loc["posterior", "promised"] - pd_tbl.loc["posterior", "posterior_mean"]) < 1
        and pd_tbl.loc["posterior", "truth"] > pd_tbl.loc["raw", "truth"],
        "the raw plan over-promises; the posterior plan's promise is its own expectation, and it delivers more")

# %% [markdown]
# **Look at** the raw row. The districts that top a raw ranking are partly there by luck: a few bursts on a short network. Choosing them selects that luck, so the promise is too high. This is the **optimiser's curse**: whatever you choose because it looks best is, on average, worse than it looked. The posterior has already pulled the lucky districts back, so its plan promises what it expects, with an interval. Against the true rates both plans deliver less than their central figure; the posterior plan's truth still falls inside its interval. Its promise is honest only as far as the model is right, and the truth is one draw of what could have happened.
#
# ## 5 · Who carries the remaining risk (4')
#
# ✏️ **Exercise** · For the posterior plan, return two tables: the 8 unfunded districts with the most expected bursts over the horizon (who carries the remaining risk), and the 8 districts with the widest 90% interval relative to their median (where the model knows least), each with kind, sensors and whether the plan funds them.

# %%
def remaining_risk():
    # BEGIN SOLUTION
    exp_bursts = (rate * km).mean(axis=0) * H
    lo_, hi_ = np.quantile(rate, [0.05, 0.95], axis=0)
    t = pd.DataFrame({"kind": dist_tbl["kind"], "sensors": dist_tbl["sensors"], "funded": [plan_post.get(i, "no") for i in ids],
                      "expected_bursts": exp_bursts, "relative_width": (hi_ - lo_) / np.median(rate, axis=0)}, index=ids)
    unfunded = t[t["funded"] == "no"].sort_values("expected_bursts", ascending=False).head(8)
    unknown = t.sort_values("relative_width", ascending=False).head(8)
    return unfunded, unknown
    # END SOLUTION


# %%
try:
    unfunded, unknown = remaining_risk()
except NotImplementedError:
    unfunded, unknown = U.reference("d4_2", "unfunded"), U.reference("d4_2", "unknown")
U.keep("d4_2", "unfunded", unfunded)
U.keep("d4_2", "unknown", unknown)
print("unfunded, most expected bursts:\n" + unfunded.round(2).to_string())
print("\nleast known:\n" + unknown.round(2).to_string())
U.check((~unknown["sensors"]).mean() >= 0.5, "most of the least-known districts have no sensors")

# %% [markdown]
# **Look at** the two tables. The unfunded urban districts carry most of the bursts the plan leaves; their residents and the repair crews carry that risk. The least-known districts are mostly rural without sensors: the plan's choices for them rest on the audit prior, which is what Lab 4.3's survey would sharpen.
#
# ## ✱ Stretch · Is the curse only under-reporting?
#
# The raw rates of districts without sensors are too low, because they miss unrecorded bursts. Divide those raw rates by 0.7, the audit's average reporting share, build the plan again and compare its promise with the posterior's expectation and with the truth. Does correcting the reporting bias remove the curse?

# %%
def stretch():
    # BEGIN SOLUTION
    corrected = np.where(dist_tbl["sensors"].to_numpy(), raw, raw / 0.7)
    p, s = plan_for(corrected)
    print(f"corrected raw plan: {len(p)} districts, SAR {s / 1e6:.1f} million; promises {plan_total(p, corrected).mean():.0f} bursts avoided, "
          f"the posterior expects {plan_total(p, rate).mean():.0f}, the truth gives {plan_total(p, true_rate)[0]:.0f}")
    print("the promise is still too high: the curse comes from choosing on noisy estimates, not only from the reporting bias")
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %%
U.note("Checked: rankings reported as probabilities, and each plan's promise against what the posterior expects it to deliver.",
       "Found: the plan built on raw rates promises more than it can deliver; the posterior plan's promise is honest about its own uncertainty.",
       "Named: who carries the remaining risk, and where the model knows least; Lab 4.3 asks whether better data there is worth its price.")

# %% [markdown]
# ## Checkpoint
#
# 1. Why report a probability of being among the 10 worst rather than a top-10 list?
#    <details><summary>Answer</summary>The order is uncertain: no district is surely among the 10 worst, and a list hides which places are nearly a coin toss.</details>
# 2. Why does a plan built on raw rates promise too much?
#    <details><summary>Answer</summary>It picks the districts that look worst, and a district looks worst partly by luck in a short record. Selecting on that luck builds it into the promise: the optimiser's curse.</details>
# 3. Why is the plan's outcome an interval?
#    <details><summary>Answer</summary>Applied in every posterior draw, the same plan avoids a different number of bursts: the rates are uncertain, so the effect of the plan is too.</details>
#
# ## Carry forward
#
# The capstone memo reports the plan, its cost, its expected effect with an interval, the remaining risk, and whether the promise was checked against the posterior.
