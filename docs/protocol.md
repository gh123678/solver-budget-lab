# A test of priority across two problem families

[Project](../README.md) · [Original study](experiment.md)

This is a local analysis plan written before running the new comparison. It is
not an external preregistration. The earlier scheduling experiment motivated the
question and informed the choice of budget.

## Decision

If every task already has a candidate, should we spend the next five trials
on the weakest tasks in the current pass? The primary test compares **layered
against round robin at 15 trials on 0/1 knapsack**. Each seed gives the two
policies identical inputs, task order, candidate order and evaluation budget.
Report the mean paired difference in held-out quality in percentage points,
win/tie/loss counts and a percentile interval. Favor layered here only if the
mean gain exceeds 0.5 points and the lower end of the 95% interval is positive.
If either check fails, keep the fixed queue as the simple baseline.

## Locked comparison

- Use seeds 1000 through 1199 inclusive. Run the identical comparison on
  scheduling as a secondary check. Development and test streams differ. Freeze
  every decision for a seed before constructing any test cases for that seed.
- Each family uses 10 shuffled task profiles, four development instances and six
  test instances per task. Knapsack profiles vary size and item presentation.
  Use mixed, increasing density, decreasing density, heavy-first and correlated
  value/weight profiles twice each. Every item fits on its own.
- For knapsack, try input-order packing, density packing with a single-item
  fallback, then density packing with each possible first item. Rank development
  solutions by value divided by a floored fractional upper bound. Evaluate on
  test cases using exact dynamic programming. The scheduling benchmark retains
  its original methods, bound and exact reference.
- Reject a candidate if any development case fails. Retain earlier winners on
  ties. Missing solutions and failed test cases score zero. Average the ratio to
  optimum within task, then across tasks, then across seeds. Use achieved over
  optimal value for maximization and optimal over achieved cost for minimization.
- Show trial budgets 5, 10, 12, 15, 20, 25 and 30. Include serial, round robin,
  adaptive and layered. Report coverage and quality on covered tasks separately.
  Reuse deterministic evaluations only for the fixed-trial experiment.
- Use 4,000 paired bootstrap resamples of whole seeds with replacement, keeping
  all tasks from a seed together. Report sorted draws at zero-based indices 100
  and 3899. Use RNG seed 701 plus the budget. Differences within 1e-12 on the
  ratio scale count as ties. Secondary intervals are descriptive and pointwise.
- Safety checks include small exhaustive references, equality at common full
  passes and agreement with the archived scheduling results. Report losses too.

## Exploratory questions

Can a policy estimate the next gain from development history? Fit one recovery
fraction for each retry stage using **only scheduling development seeds 0–19**.
Divide the total improvement in retained development quality at that stage by
the sum of gaps to one immediately before the stage. After one pass, select the
task whose current gap times the corresponding fraction is greatest. Break
ties by fewer attempts, then queue position. Apply the same weights to both
families. Count the 600 historical trials separately. This exploratory policy
does not enter the primary decision.

Record uncached elapsed time in a separate experiment. Fixed attempts measure
allocation, not equivalent compute. Clock measurements vary with hardware and
load. Do not turn them into a claim about model fees or competitions.
