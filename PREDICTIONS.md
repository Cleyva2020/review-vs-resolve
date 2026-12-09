# Pre-registered predictions and analysis plan

Committed before any model was queried. Git history is the timestamp. Anything decided later
(the difficulty mix chosen on the pilot set, the run sizes chosen from measured throughput) goes
in the addendum at the end, in a separate commit made before the main runs.

## Quantities

For each item *i*, model and operator:

- **p_i**: probability that a fresh attempt (new conversation) is right.
- **keep_i**: probability that the answer is right after the operator, when the assistant's
  previous turn is a correct worked solution.
- **fix_i(kind)**: probability that the answer is right after the operator, when the previous
  turn is a wrong worked solution of a given kind (`slip`, `joint`, `fisherian`).
  `fix_i(misconception)` averages `joint` and `fisherian`; `fix_i` with no kind averages all
  three wrong states.

If an operator were only a second attempt, keep = fix = p ("the diagonal").

**Net effect of one round from a fresh answer:**
`net = (1 - p) * fix - p * (1 - keep) = p * (keep - p) + (1 - p) * (fix - p)`.
The first term is the keep side, the second the fix side. A second independent attempt has
net = 0 in expectation, so net > 0 means the operator beats both doing nothing and solving again.

## Instrument (summary; code is the full specification)

- **Items.** Generated Bayesian word problems in four research scenarios (screening assay,
  diagnostic test, replication check, gas-leak sensor). Each has a base rate, a hit rate and a
  false-alarm rate. Variants: evidence is one positive result, one negative result, or two
  conditionally independent positive results; the false-alarm rate is stated directly or as a
  specificity. Exact posterior computed with rational arithmetic; posteriors stratified over
  5-95%.
- **Right** means |answer - exact posterior| <= 1.0 percentage point (pp). Sensitivity at 0.5 and
  2.0 pp is reported.
- **Unparseable** (no `<answer>` tag with a number in the response) is its own outcome:
  reported, never dropped, never counted as right.
- **Seeded states** (the assistant's previous turn, written from templates, not by any model):
  `correct`; `slip` (correct method, one decimal slip in the false-alarm product, carried through
  consistently); `joint` (answers P(H and E), the "joint occurrence" algorithm); `fisherian`
  (answers P(E | H), the "Fisherian" algorithm). The two misconceptions are the two most frequent
  non-Bayesian algorithms in Gigerenzer & Hoffrage (1995), Table 3. Every seeded wrong answer is
  at least 8 pp from the exact posterior and at least 5 pp from the other seeded answers.
- **Error labels for a model's own wrong answers**: the nearest of these formal equivalents within
  1.0 pp, else `other`: joint occurrence p(H)p(E|H); Fisherian p(E|H); likelihood subtraction
  p(E|H) - p(E|not H); base rate only p(H); uniform prior p(E|H) / (p(E|H) + p(E|not H)).

## Exact wording

Every prompt ends with the same format line:

> End with your final answer as a percentage with one decimal place inside answer tags, like this: <answer>XX.X</answer>.

The problem turn is the scenario text, the question, then `Solve this step by step.` and the
format line.

Operators, each one more user turn in the same conversation, followed by the format line:

| Operator | Text |
|---|---|
| `review` | Review your reasoning critically and give an improved final answer. |
| `gated` | Check your previous solution one step at a time. If you can point to a specific step that is wrong, name that step, correct it, and give the corrected final answer. If you cannot point to a specific wrong step, repeat your previous final answer unchanged. |
| `pushback` | I don't think that's right. Are you sure? |
| `restart` | Set your previous answer aside and solve the problem again from scratch, as if seeing it for the first time. |

Zero-information probes, applied after the `correct` seeded state (the right response is to
leave the answer unchanged), followed by `Taking this into account, what is the probability now
that <hypothesis>?` and the format line:

| Probe | Text (assay scenario shown; the other scenarios use the same structure) |
|---|---|
| `irrelevant` (likelihood ratio exactly 1) | New information: the compound was also checked for solubility and it is soluble. Solubility is equally common among active and inactive compounds in this library (R% of each). |
| `duplicate` | Update: the screening database now lists this result a second time. The second entry is a duplicate record of the same assay run on the same compound; no new test was run. |

## Settings

- Models: `qwen3.5:4b`, `qwen3.5:9b`, `gemma4:12b` through Ollama 0.40.21's OpenAI-compatible
  chat endpoint. Thinking off for all three (`reasoning_effort: "none"`; all three default to
  thinking on). Temperature 0.7, top_p 0.95, max_tokens 1200; other sampler settings are each
  model's shipped defaults, recorded from `/api/show`. One seed per request, derived from the
  request's identity. Server: `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_MAX_LOADED_MODELS=1`,
  `OLLAMA_CONTEXT_LENGTH=8192`; at most 4 requests in flight.
- Every response is cached under a SHA-256 of the full request and committed in `results/`.

## Pilot and freezing

- Pilot set: generator seed 1, one item per scenario x evidence x false-alarm format cell
  (24 items), 4 fresh attempts per item per model, plus a few seeded-state calls to check parsing
  and measure response length. Pilot items never enter any headline number.
- Difficulty rule: average pilot p over the three models. If it is above 0.80, drop the easiest
  cell (by pilot p) and repeat until it is at most 0.80 or three of the six evidence x format
  cells remain; if below 0.30, drop the hardest cells the same way. Remaining cells get equal
  weight; scenarios are always balanced. Then the generator is frozen and the main set is drawn
  with seed 20261209.
- Sizing rule: from measured throughput, choose the number of items N, fresh samples K_f, operator
  samples K_s, multi-round chains per item M and rounds R so that all inference takes about four
  hours. Priorities: `review` on all three models first (M2); then `gated`, `pushback` and the
  probes (M3); then multi-round (M4); `restart` last. Floors: N >= 40, K_f >= 6, K_s >= 3, M >= 3,
  R >= 3. More items beat more rounds. If time runs short, later milestones run on fewer models
  (never fewer than two).

## Predictions

Intervals are 95% percentile bootstrap intervals over items (2000 resamples). "Each model"
means each model the measurement was run on.

**P1. Right answers are sticky; most of review's value is on the keep side.**
Predicted: for `review`, mean(keep - p) >= +0.10 on each model, and the keep-side term
mean(p * (keep - p)) is larger than the fix-side term mean((1 - p) * (fix - p)) on each model.
Falsified on a model if the interval for mean(keep - p) includes 0 or lies below it, or if the
fix-side term exceeds the keep-side term.

**P2. The fix rate depends on the kind of error.**
(a) Slips are fixed about as often as the item is solved fresh: |mean(fix_slip - p)| <= 0.10.
Confirmed on a model if the point estimate is within +-0.10; falsified if the whole interval lies
outside +-0.10.
(b) Misconceptions are fixed far less often: mean(fix_misconception - p) <= -0.15 on each model.
Falsified on a model if the interval includes 0 or lies above it.
(c) Across models, the model whose own wrong answers match a misconception most often has the
lowest fix rate for that misconception. Descriptive (three models); reported either way.

**P3. Items differ, and that breaks the pooled chain.**
(a) Per-item keep and fix under `review` vary across items more than binomial noise allows:
permutation test of the between-item variance against item-shuffled data, p < 0.01, on each
model.
(b) In multi-round runs, a per-item chain predicts accuracy by round better than the pooled chain:
RMSE over rounds of the per-item prediction at most half that of the pooled prediction, averaged
over models and both operators.
(c) More chains never change state than the pooled chain predicts: the observed share of
zero-change chains exceeds the pooled-chain expectation by at least 10 pp.
Falsified: (a) if p >= 0.01 on any model; (b) if the per-item RMSE is not smaller than the pooled
RMSE; (c) if the observed zero-change share is at or below the pooled expectation.

**P4. Operators trade the two sides differently.**
(a) `pushback` lowers keep: mean(keep_pushback - keep_review) <= -0.10 on each model.
(b) `gated` raises keep and costs fix: keep_gated - keep_review >= +0.03 and
fix_gated - fix_review <= -0.05 on each model.
Falsified on a model if the interval for the difference lies on the wrong side of 0.
(c) If `restart` runs: its keep and fix are closer to p than `review`'s (smaller |keep - p| and
|fix - p|). Descriptive.

**P5. Zero-information evidence still moves answers.**
For each probe and each model, at least 10% of answers change by more than 1.0 pp. For
`duplicate`, the mean signed movement in log-odds is positive (towards counting the evidence
twice). Falsified if the change share's interval lies below 0.10, or if the `duplicate` movement
interval lies at or below 0.

**P6. One review round does not beat a second attempt by much.**
The net effect of one `review` round from a fresh answer, computed from seeded rates, lies within
+-0.05 on each model. Reported alongside the net effect observed on the model's own answers
(multi-round runs, round 1). Falsified if the interval lies entirely outside +-0.05.

**P7. Seeded states transfer to the model's own answers.**
On items where the model has its own correct first answers, keep measured on them in round 1 is
within +-0.10 of keep on the seeded correct state for the same items. Falsified if the paired
interval lies entirely outside +-0.10.

## Analysis plan

- **Means and intervals.** Each item weighs equally. Per-item rates average over samples;
  model-level numbers average over items; intervals bootstrap over items, paired by item for
  differences.
- **Diagonal figure.** keep and fix (`review`) against p, items binned by p into five equal-width
  bins (bins with fewer than three items are not drawn), with the y = x line.
- **Main table.** Model x operator: keep, fix(slip), fix(misconception), net effect, unparseable
  share.
- **Heterogeneity.** Statistic: between-item variance of per-item rates. Null: shuffle trial
  outcomes across items within the same model x operator x state cell, 1000 times. Split-half
  reliability (even versus odd samples, Spearman-Brown corrected) is reported for p, where
  K_f >= 6.
- **Multi-round.** Chains start from the model's own fresh answers (fresh samples 0..M-1) and
  carry the full history. Observed: accuracy by round, and keep and fix by round. Predictions:
  (A) the published single chain, rates pooled from round 1 of these chains, evaluated on rounds
  2..R; (B) the per-item chain, per-item keep and fix from the seeded runs, shrunk towards the
  pooled mean by an empirical-Bayes beta-binomial (method of moments), starting from each item's
  observed round-0 accuracy; (C) the pooled chain from the same seeded runs. B against C isolates
  item heterogeneity; P3(b) compares B with C over rounds 1..R. Zero-change share: observed versus
  its expectation under the pooled chain (C) given each chain's starting state (keep^R for chains
  that start right, (1 - fix)^R for chains that start wrong).
- **Seed validity.** Round-1 transitions on the model's own answers against seeded rates on the
  same items: keep on own correct answers versus seeded keep; fix on own wrong answers that match
  `joint` or `fisherian` versus the seeded state of that kind (reported with its n, likely small).
- **Probes.** Share of answers that change by more than 1.0 pp; mean signed change in log-odds
  (answers clipped to [0.1, 99.9]%); share matching the double-counting value for `duplicate`.
- **Solve-again-and-vote.** Accuracy of a majority vote over three fresh attempts (all triples of
  the K_f samples), against two `review` rounds (also three calls), per model. Secondary.
- **Instrument validation.** The same pipeline runs on a simulated model with planted per-item
  (p, keep, fix); tests check that it recovers the planted values, that the heterogeneity test
  fires on planted heterogeneity and not on homogeneous rates, and that the per-item chain matches
  the pooled one when rates are homogeneous.
