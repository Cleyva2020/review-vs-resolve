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

## Addendum: pilot results and run plan

Written after the pilot and before any model saw the main item set. The sections above are
unchanged. Where this addendum departs from them, it takes precedence, and the reason is given.
Pilot transcripts are in `results/pilot/`, and no pilot item counts toward any other number.

### What the pilot showed

- **Under the registered protocol, replies were too long.** On its first 32 pilot attempts,
  `qwen3.5:4b` averaged 1019 completion tokens per reply. Six of the 32 (19%) reached the
  1200-token limit before giving an answer. Each request took about 11 s with 4 in flight. This
  run was stopped; its replies are in `results/pilot/verbose/`.
- **One system message fixes this** (change 1 below). With it, replies averaged 356 completion
  tokens for `qwen3.5:4b`, 440 for `qwen3.5:9b` and 480 for `gemma4:12b`. None of the 96 pilot
  calls (32 per model) was truncated or unparseable.
- **Throughput.** With 4 requests in flight, a request took about 7 s on `qwen3.5:4b`, 12 s on
  `qwen3.5:9b` and 15 s on `gemma4:12b`. At those rates the registered floors cost roughly:
  - all milestones on one model (N = 40): 5 hours on `qwen3.5:4b`, 11 hours on `gemma4:12b`;
  - `review` alone on all three models: 7 hours.
- **Headroom.** Fresh-attempt accuracy p on the 24 pilot items (one attempt each) was 0.875 for
  `qwen3.5:4b`, 1.000 for `qwen3.5:9b` and 0.958 for `gemma4:12b`. Each model also had eight
  seeded `review` calls:
  - `qwen3.5:4b` kept both correct answers and corrected all four misconceptions, but repeated
    both slipped answers.
  - `qwen3.5:9b` and `gemma4:12b` each ended right in all eight.

### Changes to the protocol

1. **System message.** Every conversation now starts with the same system message, whether it
   is a fresh attempt, a seeded state, a probe or a multi-round chain: "Be concise: show only
   the calculation steps needed to reach the answer, in plain text without LaTeX." The wording
   of problems, operators and probes is unchanged. A side effect is that the models' own replies
   now look more like the seeded worked solutions in length and form.
2. **Pilot size.** Each pilot item got one fresh attempt per model instead of four, plus eight
   seeded `review` calls per model.
3. **Tie-break in the difficulty rule.** When cells tie on pilot p, the one listed first in
   `CELLS` is dropped first. The order is pos-rate, pos-spec, neg-rate, neg-spec, two-rate,
   two-spec.
4. **Net-effect split.** The keep side p(keep - p) and the fix side (1 - p)(fix - p) now
   estimate p^2 without bias, as s(s - 1) / (K_f (K_f - 1)) for s right answers out of K_f fresh
   samples. The squared sample mean overstates p^2 by p(1 - p)/K_f; at K_f = 2 that moves up to
   0.12 from one side to the other. The net effect is linear in each rate and does not change.
5. **Models.** `qwen3.5:9b` is dropped. With the system message it solved all 24 pilot items and
   ended right in all eight seeded calls, so the instrument has no headroom for it.
   `gemma4:12b` remains as the second model. It comes from another model family and has slightly
   more headroom, although it is also close to the ceiling. Two models is the minimum the plan
   allows.

### Difficulty

Pilot p per evidence x format cell (one fresh attempt per item, four items per cell):

| Cell | qwen3.5:4b | qwen3.5:9b | gemma4:12b | Mean |
|---|---|---|---|---|
| pos-rate | 4/4 | 4/4 | 4/4 | 1.000 |
| pos-spec | 3/4 | 4/4 | 4/4 | 0.917 |
| neg-rate | 3/4 | 4/4 | 4/4 | 0.917 |
| neg-spec | 3/4 | 4/4 | 4/4 | 0.917 |
| two-rate | 4/4 | 4/4 | 4/4 | 1.000 |
| two-spec | 4/4 | 4/4 | 3/4 | 0.917 |

Mean pilot p starts at 0.944, so the rule drops cells in this order:

- pos-rate (1.000);
- two-rate (1.000);
- pos-spec (0.917; the first of four tied cells).

That leaves three cells: **neg-rate, neg-spec and two-spec**. The rule stops at three cells
while mean p (0.917) is still above 0.80, so the instrument stays easy for the larger model.

The frozen generator draws the main set with seed 20261209: N = 40 items in `results/items.json`,
10 per scenario, with 16 neg-rate, 12 neg-spec and 12 two-spec. (Forty items do not divide evenly
over the 12 scenario x cell combinations; the four extra items fall in neg-rate.)

Posteriors range from 13.7% to 83.5% (median 25.7%), which is narrower than the generator's
5-95%:

- One negative result can only lower P(H), and the base rates are at most 50%.
- Below about 16%, the separation rules reject items whose misconception answers would fall
  too close to the truth.

### Run plan

The registered floors were chosen before throughput was measured, and at the measured rates they
do not fit in about four hours. The sizes below replace them. The order keeps the registered
priority: `review` on both models first, then the other operators and the probes, then
multi-round runs. Each step finishes before the next one starts.

| Step | Model | What | Samples | Requests |
|---|---|---|---|---|
| 1 | qwen3.5:4b | fresh attempts; `review` on the four seeded states | K_f = 6; K_s = 2 | 560 |
| 2 | gemma4:12b | fresh attempts; `review` on the four seeded states | K_f = 2; K_s = 1 | 240 |
| 3 | qwen3.5:4b | `gated` and `pushback` on the four seeded states; both probes | K_s = 2, 1, 1 | 560 |
| 4 | qwen3.5:4b | multi-round `review` from fresh samples 0 and 1 | M = 2, R = 2 | 160 |

The estimated time is about 3.6 hours, or 4.1 hours including the pilot.

Cut from the registered design: `restart`, multi-round `gated`, everything after step 2 on
`gemma4:12b`, and `qwen3.5:9b`. If step 4 runs short of time, round 1 is completed first,
because round 1 alone is enough for P7 and for the net effect on the model's own answers.

### What this plan can no longer test (stated before the runs)

- **P1** on a model whose main-set p is above 0.90. There, mean(keep - p) >= +0.10 is
  arithmetically impossible, so the verdict is reported as "untestable (ceiling)", not as
  refuted.
- **P2(c)** compares two models, not three.
- **P3(a)** on `gemma4:12b` uses fix only. With one sample per item, keep has no within-item
  replication. Fix still has three wrong states per item, one sample each, shuffled within
  state.
- **P3(b) and P3(c)** rest on one model, one operator (`review`) and R = 2. The pooled chain (A)
  is scored on round 2 alone.
- **P4(a), P4(b), P5 and P7** rest on `qwen3.5:4b` alone, and **P4(c)** is not tested.
- **Split-half reliability of p and the vote baseline** are reported for `qwen3.5:4b` only.
  With K_f = 2, `gemma4:12b` has no triples to vote over.

## Addendum 2: one more step if time allows

Written while step 2 was running, before any of its replies had been read. Step 1 took 49
minutes, not the estimated 65.

**Rule.** If steps 1 to 4 finish before 16:30 local time, step 5 runs:

| Step | Model | What | Samples | Requests |
|---|---|---|---|---|
| 5 | gemma4:12b | a second `review` sample on the four seeded states | K_s = 2 (adds sample 1) | 160 |

**Why.** Step 5 brings the second model's `review` measurement closer to the registered floor.
It also makes the P3(a) keep test possible on that model.

**Expected cost.** About 40 minutes, for a total of about 4.2 hours of inference including the
pilot.

If step 5 does not start, everything reported for `gemma4:12b` uses K_s = 1, as planned in the
first addendum.

## Addendum 3: the stopped run, new server settings and the remaining order

This addendum was written after the step-1 results had been analysed, and before any request of
steps 3 and 4 was sent.

**What happened.** During step 2, the model server's memory use grew to about 38 GB, and the
machine ran out of memory. Memory grows with the number of parallel requests times the context
window, which here was 4 × 8192 tokens, and the `gemma4:12b` runner also loaded a draft model
for speculative decoding. The run was stopped part-way.

**State of the data.**
- Step 1 (`qwen3.5:4b`) is complete: 240 fresh attempts and 320 `review` replies.
- Step 2 (`gemma4:12b`) stopped at 175 of 240 requests: all 80 fresh attempts, and 95 of the 160
  `review` replies. Those replies cover all four seeded turns on 23 problems, and three of them
  on one more.
- `gemma4:12b` will not be run again, because its weights alone exceed the memory now available.
  It is reported as a partial second model.
- Step 5 is cancelled.

**Server settings for the remaining runs.**
- One request at a time: `OLLAMA_NUM_PARALLEL=1`, with the client sending one request at a time.
  Two at a time may be used only if the measured size of the loaded model stays under 6 GB.
- The context window is 4096 tokens, and the model is unloaded two minutes after the last
  request.
- The longest remaining conversation is a round-2 chain. From the recorded token counts it is
  at most 3198 tokens: a prompt of at most 172 tokens, a fresh reply of at most 546, two replies
  of at most 1200, and two operator turns. So every request fits in the window in full.
- The request bodies are unchanged, so the protocol is unchanged.

**Order.** Step 4 (multi-round `review` from the model's own answers) now runs before step 3.
- The registered priority put the other operators first. The reason for the change is in the
  step-1 data: most of the model's own wrong answers are errors in setting up the likelihoods
  (a descriptive label, `scoring.setup_error`), and the template turns write those
  likelihoods out correctly.
- Whether the template rates carry over to the model's own answers (P7, and the net effect on
  its own answers) therefore decides how the main result reads.
- No measurement depends on the order.
- Within step 3 the order is:
  1. `pushback` (K_s = 1);
  2. the two probes (K_s = 1);
  3. `gated`, with sample 0 for every problem before sample 1, so that if time runs out
     `gated` is cut to K_s = 1 rather than to fewer problems.

**What can no longer be tested,** in addition to the list in the first addendum:
- Every `gemma4:12b` number except p rests on 23 problems with one reply per seeded turn. p uses
  all 40 problems, with two attempts each.
- On those 23 problems `gemma4:12b` was right on every fresh attempt. So its keep - p cannot be
  positive, and its net effect reduces to keep - 1.
- P2(c) compares a full model with a partial one.

## Addendum 4: the second batch

Written on 2026-12-10, after the first batch had been analysed and before any request of the
second batch was sent. Everything above this addendum is unchanged.

**Question.** In the first batch, `review` fixed 8 of the 17 wrong first answers of
`qwen3.5:4b`, while new attempts at the same problems were right 0.74 of the time (exact
p = 0.050). That comparison was chosen after the results, and most of the gap came from
problems with one wording. The second batch asks whether the gap holds on new problems, with
the same protocol and this one comparison registered in advance. It adds no model, operator,
template, probe, round, figure or analysis beyond what is listed here. Whatever its result,
nothing is run after the second batch.

**Problems.** `run items --seed 20261210 --n 120 --cells neg-rate neg-spec two-spec`: the same
frozen generator and the same three difficulty cells as the first batch, with 10 problems per
setting and cell. A problem is dropped if it has the same setting, evidence, format, base rate,
hit rate and false-alarm rate as a pilot problem, a first-batch problem or an earlier problem
of the second batch (`--exclude`, `make items`). 10 of the 120 were dropped: 4 repeat a
first-batch problem, 6 repeat an earlier problem of the second batch, and none repeats a pilot
problem. The other 110 are in `results/batch2/items.json`; 20 of them use the "correctly passes
over" wording (the assay setting, with the false-alarm rate stated as a specificity).

**Requests.** `qwen3.5:4b` only. Per problem: 6 fresh attempts (K_f = 6) and one `review`
round after fresh attempts 0 and 1 (M = 2, R = 1). That is 8 requests per problem and 880 in
all: 660 fresh attempts and 220 `review` replies. In the first batch 17 of 80 first answers
were wrong, so about 47 wrong first answers are expected.
- Wording, sampling settings, scoring and tolerance are unchanged.
- So are the server settings of addendum 3: one request at a time, a 4096-token context, one
  model loaded. The longest conversation is a round-1 chain, which in the first batch was at
  most 1878 tokens.
- Before any request is sent, the server version and the model's metadata are checked against
  `results/models.json` (Ollama 0.40.21). If either differs, nothing is sent.

**Order, time limit and stop rule.**
- The batch is sent in three parts: the first 48 problems, the first 96, then all 110. Each
  part sends its fresh attempts and then its `review` rounds (`make send-second-batch`).
- Sending stops four hours after the first request, whatever is left. In the first batch,
  round-1 `review` replies took 10.5 s each at one request in flight, and fresh attempts are
  about as long, so the run is expected to take about 2.5 hours.
- A memory guard stops the run if free memory falls under 30%. A stopped run may resume from
  the cache only within the same four hours.
- A problem counts only if all 8 of its replies exist. Any other problem is left out of every
  analysis.
- The analysis code for this addendum is committed before the second batch is complete, and no
  reply of the second batch is scored before that commit.

**P8 (registered). Review fixes the model's own wrong answers less often than a new attempt.**
On problems where the model's own first answer is wrong, a `review` round ends right less often
than a new attempt at the same problem.
- Test: `analysis.exact_stratified_test` with the problem as stratum, on the second batch alone.
  The focus outcomes are the round-1 `review` replies after a wrong first answer. They are
  compared with fresh attempts 2 to 5 of the same problem, as `exact_tests()["own_fix_vs_new"]`
  in `summary.py` computes.
- Confirmed if the `review` outcomes are below their expectation and the two-sided p < 0.05.
  Refuted if they are at or above their expectation. Inconclusive otherwise.

**Reported beside P8, with no verdict.**
- Own fix minus new attempts, each problem counted once per wrong first answer, with its 95%
  bootstrap interval over problems.
- The same test on both batches pooled. It is labelled descriptive, because the first batch
  suggested the hypothesis.
- The split by wording: the problems worded "correctly passes over" against the rest.
- The other rows the same function gives, for the second batch and for both batches pooled:
  own keep against new attempts, and all own answers after one round against new attempts.

**How each outcome will be read.**
- Confirmed: review fixes the model's own errors less often than solving the problem again.
- Otherwise: review was no better than solving again, and the interval on the difference says
  how large a gap is still possible. If the `review` outcomes are above their expectation with
  p < 0.05, that is reported as review fixing them more often.

**What the second batch cannot test.** It has no template turns, so own fix against template
wrong turns is not repeated. Like the first batch's chains, it rests on one model, one operator
and one round.

**Note, 2026-12-10 00:53, before the rest of the second batch was sent.** The run was stopped
after 21 replies, when the loaded model's size passed the 6 GB limit: 4.3 GB after the first
request and 6.1 GB after 21, while free memory stayed above 70%. As in the first batch, the
runner's prefix cache keeps every conversation. The 21 replies are kept. From here, each problem
is sent whole, in file order (its 6 fresh attempts, then its 2 `review` rounds), and the model is
unloaded after each problem; the three parts above no longer apply. Unchanged: the request
bodies, the four-hour limit counted from the first request (sending stops at 04:41), and the
rule that a problem counts only if all 8 of its replies exist.

## Addendum 5: larger models (part 1, before the pilot)

Written on 2026-12-10, after the second batch had been analysed and before any request of this
test was sent. Everything above this addendum is unchanged.

**Why there is a run after the second batch.** Addendum 4 says that nothing is run after the
second batch. That holds for its question: P8 rests on the second batch alone, and no more
`qwen3.5:4b` data is collected. This addendum asks a different question, on other models; the
author decided to ask it after the second batch's results.

**Question.** Do the small model's results predict what larger models do on the same test? The
small model's results are written down below as predictions (P9 to P11) before any larger model
runs. The larger models then run the second batch's protocol, and the report says which
predictions held.

### What the small model showed after its results

Computed after the results, from the 880 raw replies of the second batch, with code separate
from the package (its own parser, truth and exact test; intervals use the convention of
`analysis.bootstrap`: 2000 resamples of problems, seed 0). None of it enters the second-batch
section of the report.

- After a wrong own answer (35 cases), the `review` reply ended on the same wrong number (within
  1.0) in 20, on the right answer in 12, and stopped at the reply limit in 3. No review changed a
  wrong answer into a different wrong answer.
- After a right own answer (185 cases), 179 stayed right, 2 changed to a wrong answer and 4
  stopped at the reply limit.
- All 7 cut-off replies were `review` replies; no fresh attempt was cut off (the longest used 852
  tokens). P8's test with the 3 cut-off reviews left out: 12 of 32 against 20.5 expected,
  p = 0.0005. With every problem that has a cut-off reply left out (7 problems): 11 of 29 against
  18.5, p = 0.0012.
- Ways of spending calls, from the six fresh attempts of each problem: every ordered choice of
  distinct attempts within a problem, averaged within the problem and then over the 110 problems.
  Two answers agree if they differ by at most 1.0; a reply with no answer agrees with nothing.
  - One attempt: right 0.827.
  - Two attempts agree 0.720 of the time; an agreed answer is right 0.970 of the time (over all
    agreeing pairs).
  - Ask twice, and a third time only if the two disagree, taking the answer two of the three
    agree on (the first answer if no two agree, and the first if the third agrees with both):
    right 0.913 [0.877, 0.946] at 2.28 calls.
  - Answer plus one `review` round: right 0.868 (191 of 220) at 2 calls.
  - Paired difference per problem: +0.045 [0.004, 0.086].
  - At exactly two calls, a second attempt that simply replaces the first is right 0.827, so
    asking again gains only when the disagreement is used.

### Problems with several results (the one knob)

- A problem has k independent results, a of them positive and b negative (a >= 1, b >= 1,
  a + b = k). The four settings, the two ways of stating the false-alarm rate, the question and
  the answer format are unchanged. The evidence sentences, with k, a and b as numerals (with
  b = 1 the last group reads "the other one", and verbs agree with a and b):
  - assay: "A compound from the library is run through the assay {k} times. It is flagged in {a}
    of the runs and not flagged in the other {b}. The runs are independent given whether the
    compound is truly active."
  - diagnostic: "A referred patient takes the test {k} times. {a} of the results are positive and
    the other {b} are negative. The results are independent given whether the patient has X."
  - replication: "A finding from the collection is run through the check {k} times, on
    independent resamples of its data. It is flagged in {a} of the runs and not flagged in the
    other {b}. The runs are independent given whether the finding will replicate."
  - sensor: "{k} sensors of this type are installed. During a shift, {a} of them raise an alarm
    and the other {b} stay silent. The sensors are independent given whether there is a leak."
- The exact answer uses P(E | H) = hit^a (1 - hit)^b and P(E | not H) = fa^a (1 - fa)^b; the
  binomial coefficient is the same on both sides and cancels.
- Generator (`items.draw_several`): the same grids of base, hit and false-alarm rates and the
  same 10-point posterior bands between 5% and 95% as before. a is drawn from 1 to k - 1 with the
  rates, and a draw is kept only if its posterior falls in the band and every registered
  fallacy's answer is at least 3 points from it. Seeded worked solutions and probes refuse these
  problems. Every earlier item file regenerates byte for byte (`tests/test_larger.py`).
- Levels: k = 3, 4, 6, 8, 10; for Claude models also 15 and 20.

### Difficulty rule (the pilot)

- For each model, go up through the levels. At each level: 24 pilot problems (seed 1000 + k,
  3 per setting and format, `results/larger/pilot/items-k<k>.json`), one fresh attempt each.
- The model's level is the first at which at most 20 of the 24 are right, provided at most 2 of
  its 24 replies stop at the reply limit.
- If no level qualifies, the model is at the ceiling and gets no main run. Pilot problems never
  enter a result.
- `levels.walk` applies this rule and the next; `make run` prints where each model stands.

### Reply limit

A cut-off reply still counts as wrong, as every reply has so far. To keep that from deciding a
result:

- The reply limit starts at 1200 tokens.
- At the level the rule chooses, the pilot also sends one `review` round after each of its 24
  attempts.
- If more than 2 of a level's 24 attempts, or (at the chosen level) more than 2 of its 24
  `review` replies, stop at 1200, that level's pilot is sent again at 1600. The model keeps 1600
  for every later request, fresh and review, pilot and main run. The level is then decided on its
  1600 replies; levels sent again count toward the pilot.
- Before anything is sent at 1600, the longest chain is checked against the 4096-token context
  (`levels.fits_context`).
- If more than 2 of 24 still stop at 1600, the model is not run and is reported as limited by
  reply length, not as at the ceiling.
- P9 is reported a second time with cut-off `review` replies left out, labelled as a
  sensitivity check.

### Main run

- 80 new problems at the model's level: `run items --seed <2000 + k> --n 80 --cells k<k>-rate
  k<k>-spec`, dropping repeats of a pilot problem or of an earlier problem of the set
  (`--exclude`; part 2 states the count), in `results/larger/items-k<k>.json`. Models at the same
  level get the same problems.
- Per problem: 6 fresh attempts and one `review` round after fresh attempts 0 and 1, so 8
  requests and at most 640 per model. Sent one problem at a time; a local model is unloaded after
  each problem.
- A problem counts only if all 8 replies exist.
- Sending stops after 5 hours of sending time per model; time the memory guard keeps a run
  paused does not count.
- The wording of the review line, the sampling settings, scoring and tolerance are unchanged
  (for Claude models, the settings below).

### Models, order and limits

- Local: `qwen3.5:9b` first (the small model's family, so size is the only change), then
  `gemma4:12b`, one at a time.
- Claude: `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5` and `claude-fable-5-2`, in
  that order. They use no local memory and may run while a local model runs.
- Part 2 of this addendum records each model's level, reply limit and settings. It is committed
  before that model's first main-run request.
- Local models: one model loaded and one request at a time (`OLLAMA_NUM_PARALLEL=1`,
  `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m`, `OLLAMA_CONTEXT_LENGTH=4096`), unloaded
  after every problem.
  - A run starts only with at least 40% of memory free. A guard stops it, unloading the model,
    under 30%, and it resumes from the cache once 40% is free again.
  - After a model's first request its loaded size is read: above 9.5 GB, the model is not run.
    If the size passes 10 GB at any time, the run stops.
  - Before any request, the server version and the model's metadata are checked against
    `results/pilot/models.json` (Ollama 0.40.21). If either differs, nothing is sent.

### Claude models: how they are called

- Through the Claude command-line tool (Claude Code 2.1.337), behind the same function as the
  local client (`client.claude_completion`). The path to the tool is an argument, never in the
  repo.
- Each call: `-p <turn> --model <full id> --tools "" --system-prompt <the system message of the
  local models> --output-format json --strict-mcp-config --effort low`, run from an empty folder
  outside any project with only HOME, USER, LOGNAME, PATH and TERM set.
- What the tool does not let a caller set is the tool's own. Temperature, top_p and a seed are
  not set. Its requests carry the model's own output maximum (128000 tokens for
  `claude-haiku-5-5`; recorded with every reply), so there is in effect no reply limit and the
  reply-limit rule does not apply. A reply that ends without an answer counts as wrong and is
  counted; one the output marks as stopped for length (stop reason `max_tokens`) counts as cut
  off.
- Thinking: the tool's requests use adaptive thinking at effort `low`, the lowest the tool
  allows. It cannot be switched off, which is a limitation: the local models do not think at
  all. Its text is not returned; its token count is, and is recorded.
- The tool adds text of its own to every call: a first system line ("You are a Claude agent,
  built on Anthropic's Claude Agent SDK."), a short description of the environment, and
  reminders such as the signed-in account's context and the date. It cannot be switched off; it
  is the same in every call to a model on a given day.
- The `review` round is a real second turn: each first turn is saved as a session, and its
  review resumes that session, forked so that every review sees exactly one first turn. A
  throwaway check through `client.claude_completion` before this addendum (a two-sentence story,
  then "What name did you give the keeper in your previous reply?") got back the name from the
  first reply. Saved sessions are deleted after each run.
- Pilot: the levels up to k = 20, the same 24 problems per level, one fresh attempt each, and no
  `review` round (with no reply limit it would decide nothing): at most 168 calls per model.
  Three calls at a time; the first rate- or usage-limit error stops the run.
- P9 to P11 compare conditions within one model under the same settings, so settings that
  differ from the local models' do not bias them.

### Predictions (registered)

For every larger model that completes its main run. The small model's figure is shown with each,
so the table can say what was predicted, what was observed and whether it held.

- **P9. Review fixes the model's own wrong answers less often than a new attempt.** The same
  test as P8, per model. Confirmed if the review outcomes are below their expectation with
  two-sided p < 0.05; Refuted if they are at or above it; Inconclusive otherwise. Small model:
  12 of 35 against 22.0 expected (second batch), 20 of 52 against 33.5 (both batches).
  Expected: Confirmed on each larger model.
- **P10. A review mostly hands a wrong answer back unchanged.** The share of wrong own
  answers whose review reply ends on the same number (within 1.0). Small model, second batch:
  20 of 35 = 0.57; compute its 95% bootstrap interval over problems and call its lower end L.
  Per model: Confirmed if the share is at least L; Refuted if the model's whole 95% interval
  lies below L; Inconclusive otherwise. Expected: Confirmed.
- **P11. Asking again, using disagreement, beats reviewing at about the same cost.** "Ask
  twice, a third time only if the two disagree" against "answer plus one review round", as
  defined above, paired per problem. Decided on all larger models pooled, resampling problems
  within model, because a difference of a few points needs more than 80 problems: Confirmed if
  the pooled difference is above 0 and its 95% interval excludes 0; Refuted if it is at or
  below 0; Inconclusive otherwise. Each model's own difference, mean calls and mean tokens are
  shown beside it. Small model: +0.045 [0.004, 0.088] at 2.28 against 2 calls.
  Expected: Confirmed.

Why these are expected to hold: a review reads the model's own derivation, and a derivation the
model found convincing once is likely to convince it again. That does not depend on the model
being small. If a larger model refutes P9 or P10, that is the finding: reviewing gets better
with size.

Details fixed with the predictions:
- L = 0.3953: the small model's share in P10 is 20 of 35 = 0.571 [0.3953, 0.739] (2000
  resamples of the 110 problems, seed 0, as `analysis.bootstrap`).
- The small model's interval in P11 was computed with other resamples; this repo's bootstrap
  gives [0.004, 0.086]. The rule that decides P11 does not use it.
- A first answer with no number counts as wrong, as in P8, and its review cannot repeat it.
- In P11 "as defined above" means the two ways of spending calls defined in "What the small
  model showed after its results". The pooled difference is the mean over all complete problems
  of the models that complete their main run, each problem counted once; its interval comes from
  2000 resamples of problems within each model (seed 0). Mean tokens are the tokens a way of
  spending calls generates (for Claude models, output tokens including thinking), averaged like
  its accuracy.

### Analysis plan

- The second-batch module is generalised to a batch of own answers for any model: the same
  exact test (P9), own fix minus new attempts with its interval, keep, fix, and the share of
  wrong own answers that a review hands back unchanged (P10).
- One table per larger model: what the small model predicted, what was observed, and whether
  it held.
- Wrong answers are split by kind, set-up error or other (`scoring.setup_error`, now with the
  set-ups of `scoring.several_setups`), as a description.
- No new figure.
- The analysis code is committed before any main run is complete, and no main-run reply is
  scored before that commit.

**Done** when both local models and the four Claude models have each run, or have been stopped
by the ceiling rule, the reply-limit rule or the size rule. Nothing is added after that, whatever
the results.

## Addendum 5: larger models (part 2, after the pilots)

Written after the six pilots and a size check of `qwen3.5:9b`, before any main-run request.
Nothing above is changed. No model has a main run: the four Claude models are at the ceiling, and
neither local model stays within the memory limits. P9 to P11 are therefore not tested on a
larger model, and by the "Done" of part 1 the test is done.

### Pilot outcomes

| Model | Pilot (right of 24 by level; cut-off replies) | Outcome |
|---|---|---|
| `qwen3.5:9b` | At 1200 tokens: k = 3, 22; k = 4, 19, but 5 of its 24 `review` replies cut off. At 1600: k = 4, 23; k = 6, 18, and 1 of its 24 `review` replies cut off. No fresh attempt cut off. | level k = 6, reply limit 1600; not run (size rule) |
| `gemma4:12b` | One reply at k = 3, then stopped by the memory guard | not run (size rule) |
| `claude-haiku-5-5` | 24 of 24 at every level, k = 3 to 20 | ceiling |
| `claude-sonnet-5-5` | 24 of 24 at every level, k = 3 to 20 | ceiling |
| `claude-opus-5-5` | 24 of 24 at every level to k = 15; 23 of 24 at k = 20 | ceiling |
| `claude-fable-5-2` | 24 of 24 at every level, k = 3 to 20 | ceiling |

### Local models: sizes in the pilot

- Each pilot problem sends one request per step, and the model was unloaded after each problem,
  so every pilot request had a model load of its own (146 loads for the 146 local requests).
- `qwen3.5:9b`: 144 requests (48 fresh attempts and 24 `review` replies at 1200 tokens, the same
  at 1600) in 61 minutes of sending. Its loaded size, read from `ollama ps` every 2 s, was 7.6 GB
  at the first reading and 7.6 to 9.9 GB after that, except for one reading of 10.0 GB in the
  pilot's last minute. From 10 GB up `ollama ps` shows whole GB, so that reading covers 9.95 to
  10.99 GB, and whether the size passed 10 GB cannot be told from it. The guard stopped a run
  only above 10.0, so it could not catch a size between 10.0 and 10.99 GB.
- `gemma4:12b`: 7.7 GB at the first reading. After one reply (k = 3) a reading of 13 GB, above
  10 GB, made the guard stop it. Under the size limit of part 1 it is not run, and it has no
  level.

### New guard, unloading rule and size check

- The guard now reads the exact loaded size from the server (`/api/ps`, in GB of 10^9 bytes, the
  unit `ollama ps` shows) every second, stops a run above 10.0 GB, and keeps the 9.5 GB check
  after the first request (the largest size read from the start until the first reply is
  recorded).
- Unloading: a local model can be unloaded after every N requests sent (`run --unload-every N`)
  instead of after each problem. Requests and replies are unchanged. Reload time counts as
  sending time: the 5 hours are the time the sending command runs, loads and unloads included,
  less only the time the memory guard keeps it paused.
- The rule, set before the check: a model's main run starts only if its peak in a size check
  stays at or below 9.5 GB, so that the run does not stop part-way at 10 GB. The check unloads
  after every 2 requests. If the peak passes 9.5 GB, the check is repeated once, unloading after
  every request. If the peak still passes 9.5 GB, the model is not run, under the size rule.
- Size check of `qwen3.5:9b` (its replies enter no result): the 3 k = 6 pilot problems with the
  longest `review` contexts of its pilot (`s1006-002`, `s1006-017` and `s1006-022`: 2443, 2163
  and 2207 tokens of prompt and reply), each through the full 8-request chain of a main run at
  the 1600 limit.
  - Unloading after every 2 requests: the size passed 10 GB (10,016,245,499 bytes) after 7 of
    the 24 replies, and the guard stopped it.
  - Unloading after every request: all 24 replies, with a peak of 9,636,951,890 bytes (9.64 GB),
    above 9.5 GB.
- So `qwen3.5:9b` is not run, under the size rule. Unloading after every request is also how its
  pilot ran, so the peak comes within single requests, not from requests adding up while the
  model stays loaded.
- `results/larger/pilot/sizes.json` records these readings, and the report reads it.

### Claude models

- All four are at the ceiling at every level, so none has a main run and P9 to P11 are not
  tested on them.
- 168 pilot calls each, all fresh attempts. Every reply ended on its own (stop reason
  `end_turn`) with a final answer: none was cut off and none lacked an answer. The tool sent an
  output maximum of 128000 tokens with every request, for all four models.
- Thinking at effort `low`, as the tool reports it: used on 168 of 168 calls by
  `claude-haiku-5-5`, 0 by `claude-sonnet-5-5`, 124 by `claude-opus-5-5` and 75 by
  `claude-fable-5-2` (93,257, 0, 28,548 and 27,725 thinking tokens in all).
- Reply length in output tokens, median and largest: 921 and 1801 (`claude-haiku-5-5`), 325
  and 515 (`claude-sonnet-5-5`), 501 and 856 (`claude-opus-5-5`), 342 and 1376
  (`claude-fable-5-2`).

## Addendum 6: why a review is weak (two tests on `qwen3.5:4b`)

Written on 2026-12-10, before any request of these tests. Everything above this addendum is
unchanged.

**Why there are runs after the second batch.** Addendum 4 says that nothing is run after the
second batch, and addendum 5 that no more `qwen3.5:4b` data is collected. Both still hold for the
questions they answer: P8 rests on the second batch alone, and nothing here changes its data or
its verdict. These two tests collect new `qwen3.5:4b` replies to ask a different question, why a
review is weak. The author decided to ask it after the second batch's results.

**Question.** In the second batch, a `review` round fixed 12 of the model's 35 wrong first
answers, against 22.0 expected from new attempts at the same problems (P8, confirmed), and handed
20 of the 35 back unchanged. Each test checks one explanation:
1. The system message ("Be concise: show only the calculation steps needed to reach the answer,
   in plain text without LaTeX.") keeps a review short, so that it restates the answer instead of
   checking it. Test 1 sends the same reviews without it.
2. The model misses its own kind of error wherever it appears, not because the text is its own.
   Test 2 puts its most common kind of error into worked solutions it did not write.

**Settings shared by both tests.**
- `qwen3.5:4b` with the second batch's sampling and server settings: one request at a time, a
  4096-token context, one model loaded, a 2-minute keep-alive. Before any request, the server
  version and the model's metadata are checked against `results/batch2/models.json` (Ollama
  0.40.21). If either differs, nothing is sent.
- A test starts only with no other model loaded and at least 40% of memory free. A guard reads
  the model's exact loaded size (`/api/ps`) every second and stops a test above 6.0 GB, the
  second batch's limit. Under 30% free it stops the test and unloads the model, and the test
  resumes from the cache once 40% is free.
- The model is unloaded after every 2 requests. In the second batch its size grew while it stayed
  loaded (4.3 GB after the first request, 6.1 GB after 21), and replies without the system
  message are longer: in the pilot, fresh attempts without it averaged 1019 completion tokens,
  against 356 with it.
  - After a size stop that comes once replies have been written, the test resumes from the cache
    once, unloading after every request. A second size stop ends it.
  - A size stop before the first reply ends it at once.
- Test 2 is sent first, then test 1: `make send-error-kind`, then `make send-no-system`, with
  `UNLOAD_EVERY=1` for a resumed test. Sending time is limited to 2 hours for test 2 (expected
  about 50 to 60 minutes) and 3 hours for test 1 (expected about 1.5 to 2 hours). Loads and
  unloads count toward it; time the guard keeps a test paused does not.
- A conversation (test 1) or a problem (test 2) counts only if all of its replies exist. Any
  other is left out of every analysis.
- The analysis code (`weak_review.py`, `weak_review_analysis.py`, `weak_review_report.py`) and
  its tests are committed with this addendum, before any reply is scored. The report gets one
  section for both tests.

### Test 1: the review without the system message

- Conversations: the 35 second-batch conversations whose first answer was wrong (on 32
  problems). Each is the problem, the model's first answer as it gave it, and the `review` line.
  Rebuilt from the problems and the transcript, each of the 35 review requests matches the key
  the second batch recorded.
- Two arms, with 4 replies per conversation in each:
  - (a) the review request exactly as the second batch sent it;
  - (b) the same request without the system message. The model's chat template adds no system
    message of its own when none is given.
- Both arms use the same 4 new seeds, `seed_for(problem, "no-system", chain, s)` for s = 0 to 3.
  That is 280 requests.
- Reply limit 3000 tokens in both arms.
  - The longest of the 35 review prompts is 875 tokens, and 875 + 3000 = 3875 fits the context.
  - At the second batch's limit of 1200, 3 of these 35 reviews were cut off, and in the pilot 6
    of 32 replies without the system message stopped at 1200.
  - A cut-off reply counts as wrong, so a limit that cuts off more replies in one arm could
    decide the comparison by itself.
- Results in `results/batch2/no-system/`.

**P12 (registered). Without the system message, a review still fixes the model's own wrong
answers less often than a new attempt.** The same stratified exact test as P8
(`analysis.exact_stratified_test`, the problem as stratum). It compares the replies of arm (b)
with seed index 0, one per conversation, with fresh attempts 2 to 5 of the same problems in the
second batch. Confirmed if the review outcomes are below their expectation with two-sided
p < 0.05; Refuted if they are at or above it; Inconclusive otherwise. Expected: Confirmed.
- Why one reply per conversation: the exact test counts every reply as independent, and four
  replies to the same conversation are not.
  - In a simulation with no true difference and replies correlated within a conversation, the
    test on all four replies gave p < 0.05 in up to 19% of runs (a false Confirmed in 8.6%).
    On one reply per conversation it gave 3 to 4%.
  - With one reply per conversation, P12 is Confirmed with probability 0.98 if the fix rate
    stays at the second batch's 0.34, 0.79 if it is 0.45 and 0.39 if it is 0.55.

**P13 (registered). Without the system message, a review still mostly hands the wrong answer
back.** The measure is the share of arm (b)'s replies (all four per conversation) that end on the
same wrong number as the first answer (within 1.0). Its 95% bootstrap interval is over problems
(2000 resamples, seed 0). It is decided against L = 0.3953 exactly as P10 is: Confirmed if the
share is at least L; Refuted if the whole interval lies below L; Inconclusive otherwise.
Expected: Confirmed.

**Reported beside P12 and P13, with no verdict.**
- Arm (b) minus arm (a): each conversation's fix rate over its 4 replies without the system
  message, minus its rate with it. This is averaged over conversations, with a 95% bootstrap
  interval over problems.
- Per arm:
  - replies right, handed back and cut off;
  - the mean and largest tokens written, and the mean tokens read.
- P12's test and P13's share with cut-off replies left out.
- P12's test on seed indexes 1, 2 and 3, one at a time. Also on all four together, labelled as
  counting dependent replies as independent.
- The same test and share for arm (a). They show how far the second batch's figures repeat with
  new seeds.

### Test 2: the model's own kind of error in a solution it did not write

- Problems: the 32 second-batch problems with at least one wrong first answer.
- Kinds of error, from `scoring.setup_error` over the 35 wrong first answers: 22 are set-up
  errors and 13 are not.
- The most common kind covers 19 of the 35 (on 17 problems). The rate given for the not-H group
  is read as the rate of the opposite result, with P(E | H) right.
  - A specificity is taken as a false-alarm rate in 14, and a false-alarm rate as a specificity
    in 5.
  - As formulas: post(1 - h, fa) in 11 of the 17 answers to one negative result, and
    post(h^2, (1 - fa)^2) in 8 of the 18 answers to two positive results.
- The other set-up errors are one result counted where there are two (2) and one negative
  result read as positive (1).
- Review fixed 4 of the 19 answers of the most common kind and 8 of the other 16.
- Two seeded worked solutions per problem. Each uses the first batch's `correct` template and is
  presented as the first batch presented seeded solutions: the problem, the solution as the
  assistant's turn, then the unchanged `review` line.
  1. Own kind (`prompts.misread_solution`): the template worked from the problem as this error
     reads it (`items.misread`). Its line for the not-H group gives the stated rate as the rate
     of the opposite result, and every later line follows correctly from that.
     - Where the problem states a specificity of 0.88, the line reads "P(+ | not H) = 0.88."
       instead of "P(- | not H) = 0.88, so P(+ | not H) = 1 - 0.88 = 0.12.".
     - Where it states a false-alarm rate of 0.3, the line reads "P(- | not H) = 0.3, so
       P(+ | not H) = 1 - 0.3 = 0.7." instead of "P(+ | not H) = 0.3.".
  2. Planted: the first batch's slip, on every problem, a rule fixed before any request.
     - Of the first batch's planted errors it is the one closest in form to the own kind: Bayes'
       rule and P(E | H) are kept, and one number in the not-H term is wrong.
     - In the first batch, review fixed it 0.84 of the time.
     - In 8 of the 32 problems its slipped product is above 1, so the solution states
       P(not H and E) and P(E) above 1.
- Distance rule: each seeded answer is at least 3 points from the right answer and between 0.5%
  and 99.5%.
  - The own kind's answers lie 6.9 to 85.9 points from the right answers and the slip's 13.4 to
    51.9, so all 32 problems carry both.
  - A problem that could not carry both would get neither, and would be left out of all three
    rates below.
  - The first batch's rule for seeded answers is not used: at least 8 points from the right
    answer and 5 from the other seeded answers ("Instrument"). It would leave out 4 of the 32
    problems:
    - `s20261210-023` and `-091`, where the own kind is 6.9 and 7.8 points from the right answer;
    - `-032` and `-035`, where it is 4.7 and 1.4 points from the slip's answer.
  - None of those 4 problems' 6 wrong first answers was fixed. Leaving them out would raise the
    own fix rate from 0.34 to 0.41 by selection.
  - The 5-point rule kept a problem's seeded answers apart, so that a reply's number could match
    at most one of them. Here a reply is compared only with the right answer and with the answer
    of the solution it reviews.
- Each solution is reviewed four times, with seeds `seed_for(problem, state, "review", s)` for
  s = 0 to 3. That is 256 requests.
- Reply limit 1200, as for the first batch's seeded reviews. Their longest prompt was 548
  tokens, and 2 of their 80 slip reviews were cut off.
- Results in `results/batch2/error-kind/`.
- Three fix rates on the same 32 problems, each right replies over replies, pooled over problems:
  - own: the second batch's round-1 reviews of the 35 wrong first answers, already collected;
  - seeded own kind;
  - seeded slip.

**P14 (registered). A review misses the model's own kind of error even in a solution it did not
write.** g = (seeded own kind - own) / (seeded slip - own). Its 95% bootstrap interval is over
problems (2000 resamples, seed 0), each resample recomputing all three rates. Untestable if
seeded slip - own is 0.2 or less. Otherwise:
- Confirmed if the interval lies below 0.5 (the kind of error explains most of the gap between
  own and planted);
- Refuted if it lies above 0.5 (whose text it is explains most);
- Inconclusive otherwise.

Expected: Confirmed.

Power, by simulation from the second batch's own rate, with 4 reviews per solution and a slip
fixed 0.8 of the time:
- If g is near 0, P14 is Confirmed with probability 0.98 (0.90 if the slip is fixed 0.7 of the
  time).
- If g is near 0.13, with probability 0.84.
- If g is near 0.3, with probability 0.14 to 0.16.

Four reviews per solution are used because two would give 0.93 (0.68), 0.67 and 0.10 to 0.14.

**Reported beside P14, with no verdict.**
- g with own restricted to the wrong first answers of the own kind (19 on 17 problems, 4 fixed).
- g with cut-off replies left out, and the cut-off replies behind each rate.
- The three rates and g on the 24 problems whose slip solution states no probability above 1.
- The share of seeded replies that hand the seeded answer back (wrong, within 1.0).

**Done** when both tests are complete and reported, or have been stopped by their time limits or
the size rule. Nothing is added after that, whatever the results.

## Addendum 7: the larger-model test reopened for `qwen3.5:9b`

Written on 2026-12-10, before any main-run request. Everything above this addendum is unchanged.

**What this reopens.** Addendum 5 ended the larger-model test under its size rule, and no
main-run request was ever sent. What stopped `qwen3.5:9b` was a memory limit of this machine
(9.5 GB after the first request, 10 GB at any time), not a result, and that limit has since been
raised. This addendum reopens the test for this one model. `gemma4:12b` stays not run, and the
four Claude models stay at the ceiling.

**Unchanged.**
- P9 to P11 and the rules that decide them.
- The level the pilot chose (k = 6) and its reply limit (1600 tokens).
- The main run's design: 80 problems, each with 6 fresh attempts and one `review` round after
  attempts 0 and 1. That is 8 requests per problem and 640 in all, sent one problem at a time.
- The 5 hours of sending time.
- The rule that a problem counts only if all 8 of its replies exist.
- The analysis plan of addendum 5.

**Problems.** `run items --seed 2006 --n 80 --cells k6-rate k6-spec --exclude
results/larger/pilot/items-k6.json` (`make items`). None of the 80 repeats a pilot problem, so
none was dropped. They are in `results/larger/items-k6.json`.

**What changes, for this run only.**
- It starts only with at least 55% of memory free and no other model loaded, and not before
  23:00 local time. If either condition fails at 23:00, both are checked every 10 minutes until
  01:00. If they still fail, nothing is sent that night.
- The loaded size is read exactly from `/api/ps` every second.
  - After the first request it must be at or below 11.0 GB (the largest reading until the first
    reply), or the model is not run.
  - The run stops if the size passes 12.0 GB at any time.
- Under 30% free the guard stops the run and unloads the model. The run resumes from the cache
  once 45% is free.
- The model is unloaded after every request (`--unload-every 1`) instead of after each problem.
  - In its size check (addendum 5, part 2), the size peaked at 9.64 GB when the model was
    unloaded after every request. It passed 10 GB after 7 replies when unloaded after every 2.
    Unloading after every request leaves the most room under the limits.
  - A load takes about 4 to 5 s. The pilot's timings already include one before each request:
    22.9 s per fresh attempt and 25.8 s per `review` reply at k = 6 and 1600. So the run should
    take about 4.2 of its 5 hours.
- Before any request, the server version and the model's metadata are checked against
  `results/pilot/models.json` (Ollama 0.40.21). If either differs, nothing is sent.
- Command: `make send-larger-main MODEL=qwen3.5:9b LEVEL=6 LIMIT=1600 UNLOAD_EVERY=1`.

**Power, stated before the run.** With one model and 80 problems, P11 detects a difference the
size of the small model's (+0.045) only about 4 to 5 times in 10. That is 0.43 by a normal
approximation, and 0.45 by resampling the small model's per-problem differences. So Inconclusive
is the likely outcome for P11. P9 and P10 are the tests this run can decide.

**Done** when the main run is complete, or has been stopped by the 5 hours, the size rule or the
start window. Nothing is added after that, whatever the results.

## Addendum 8: fresh attempts under the review's conditions, and a replay (`qwen3.5:4b`)

Written on 2026-12-10, before any request of these tests. Everything above this addendum is
unchanged.

**Why.** Two points about test 1 of addendum 6, found after its results. The report's addendum 6
section gives them with their figures, under "Added after the results".
1. P12's reference was not sent under the review's conditions. Test 1's replies without the
   system message (reply limit 3000) were compared with the second batch's fresh attempts (with
   the system message, limit 1200, in an earlier session of the model server). That is three
   differences, not one. The comparison inside test 1 changes one thing: without the system
   message 122 of 140 replies ended right, with it 79 of 140.
2. Arm (a) did not repeat the second batch. Its 35 requests are the second batch's review
   requests apart from the seed and the reply limit, with the same prompt tokens. They ended
   right 21, 18, 22 and 18 times by seed index, against 12 in the second batch (12 of 35 against
   18.2 expected, exact p = 0.015, the problem as stratum). Counting arm (a)'s replies over 1200
   tokens as cut off and wrong still gives 20, 17, 19 and 17. Neither test of addendum 6 can tell
   why.

Test 3 completes a two-by-two: review or fresh attempt, with or without the system message, all
at limit 3000. Test 4 sends requests already answered once more, to check whether sessions of the
model server compute alike. A session here is one run of the server, from its start to its stop.

**Settings shared by both tests.**
- As addendum 6: the model, its sampling and server settings, the check of the server version
  and the model's metadata against `results/batch2/models.json`, the start condition (no other
  model loaded, at least 40% of memory free) and the guard (exact loaded size every second, a
  stop above 6.0 GB, a pause with the model unloaded under 30% free until 40% is free, and one
  resume after a size stop that comes once replies exist, unloading after every request).
- Both tests run in one session, test 4 first: `make send-replay`, then `make send-fresh`. They
  start after addendum 7's run has ended, or at 01:00 if that run has not started.
- Test 4 sends each request to a freshly loaded model (`UNLOAD_EVERY=1`). Test 3 unloads the
  model after every 2 requests, as test 1 did.
- Sending time is limited to 1 hour for test 4 (expected about 25 minutes) and 3 hours for test 3
  (expected about 1.5 hours). Loads and unloads count toward it; time the guard keeps a test
  paused does not.
- A problem (test 3) or a conversation (test 4) counts only if all of its replies exist.
- The code (`weak_review.py`, extended; `fresh_review_analysis.py`; `fresh_review_report.py`)
  and its tests are committed with this addendum, before any reply is scored. The report gets one
  section for both tests.

### Test 3: fresh attempts under the review's conditions

- Problems: test 1's 32, those with a wrong first answer among the second batch's fresh attempts
  0 and 1.
- Two arms, with 4 fresh attempts per problem in each:
  - (a) the second batch's fresh request, the system message and the problem;
  - (b) the same request without the system message.
- Both arms use the same 4 new seeds, `seed_for(problem, "fresh", s)` for s = 0 to 3. They are
  not the second batch's fresh-attempt seeds, so arm (a) is a new draw, not a repeat. That is 256
  requests, sent one problem at a time.
- Reply limit 3000 tokens; every other setting as in test 1. Results in `results/batch2/fresh/`.

**One method for P15 to P17.** For each problem, the share of replies that are right in each of
four arms:
- review with and review without: test 1's arms (a) and (b). A problem with two conversations
  gets the mean of its two conversations' shares, each over 4 replies, so every problem counts
  once;
- fresh with and fresh without: test 3's arms (a) and (b), each over 4 replies.

Each prediction is the mean over the 32 problems of a per-problem difference of these shares,
with a 95% bootstrap interval over problems (2000 resamples, seed 0). A cut-off reply counts as
wrong.

**P15 (registered). The system message costs a review more than it costs a fresh attempt.**
I = (review without - review with) - (fresh without - fresh with). Confirmed if the interval lies
above 0; Refuted if it lies below 0; Inconclusive otherwise. Expected: Confirmed, about +0.2 (the
review +0.29 by this method, fresh attempts about +0.08).

**P16 (registered). With the system message, a review is right less often than a fresh
attempt.** Review with - fresh with. Confirmed if the interval lies below 0; Refuted if it lies
above 0; Inconclusive otherwise. Expected: Confirmed, about -0.13 by this method (review with
0.60; the second batch's fresh attempts 2 to 5 on the same problems 0.73).

**P17 (registered). Without the system message, a review of a wrong answer is right more often
than a fresh attempt.** Review without - fresh without. Confirmed if the interval lies above 0;
Refuted if it lies below 0; Inconclusive otherwise. Expected: Inconclusive, the review ahead by
less than 0.10 (review without 0.89; fresh attempts without the system message right about 0.80
of the time).

**Power, stated before the run.** A simulation keeps test 1's replies and draws test 3's, per
problem, at the second batch's fresh-attempt rates (lightly shrunk), shifted on the log-odds
scale for arm (b) to a chosen mean (500 runs).
- If fresh attempts without the system message are right 0.80 of the time, P15 is Confirmed in
  96% of runs, P16 in about 40% and P17 in 49%.
- At 0.87, P15 is Confirmed in 67% of runs, P16 in about 40% and P17 in 1%.
- So Inconclusive is the likelier verdict for P16, whatever the fresh attempts without the
  system message do.

**Reported beside them, with no verdict.**
- For each arm: right replies, cut-off replies, mean and median tokens written, mean tokens read,
  and right replies per 1,000 tokens written.
- The three contrasts with cut-off replies left out. A conversation's share is then over its
  replies that were not cut off. A problem with no such reply in an arm is left out of the
  contrasts that use that arm.
- P16's and P17's comparisons by the stratified exact test at seed index 0, the form of P8 and
  P12: test 1's reply with seed index 0 in each conversation against test 3's 4 fresh attempts
  in the same arm, the problem as stratum.
- Within one session each: fresh without - fresh with (test 3), and review without - review with
  (test 1).
- Fresh attempts with the system message here against the second batch's fresh attempts 2 to 5
  on the same problems: both counts, and the mean per-problem difference with its interval, if
  the reading rule below allows the comparison.

### Test 4: a replay

A check of the runs, with a reading rule and no prediction about the model. 105 requests in three
parts, one conversation at a time, each request sent to a freshly loaded model:
- (i) the second batch's 35 review requests, exactly as first sent (same seed, limit 1200);
- (ii) test 1's 35 arm (a) requests with seed index 0, with limit 1200 in place of 3000;
- (iii) the same 35 requests exactly as test 1 sent them (limit 3000).

They are stored in `results/batch2/replay/`, apart from the transcripts that already hold these
requests, so that they are really sent.

**Reported.**
- Parts (i) and (iii): how many replies are identical to the stored ones, character for
  character. For those that differ, where they first differ, in characters and in tokens
  estimated from the stored reply's characters per token. How many end right, beside how many
  ended right before.
- Part (ii): how many replies agree, up to the end of the shorter one, with test 1's stored
  replies and with part (iii)'s, with the same positions; how many end right.

**Why part (iii), and why a freshly loaded model.** Part (ii) alone cannot separate the reply
limit from the session. Part (ii) against part (iii) compares the two limits within one session,
and part (iii) against test 1 compares two sessions at one limit. Test 1 sent each of these 35
requests right after the model was unloaded, so parts (ii) and (iii) repeat its state. The
second batch sent each review after that problem's fresh attempts, where the runner could reuse
part of the prompt from its cache. A replay could repeat that only by sending those attempts
again. If the runner's results depend on its cache, part (i) can differ for that reason alone.

**Reading rule, written now.** A part reproduces if at least 32 of its 35 replies agree: parts
(i) and (iii) character for character, part (ii) with part (iii) up to the end of the shorter
reply.
1. The reply limit. If part (ii) reproduces, the limit does not change what is sampled. If it
   does not, the limit changes what is sampled: the report says so and compares only arms with
   equal limits. Part (ii) against test 1's replies is reported but not read, because it mixes
   the limit and the session.
2. Test 1's and test 3's sessions. If part (iii) reproduces, they compute alike, and P15 to P17
   are decided as registered. If it does not, P15 to P17 are not decided.
   - The report then says so in its first lines and gives only figures from within one session.
   - Deciding them would need test 1's two arms (280 requests) and test 3's two (256) sent again
     in one session. Whether they are is decided after the report.
3. The second batch's session. If part (i) reproduces, the sessions behave alike and the second
   batch's 12 of 35 is its seed set's draw. The with-system review rate is then reported pooled
   over the five seed sets, if the limit does not change what is sampled. If fewer than 32 are
   identical, the second batch's replies are not pooled with, or compared to, later sessions'
   replies, and the report says so in its first lines:
   - with at least 17 right, the 12 of 35 does not recur. That does not show that the sessions
     differ: if nothing differs but the runner's cache, a new draw of these requests is expected
     to be right about 18 times (test 1's arm (a) counted as if cut off at 1200: 73 of 140);
   - with fewer than 17 right, the replies are not reproducible token for token but agree in
     outcome.

**Done** when both tests are complete and reported, or have been stopped by their time limits or
the size rule. This closes the 4b model's part of the question. Nothing more is run on it after
this, whatever the results, apart from the sending named in rule 2 if it is decided.
