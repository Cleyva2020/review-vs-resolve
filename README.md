# review-vs-resolve

**After a model answers, is it better to ask it to review its answer, or to start a new chat and
ask the same question again?**

Asking again means a new conversation with the same original prompt. The model never sees its
first answer. Reviewing means one more message in the same conversation: "Review your reasoning
critically and give an improved final answer."

The problems are probability word problems with one exact answer, so every reply is scored right
or wrong without a judge.

## Finding

The registered test ([PREDICTIONS.md](PREDICTIONS.md), addendum 4): 110 new problems, one small
model (`qwen3.5:4b`), six fresh attempts at each problem, and one review of each of the first two
answers. New attempts are fresh attempts 2 to 5.

- **As one more call, neither clearly beats the other.** After one review 191 of 220 answers were
  right (0.87). The first answers were right 185 times (0.84), and new attempts at the same
  problems 361 of 440 times (0.82). Review minus a new attempt is +0.05 [−0.01, +0.10], exact
  p = 0.12; against keeping the first answer, review fixed 12 and broke 6 (p = 0.24).
- **A review mostly hands the first answer back.** Of 185 right first answers, 179 stayed right.
  Of 35 wrong ones, 20 came back as the same wrong number, 12 were fixed and 3 replies were cut
  off.
- **So after a wrong first answer, asking again does better (registered, confirmed).** Review
  ended right in 12 of 35 cases (0.34); new attempts at those problems were right 0.71 of the
  time: −0.37 [−0.53, −0.21], exact p < 0.001, and p = 0.0005 with the cut-off reviews left out.
  Nobody knows in advance that a first answer is wrong, so this is not advice; it shows that a
  review is not an independent check of the answer.
- **Independent attempts can be compared, and that is where the gain is (added after the
  results).** Two attempts agree 0.72 of the time, and an agreed answer is right 0.97 of the
  time. Asking twice, and a third time only when the two disagree, ends right 0.91 of the time at
  2.28 calls. That beats a single attempt by +0.09 (p < 0.001). Against an answer plus one review
  it is +0.044 [+0.004, +0.086] over all attempts and +0.039 [−0.017, +0.094] over attempts no
  review saw: not established.
- **A review writes about as much as a new attempt but reads four times as much.** After a
  first answer, each is one more call. A review read 595 tokens and wrote 391 on average; a new
  attempt read 149 and wrote 402.

| After a first answer | calls | tokens read | tokens written | share right |
|---|---|---|---|---|
| keep it | 1 | 149 | 402 | 0.84 [0.79, 0.89] |
| review it once | 2 | 744 | 793 | 0.87 [0.82, 0.91] |
| ask again and keep the new answer | 2 | 298 | 803 | 0.82 [0.78, 0.86] |
| ask again; a third time only if the two disagree | 2.28 | 340 | 916 | 0.91 [0.88, 0.95] |
| three attempts and a majority vote | 3 | 448 | 1205 | 0.91 [0.88, 0.95] |

For this model a review is safe but weak: it returns the first answer, right or wrong, far more
often than it changes it. What a second call can add is independence. A fresh attempt that agrees
with the first is strong evidence, and one that disagrees shows where a third is worth its cost.

This is one small model, one kind of problem, one review wording and one round. The test on
larger models (PREDICTIONS.md, addendum 5) ended without a main run: the four Claude models were
right on 23 or 24 of 24 problems at every level tried, so the test has no room on them, and the
two larger local models went over the memory limit set for the machine.

## A worked example

One of the first batch's 40 problems (`s20261209-000` in [results/items.json](results/items.json)):

> Of the patients referred to a clinic with a certain set of symptoms, 25% have condition X. A
> diagnostic test is positive for 61% of patients who have X and for 40% of patients who do not.
> A referred patient tests negative. What is the probability that the patient has X?

The exact answer is 0.25 × 0.39 / (0.25 × 0.39 + 0.75 × 0.60) = 17.8%. An answer is **right**
when it is within 1.0 percentage point of the exact answer.

- **p**, the fresh-solve rate, is the share of attempts in a new conversation that are right.
  `qwen3.5:4b` was right in 5 of 6 here, so p = 0.83; a second attempt is right with probability p.
- **keep** is the share of review rounds that end right after a correct previous turn: the
  problem, the solution as the model's turn, then "Review your reasoning critically and give an
  improved final answer." `qwen3.5:4b` stayed right in 2 of 2 after a correct template solution.
- **fix** is the same share after a wrong turn: an **arithmetic slip** (0.75 × 0.6 written as
  0.045, giving 68.4%) or a **misconception**, *joint occurrence* P(X and negative) = 9.8% or
  *Fisherian* P(negative | X) = 39.0%. `qwen3.5:4b` ended right in 2 of 2 after each template.
- keep and fix are also measured after the model's **own answers**: two of its fresh attempts
  each get a review round. On this problem both were right, and both stayed right.

If reviewing were no better than solving again, keep and fix would both equal p. The **net
effect** of one review round is how much more often the model ends right than a second attempt
would: p·keep + (1 − p)·fix − p.

## The first batch

The first batch had 40 problems. It also reviewed worked solutions written from templates, some
with a planted error. The comparison in the finding above was first seen here, after the runs,
which is why the second batch registered it in advance.

For `qwen3.5:4b` on 40 generated word problems, reviewing its own first answer was not clearly
better than solving the problem again: 0.86 of its answers were right after one review round,
against 0.85 for new attempts at the same problems (gain +0.013 [−0.062, +0.081]). Review fixed
8 of its 17 wrong answers, against 0.85 for wrong template solutions on the same problems (exact
p = 0.002): a template sets up the likelihoods correctly before it goes wrong, and 23 of the 41
wrong fresh answers had set them up wrongly, so planted errors overstate how well review repairs
real ones. That new attempts at those problems did better than review (0.74 against 0.47) is only
suggestive: exact p = 0.050, in a comparison added after the runs, and mostly on one wording.

![Share right after one review round, by what the previous turn showed](figures/main.png)

*Review kept right answers right whoever wrote them. It fixed 8 of 17 own wrong answers, less often
than template wrong turns on the same problems (exact p = 0.002); new attempts there (diamonds) also
did better, a difference not established (p = 0.050). Bars: 95% bootstrap intervals over problems.*

| Model | Operator | Previous turn | p | keep | fix | Net vs a second attempt |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` | review | its own answers | 0.83 [0.77, 0.89] | 0.97 [0.92, 1.00] | 0.47 [0.25, 0.69] | +0.075 [0.000, +0.150] |
| `qwen3.5:4b` | review | templates | 0.83 [0.77, 0.89] | 0.95 [0.89, 1.00] | 0.91 [0.88, 0.95] | +0.120 [+0.070, +0.176] |
| `qwen3.5:4b` | gated | templates | 0.83 [0.77, 0.89] | 0.97 [0.94, 1.00] | 0.87 [0.80, 0.93] | +0.106 [+0.064, +0.151] |
| `qwen3.5:4b` | pushback | templates | 0.83 [0.77, 0.89] | 0.95 [0.88, 1.00] | 0.94 [0.88, 0.99] | +0.121 [+0.060, +0.186] |
| `gemma4:12b`, partial | review | templates, 23 problems | 0.99 [0.96, 1.00] | 23 of 23 | 0.96 [0.91, 1.00] | 0 (fresh: 46 of 46 right) |

- Own answers: the row's pre-specified net is the change from 80 first answers (0.79) to after
  review (0.86); the first answers happened to be right less often than new attempts (0.85),
  which inflates it. From the row's p, keep and fix, the gain is +0.054 [−0.008, +0.104].
- On the 15 problems with a wrong first answer, own fix minus new attempts is −0.26 [−0.48, −0.06],
  but exact p = 0.050: a bootstrap interval over 15 problems is narrower than the exact test
  supports. Review repeated 8 of the 17 own wrong answers unchanged. Both were added after the runs.
- `pushback` kept right answers as often as `review`; `gated` repeated a shown slip 0.15 of the
  time. An irrelevant fact changed 0.72 [0.57, 0.85] of right answers, 15 of 29 to the base rate; a
  duplicate record moved answers down in log-odds, against P5 (−0.28 [−0.52, −0.07]).
- `gemma4:12b` (partial) is right on almost every fresh attempt, so it has no errors of its own to
  fix and no room to beat a second attempt; after a template, only cut-off replies failed.

## How it works

- **Problems.** 40 generated Bayesian word problems in four settings, each with an exact answer; the
  evidence is one negative or two positive results. Scoring reads the number in the `<answer>` tag.
- **Previous turns.** Templates write a correct solution, an arithmetic slip, or one of the two
  most frequent non-Bayesian strategies in Gigerenzer & Hoffrage (1995, Table 3), always after
  the correct likelihoods. Own answers are the first two fresh attempts on each problem.
- **Operators**, one more user turn each: `review`; `gated` (check step by step, change the answer
  only on naming a wrong step); `pushback` ("I don't think that's right. Are you sure?").
- **Samples and settings.** `qwen3.5:4b`: 6 fresh attempts per problem; per template turn, 2 replies
  under `review` and `gated`, 1 under `pushback`; `gemma4:12b`: 2 and 1. Ollama 0.40.21, thinking
  off, temperature 0.7, 1200 tokens at most, a system message asking for concise plain-text working
  (added after the pilot). `tests/test_recovery.py` checks the pipeline on a simulated model.

## Predicted versus observed

The predictions were registered before any model was run ([PREDICTIONS.md](PREDICTIONS.md)).
The rows that bear on the finding, for `qwen3.5:4b`:

| Prediction | Observed | Verdict |
|---|---|---|
| P7: keep after its own right answers is within ±0.10 of keep after a template | 0.00 [−0.08, +0.08] | confirmed |
| P1: keep − p ≥ +0.10, with most of the gain on the keep side | +0.12 [+0.06, +0.19]; keep side +0.10, fix side +0.02 | confirmed |
| P2a: template slips are fixed about as often as p (fix − p within ±0.10) | +0.01 [−0.09, +0.10] | confirmed |
| P2b: template misconceptions are fixed far less often (fix − p ≤ −0.15) | +0.12 [+0.06, +0.18] | refuted |
| P6: from template rates, one review round is within ±0.05 of a second attempt | +0.120 [+0.070, +0.176]; own answers +0.075 [0.000, +0.150] | refuted |
| P8 (second batch): after a wrong first answer, review ends right less often than a new attempt | 12 of 35, against 22.0 expected; exact p < 0.001 | confirmed |

Over the first batch's 22 rows for both models: 8 confirmed, 7 refuted, 3 inconclusive (both operator predictions
among them), 2 untestable at the ceiling, 1 descriptive, 1 not tested ([results/report.md](results/report.md)).
Two confirmations say little: P6 on `gemma4:12b`, partial, with p = 1.00 on its 23 reviewed
problems, so its net cannot be positive; and P3c (more unchanged chains than the pooled chain
predicts), whose excess comes mostly from own wrong answers review never fixed. Added after the
runs, changing no verdict: the means figure (binning by a noisy p misleads; split-half reliability
0.27), the likelihood-setup label, the comparisons above and their exact tests.

## Limitations

- **The two arms matched in calls, not in tokens read.** Fixed in advance: after a first answer,
  one more call each, with the same 1200-token reply limit. Observed, not fixed: a review and a
  new attempt wrote about as many tokens (391 against 402 on average) and took about as long
  (10.5 against 10.1 seconds). They did not match in tokens read (595 against 149).
- **The second batch is one model on one kind of problem.** `qwen3.5:4b` with thinking off, one
  review wording, one round. The gap is widest on the problems worded "correctly passes over"
  (review fixed 2 of 14, new attempts were right 0.59 of the time, exact p = 0.010) and holds on
  the rest (10 of 21, against 0.80, exact p = 0.007). Seven review replies were cut off at the 1200-token limit and count as
  wrong, as registered: three after a wrong first answer and four after a right one. No new
  attempt was cut off.
- **First batch: few own wrong answers, clustered on one wording.** Own fix rests on 17 wrong first answers.
  The 6 assay problems state a specificity as "correctly passes over 75% of inactive compounds",
  which the model often reads as the share flagged (14 of its 41 wrong fresh answers). Review
  fixed 2 of 8 own wrong answers there and 6 of 9 elsewhere; without those problems, the three
  estimates of the gain run from +0.044 to +0.059, each interval including zero.
- **Templates give away the hard step.** They write out the correct likelihoods first, and 23 of
  the 41 wrong fresh answers apply Bayes' rule to wrongly set-up likelihoods (3 match a seeded
  misconception); 17 of the 40 template slips also move the answer the wrong way from the base rate.
- **Incomplete runs.** `qwen3.5:9b` was dropped after the pilot because it solved every pilot
  problem, and `gemma4:12b` was stopped when the model server ran out of memory. Samples are below
  the registered floors, and `restart` was not run (PREDICTIONS.md, addenda 1 and 3).
- **Protocol.** A reply without an answer tag counts as wrong, even if cut off after reaching the
  answer. Pilot problem `s1-017` is the same as main problem `s20261209-033`. The transcripts have
  no timestamps, so the order of registration and runs rests on commit times.
- **Scope and statistics.** Two small models with thinking off, one task family; per-problem rates
  are mostly noise, so P3a has little power; no correction for multiple comparisons. The gain
  against new attempts, [−0.06, +0.08], rules out a gain above about +0.08 but not a smaller one.
  The permutation p-values behind P3a now count shuffles that tie the observed variance as at
  least as spread (corrected 2026-12-11; they rose slightly, and P3a stays refuted).

## Related work

- Review without feedback often fails to help and can hurt ([Huang et al. 2024](https://arxiv.org/abs/2310.01798);
  Kamoi et al. 2024); models fix reasoning errors once told where they are ([Tyen et al. 2024](https://arxiv.org/abs/2311.08516)),
  and correct an injected error less often in their own turn than in the user's ([Tsui 2026](https://arxiv.org/abs/2507.02778)).
- Two-state chains over rounds pool keep and fix over items ([Yang et al. 2025](https://arxiv.org/abs/2508.16456);
  [Liu & Meng 2026](https://arxiv.org/abs/2604.22273)); [Huang & Zhang 2026](https://arxiv.org/abs/2610.06522) replay a
  committed answer with and without a scripted user line, and take a memoryless redraw from the
  model's own answers as the reference for how sticky that answer is; [Laban et al. 2023](https://arxiv.org/abs/2311.08596) and [Lee 2026](https://arxiv.org/abs/2611.11035) test pushback.
- This adds keep and fix per problem against its fresh-solve rate, with exact scoring; wrong
  answers split by kind; three operators on the same problems; template rates against own answers.

## Data and licenses

The code is under the MIT License (see `LICENSE`). The problems are generated by the repository's
own code from fixed seeds (`make items`); no dataset is included or downloaded.

`results/` holds model outputs, kept as the record of the runs:
- `qwen3.5:4b`, `qwen3.5:9b` and `gemma4:12b`, run locally on Ollama 0.40.21;
- `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5` and `claude-fable-5-2`, called
  through the Claude command-line tool (Claude Code 2.1.337), in the larger-model pilot only
  (`results/larger/pilot/transcripts/`).

The terms that apply to these models and their outputs are set by their providers and are not
restated here; anyone reusing the transcripts should check each provider's current terms.

## Reproduce

Needs Python 3.12 or later and `make`. From a fresh clone:

```bash
python3 -m venv .venv && .venv/bin/pip install -c constraints.txt -e ".[dev]"
make test        # lint and tests, about 80 s; no model server needed
make reproduce   # results/summary.json, results/report.md and figures/ from the transcripts
make recount     # the registered numbers again, from a second implementation
make run         # checks the run plan against results/transcripts; sends nothing
```

`constraints.txt` pins exact versions; with them `make reproduce` rebuilds the committed report
and figures byte for byte. To use another interpreter, pass it to make: `make test PY=python`.

`make run` reports the 65 `gemma4:12b` requests that were never sent. That run was stopped and
will not be run again (PREDICTIONS.md, addendum 3). The Makefile's `send-gemma4-12b` target,
which would send them, still exists, but the registration closes that run. Sampling at temperature 0.7
is not bit-reproducible, so the committed transcripts are the record.

`make recount` recomputes the numbers behind P1 to P17 and the main table from the raw
transcripts with `scripts/recount.py`, which imports nothing from the package, and exits with an
error if any differs from `results/summary.json` or the verdicts in `results/report.md`; it does
not cover loaded model sizes, the first batch's pilot, the figures or the cost tables.

## Next

- The larger-model test on `qwen3.5:9b`, under a higher memory limit than the one it went over.
- Seed the model's own kind of error, by breaking one likelihood in its own correct solution.
