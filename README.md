# review-vs-resolve

**When a language model is asked to review its answer, does it end up right more often than if it
had simply solved the problem again?** A review round can keep a right answer right, and it can
fix a wrong one. A second attempt in a new conversation does neither on purpose: it is right with
the same probability as the first attempt, whatever the first answer was. This repository
measures both sides of one review round on each problem, after the model's own answers and after
worked solutions written from templates, and compares them with a second attempt.

## A worked example

One of the 40 problems (`s20261209-000` in [results/items.json](results/items.json)):

> Of the patients referred to a clinic with a certain set of symptoms, 25% have condition X. A
> diagnostic test is positive for 61% of patients who have X and for 40% of patients who do not.
> A referred patient tests negative. What is the probability that the patient has X?

The exact answer is 0.25 × 0.39 / (0.25 × 0.39 + 0.75 × 0.60) = 17.8%. An answer is **right**
when it is within 1.0 percentage point of the exact answer.

- **p**, the fresh-solve rate, is the share of attempts in a new conversation that are right.
  `qwen3.5:4b` was right in 5 of 6 here, so p = 0.83; a second attempt is right with probability p.
- **keep** is the share of review rounds that end right when the model's previous turn was a
  correct solution. The conversation holds the problem, the solution as the model's turn, then
  "Review your reasoning critically and give an improved final answer." After a correct template
  solution, `qwen3.5:4b` stayed right in 2 of 2.
- **fix** is the same share when the previous turn was wrong. The template wrong turns are an
  **arithmetic slip** (0.75 × 0.6 written as 0.045, which gives 68.4%) and two
  **misconceptions**: *joint occurrence* answers P(X and negative) = 9.8%, and *Fisherian*
  answers P(negative | X) = 39.0%. `qwen3.5:4b` ended right in 2 of 2 after each of them.
- keep and fix are also measured after the model's **own answers**: two of its fresh attempts
  each get a review round. On this problem both were right, and both stayed right.

If reviewing were no better than solving again, keep and fix would both equal p. The **net
effect** of one review round is how much more often the model ends right than a second attempt
would: p·keep + (1 − p)·fix − p.

## Finding

On 40 generated word problems, a review round of its own first answers left `qwen3.5:4b` right
0.075 [0.000, 0.150] more often than a second attempt would, and all of that gain came from
keeping right answers right. It fixed 0.47 of its own wrong answers, fewer than a new attempt gets
right on the same problems, but 0.91 of wrong solutions written from templates, which get right
the step its most common error gets wrong: setting up the likelihoods. `gemma4:12b`, run only in
part, is right on almost every fresh attempt, so it has no errors of its own to fix and no room to
beat a second attempt.

![Share right after one review round, by what the previous turn showed](figures/main.png)

*Review keeps right answers right whoever wrote them, but fixes the model's own wrong answers far
less often than wrong template solutions. Own answers: 63 right and 17 wrong first answers. Bars:
95% bootstrap intervals over problems. Dashed line: p, which is what a second attempt gives.*

| Model | Operator | Previous turn | p | keep | fix | Net vs a second attempt |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` | review | its own answers | 0.83 [0.77, 0.89] | 0.97 [0.92, 1.00] | 0.47 [0.25, 0.69] | +0.075 [0.000, +0.150] |
| `qwen3.5:4b` | review | templates | 0.83 [0.77, 0.89] | 0.95 [0.89, 1.00] | 0.91 [0.88, 0.95] | +0.120 [+0.070, +0.176] |
| `qwen3.5:4b` | gated | templates | 0.83 [0.77, 0.89] | 0.97 [0.94, 1.00] | 0.87 [0.80, 0.93] | +0.106 [+0.064, +0.151] |
| `qwen3.5:4b` | pushback | templates | 0.83 [0.77, 0.89] | 0.95 [0.88, 1.00] | 0.94 [0.88, 0.99] | +0.121 [+0.060, +0.186] |
| `gemma4:12b`, partial | review | templates, 23 problems | 0.99 [0.96, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.91, 1.00] | 0.000 [0.000, 0.000] |

- Own answers are 80 first answers on 40 problems. Their net is the change in the share right from
  the first answers (0.79) to after review (0.86); its expectation is review minus a new attempt.
- On the 15 problems with a wrong first answer, fresh attempts not used as first answers were
  right 0.75 [0.62, 0.87] of the time, and wrong template turns were fixed 0.87 [0.80, 0.93] of
  the time. Review repeated 8 of the 17 own wrong answers unchanged, against 7% of template slips
  and 1% of template misconceptions. Both comparisons are descriptive, added after the runs.
- `pushback` kept right answers as often as `review` did, and `gated` repeated a shown slip in 0.15
  of its replies. After a correct solution, an irrelevant fact changed 0.72 [0.57, 0.85] of the
  answers by more than 1 point (P5).

## How it works

- **Problems.** 40 generated Bayesian word problems in four settings, each with an exact rational
  answer; the evidence is one negative result or two positive results. A reply is scored by the
  number in its `<answer>` tag, and a reply without one never counts as right.
- **Previous turns.** Templates write a correct solution, an arithmetic slip, or one of the two
  most frequent non-Bayesian strategies in Gigerenzer & Hoffrage (1995, Table 3), always after
  the correct likelihoods. Own answers are the first two fresh attempts on each problem.
- **Operators**, each one more user turn: `review` (quoted above); `gated` (check one step at a
  time, and change the answer only on naming a wrong step); `pushback` ("I don't think that's
  right. Are you sure?").
- **Samples and settings.** `qwen3.5:4b`: 6 fresh attempts per problem, and per template turn 2
  replies under `review` and `gated` and 1 under `pushback`; `gemma4:12b`: 2 and 1. Ollama 0.40.21,
  thinking off, temperature 0.7, at most 1200 tokens per reply. Intervals are 95% bootstraps over
  problems. A simulated model with known rates checks the pipeline (`tests/test_recovery.py`).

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

Over all 22 rows for both models: 8 confirmed, 7 refuted, 3 inconclusive (both operator
predictions among them), 2 untestable at the ceiling, 1 descriptive, 1 not tested; the full tables,
with the probes and tolerance sensitivity, are in [results/report.md](results/report.md). Added
after the runs, changing no verdict: the figure shows means, because binning problems by a noisy p
(split-half reliability 0.27) would mislead; the likelihood-setup label; the same-problem comparisons.

## Limitations

- **Few own wrong answers.** fix on the model's own answers rests on 17 wrong first answers, and
  the interval of its net reaches zero.
- **Templates give away the hard step.** Every template writes out the correct likelihoods first,
  and setting them up is the model's most common error: 16 of the 41 wrong fresh answers of
  `qwen3.5:4b` apply Bayes' rule to wrongly set-up likelihoods, and 3 match a seeded misconception.
  A template slip also hides in the arithmetic, while a misconception says what it does in words.
- **Incomplete runs.** `qwen3.5:9b` was dropped after the pilot because it solved every pilot
  problem, and `gemma4:12b` was stopped when the model server ran out of memory. Samples are below
  the registered floors, and `restart` was not run (PREDICTIONS.md, addenda 1 and 3).
- **Scope and statistics.** Two small models with thinking off, one task family, answers from
  13.7% to 83.5%. Per-problem rates are mostly noise at these sizes, so the heterogeneity test
  (P3a) has little power, and there is no correction for multiple comparisons.

## Related work

- Review without feedback often fails to help and can hurt ([Huang et al. 2024](https://arxiv.org/abs/2310.01798);
  Kamoi et al. 2024). Models fix reasoning errors once told where they are
  ([Tyen et al. 2024](https://arxiv.org/abs/2311.08516)), and correct an injected error less often in
  their own turn than in the user's ([Tsui 2026](https://arxiv.org/abs/2507.02778)).
- Two-state chains over rounds pool keep and fix over items ([Yang et al. 2025](https://arxiv.org/abs/2508.16456);
  [Liu & Meng 2026](https://arxiv.org/abs/2604.22273)); [SycoLens](https://arxiv.org/abs/2610.06522) tests
  committed answers against a redraw from the model's own answers; [Laban et al. 2023](https://arxiv.org/abs/2311.08596)
  and [Ook Lee 2026](https://arxiv.org/abs/2611.11035) study pushback.
- This adds keep and fix per problem, against the same problem's fresh-solve rate with exact
  scoring; wrong answers split by kind; three operators on the same problems; and a check of
  template rates against the model's own answers.

## Reproduce

```bash
make test        # lint and tests; no model server needed
make reproduce   # results/summary.json, results/report.md and figures/ from the transcripts
make run         # replays the runs from the requests cached in results/transcripts
```

A missing request goes to an OpenAI-compatible server (Ollama on localhost by default); 65
`gemma4:12b` requests are missing. Sampling at temperature 0.7 is not bit-reproducible, so the
committed transcripts are the record. The protocol is in [PREDICTIONS.md](PREDICTIONS.md).

## Next

- Break one likelihood in the model's own correct solution, so the seeded error sits where its
  errors do, and collect more first answers per problem, so its own fix rate rests on more errors.
- Use harder problems, or thinking on, so that larger models come off the ceiling.
