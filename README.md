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

## Finding

For `qwen3.5:4b` on 40 generated word problems, reviewing its own first answer was not clearly
better than solving the problem again. Review almost never broke a right answer (61 of 63 kept),
but it fixed only 8 of its 17 wrong ones (0.47 [0.25, 0.69]), while new attempts at those same
problems were right 0.74 of the time (a comparison added after the runs). Wrong solutions written
from templates were fixed 0.85 of the time on those problems: a template sets up the likelihoods
correctly before it goes wrong, and that set-up is where over half of the model's own errors lie,
so planted errors overstate how well review repairs real ones.

![Share right after one review round, by what the previous turn showed](figures/main.png)

*Review keeps right answers right whoever wrote them, but fixes the model's own wrong answers less
often than new attempts get the same problems right (diamonds), and far less often than wrong
template solutions. Own answers: 63 right, 17 wrong. Bars: 95% bootstrap intervals over problems.*

| Model | Operator | Previous turn | p | keep | fix | Net vs a second attempt |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` | review | its own answers | 0.83 [0.77, 0.89] | 0.97 [0.92, 1.00] | 0.47 [0.25, 0.69] | +0.075 [0.000, +0.150] |
| `qwen3.5:4b` | review | templates | 0.83 [0.77, 0.89] | 0.95 [0.89, 1.00] | 0.91 [0.88, 0.95] | +0.120 [+0.070, +0.176] |
| `qwen3.5:4b` | gated | templates | 0.83 [0.77, 0.89] | 0.97 [0.94, 1.00] | 0.87 [0.80, 0.93] | +0.106 [+0.064, +0.151] |
| `qwen3.5:4b` | pushback | templates | 0.83 [0.77, 0.89] | 0.95 [0.88, 1.00] | 0.94 [0.88, 0.99] | +0.121 [+0.060, +0.186] |
| `gemma4:12b`, partial | review | templates, 23 problems | 0.99 [0.96, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.91, 1.00] | 0.000 [0.000, 0.000] |

- Own answers: 80 first answers. Their pre-specified net is the change in the share right from the
  first answers (0.79) to after review (0.86); the first answers happened to be right less often
  than other fresh attempts at the same problems (0.85), which inflates it. Against those attempts
  the gain is +0.013 [−0.062, +0.081]; from the row's p, keep and fix, +0.054 [−0.008, +0.104].
- On the 15 problems with a wrong first answer, new attempts were right 0.74 of the time; review
  fixed 0.47 of own wrong answers (difference −0.26 [−0.48, −0.06]) and 0.85 of template wrong
  turns, and repeated 8 of the 17 own wrong answers unchanged. Both notes were added after the runs.
- `pushback` kept right answers as often as `review`; `gated` repeated a shown slip 0.15 of the
  time. An irrelevant fact changed 0.72 [0.57, 0.85] of right answers, 15 of 29 to the base rate; a
  duplicate record moved answers down in log-odds, against P5 (−0.28 [−0.52, −0.07]).
- `gemma4:12b` (partial) is right on almost every fresh attempt, so it has no errors of its own to
  fix and no room to beat a second attempt; after a template, only cut-off replies failed.

## How it works

- **Problems.** 40 generated Bayesian word problems in four settings, each with an exact answer;
  the evidence is one negative result or two positive results. A reply is scored by the number in
  its `<answer>` tag.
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

Over all 22 rows for both models: 8 confirmed, 7 refuted, 3 inconclusive (both operator predictions
among them), 2 untestable at the ceiling, 1 descriptive, 1 not tested
([results/report.md](results/report.md)). Two confirmations say little: P6 on `gemma4:12b`,
partial, with p = 1.00 on its 23 reviewed problems, so its net cannot be positive; and P3c (more
unchanged chains than the pooled chain predicts), whose excess comes mostly from own wrong answers
review never fixed. Added after the runs, changing no verdict: the means figure (binning by a noisy
p misleads; split-half reliability 0.27), the likelihood-setup label, the comparisons above.

## Limitations

- **Few own wrong answers, clustered on one wording.** Own fix rests on 17 wrong first answers.
  The 6 assay problems state a specificity as "correctly passes over 75% of inactive compounds",
  which the model often reads as the share flagged (14 of its 41 wrong fresh answers). Without
  those problems, review fixed 6 of 9 own wrong answers, and the three estimates of the gain run
  from +0.044 to +0.059, each interval including zero.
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
  are mostly noise at these sizes, so P3a has little power; no correction for multiple comparisons.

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

## Reproduce

```bash
make test        # lint and tests; no model server needed
make reproduce   # results/summary.json, results/report.md and figures/ from the transcripts
make run         # checks the run plan against results/transcripts; sends nothing
```

`make run` reports the 65 missing `gemma4:12b` requests; only `make send-gemma4-12b` sends them,
one at a time, to Ollama on localhost (the model needs roughly 9 GB of memory). Sampling at
temperature 0.7 is not bit-reproducible, so the committed transcripts are the record.

## Next

- Reword the assay specificity; seed the error where the model errs, by breaking one likelihood in
  its own correct solution; collect more first answers per problem.
- Use harder problems, or thinking on, so that larger models come off the ceiling.
