# Checkable sleep-staging questions (proof of concept)

This folder turns the 20 demo nights into exam questions whose answer a computer can
check, and scores some reference baselines on them. It follows the short version of
the Project Mirror plan: one epoch per question, 3 minutes of context on each side,
and points for the right stage.

**New here? Read [WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) first.** It follows one real
question from what the model sees, through an answer, to its score.

## What a question is

**One question = one epoch** (30 seconds of sleep). The model must give the stage of
that epoch, W, N1, N2, N3 or R, together with its reasons.

The model sees:

- the target epoch and **3 minutes on each side** (6 epochs before and 6 after, 13
  rows in all). Near the start or end of a night there is less context, and the
  question says so. That happens in 49 of the 4,522 questions.
- **the time of night**, as a clock time and as the time since lights off.
- the patient's age and sex.
- **YASA's pre-score for the target epoch only**, which is what a scorer sees on screen.
- for every epoch, numbers computed from the real signal: band powers, spindles,
  K-complexes, slow waves, eye movements, chin muscle activity, arousal and
  artifact flags.

**The model never sees a label for any other epoch**, neither the experts' labels nor
YASA's. 82% of flagged epochs have the same stage as the epoch before, so seeing a
neighbour's label would almost give the answer away (table at the end of
`out/baselines.md`).

**The right answer** is the label the 3 BOAS experts agreed on (the consensus).

**The answer format** is a few bullet points of reasons, then `<stage>X</stage>`.

**Scoring** gives 1 point for the right stage and 0 otherwise, which is RLVR (see
`reward.py`). A missing `<stage>` tag scores 0. Points for good reasons (RAR) come
later: they depend on cleaning and grouping the expert speech, which is separate
work. For now the scorer only records whether the model wrote any reasons.

## Two sets

| set | which epochs | questions |
|---|---|---|
| **hard** | every epoch YASA flagged as uncertain (confidence below 0.60) | 2,261 |
| **easy** | a random sample of unflagged epochs, as many per night as that night has flagged ones | 2,261 |

**The easy set is drawn at random, on purpose.** It does not use the unflagged epochs
the annotators chose to correct, because those give the answer away: the simulated
annotators only correct YASA where it is really wrong, so "an annotator touched this"
means "YASA's stage is wrong". A random sample has no such hint. In the real study,
the plan has experts score a sample of unflagged epochs and say why. That would give
an easy set with expert reasoning too.

**What the experts did is stored, but never shown to the model.** Every hard question
keeps each simulated expert's label and what they did and said on that epoch, up to
the moment they set the label, as raw transcript in `info.experts`. This is the
material for copying (SFT) and for the reasons checklist (RAR) later.

## Splits

Splits are by whole night, so questions from the same night never end up on both
sides.

| split | nights | hard questions | easy questions |
|---|---|---|---|
| test | sub-16, sub-40, sub-119 (the 3 nights all 5 experts scored) | 312 | 312 |
| dev (for tuning) | sub-9, sub-28, sub-47 | 271 | 271 |
| train | the other 14 | 1,678 | 1,678 |

`out/eval_small.jsonl` is a small fixed set for testing LLMs from the test nights:
89 hard questions (up to 30 per stage, so N2 does not swamp the rest) and 60 easy ones.

## Baselines

All numbers come from `out/baselines.md`, on the test nights. **Balanced accuracy** is
the average of the per-stage hit rates, so every stage counts equally. It is the main
number because 77% of flagged test epochs are N2.

| system | hard set: balanced acc | hard set: accuracy | easy set: balanced acc | easy set: accuracy |
|---|---|---|---|---|
| Simulated experts' own labels | 0.83 | 0.78 | not reviewed | not reviewed |
| YASA (its pre-score) | 0.72 | 0.54 | 0.85 | 0.77 |
| Feature model (trees on the same numbers, trained on the train nights) | 0.45 | 0.77 | 0.69 | 0.90 |
| Always "N2" | 0.20 | 0.77 | 0.20 | 0.60 |
| Off-the-shelf LLM | *needs an API key* | | | |

What this shows:

- **Unclear epochs are hard for everyone.** YASA gets just over half of its flagged epochs right, and the simulated experts close part of that gap.
- **On the easy set YASA is much better**, which is what makes it a gentler starting point for training.
- **The numbers alone are thin evidence.** The feature model sees exactly what the LLM sees and scores high plain accuracy by leaning on N2, but its balanced accuracy on the hard set (0.45) is far below YASA's. The LLM has to beat this.
- **The test nights hold only 1 flagged N3 epoch**, so N3 recall on the test set means nothing. The data has 41 flagged N3 epochs in all.

## Files

| file | what it does |
|---|---|
| `WORKED_EXAMPLE.md` | One question from start to finish. |
| `build_tasks.py` | Builds the questions from `data/` and writes them to `out/`. Uses only the Python standard library and runs in a few seconds. |
| `reward.py` | The automatic check: the stage reward, plus a "wrote reasons" format check. |
| `baselines.py` | Scores the baselines and any LLM prediction files, and writes `out/baselines.md`. Needs scikit-learn. |
| `run_llm.py` | Runs any model behind an OpenAI-compatible API on the questions: OpenAI, OpenRouter, Prime Intellect, Nebius, or a vLLM server on the lab's GPUs. A rerun resumes where it stopped. |
| `environment/` | The same questions as a `verifiers` taskset, for GRPO training with prime-rl. It can run on the lab's own GPUs. The JSONL files also work as they are with other trainers, such as TRL's GRPOTrainer with `reward.stage_reward` as the reward function. |
| `out/eval_small.jsonl` | The small evaluation set: 149 questions. |
| `out/tasks_all.jsonl` | All 4,522 questions. This file is not committed, so rebuild it with `build_tasks.py`. |

```bash
python3 mirror_tasks/build_tasks.py                       # build the questions
pip install scikit-learn && python3 mirror_tasks/baselines.py
OPENAI_API_KEY=... OPENAI_BASE_URL=... python3 mirror_tasks/run_llm.py --model <model>
python3 mirror_tasks/baselines.py --preds mirror_tasks/out/preds_<model>.jsonl
```

Each question is one JSON line with these fields: `id`, `split`, `set`, `prompt` (chat
messages), `answer` and `info`. `info` holds the night, epoch, clock time, how much
context the question has, YASA's stage and confidence, and the experts' labels and notes.

## Design choices and guesses

- **3 minutes on each side** comes from the plan. In the demo nights, the key sign for a flagged N2 or REM epoch lies within 3 minutes 97% of the time. Nico still has to confirm it.
- **No YASA labels for the neighbouring epochs, only for the target.** Copying the previous epoch's YASA stage would score 0.49 balanced accuracy on the flagged epochs, so this is a weaker shortcut than the consensus labels, but still one. It is an easy switch if Nico wants the full YASA hypnogram shown.
- **Time of night is a clock time.** It is computed from lights-off plus the time since the recording started, because BOAS recordings start at lights off.
- **The signal is given as numbers, not waveforms.** A text model cannot read raw signal. OpenTSLM could take the signal itself later. Several columns are rough heuristics (K-complex, vertex, sawtooth, slow eye movements, arousal, artifact).
- **Size of the easy set:** as many epochs per night as that night has flagged ones (seeded, so it can be rebuilt).
- **Expert notes** run from the moment the expert opened the epoch to the moment they set its label. Speech is not tagged with an epoch, so it is assigned to the epoch on screen at the time.
- **Epochs where the consensus is "disconnection"** (47 in all) are left out.
- **Missing age:** sub-16 has no age in BOAS, so its questions now say "age not recorded" (this used to print "None-year-old").

## Limits

1. **The experts are simulated.** Their labels and speech are generated with knowledge of the right answer, so their scores and notes are better behaved than real ones will be.
2. **The test set is small:** 3 nights, with almost no flagged N3.
3. **No LLM has been tested yet.** `run_llm.py` is ready and needs an API key, from Prime Intellect, or from Nebius through Kevin.
