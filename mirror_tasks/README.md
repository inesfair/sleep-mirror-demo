# Checkable sleep-staging tasks (proof of concept)

This folder turns the simulated annotation sessions into small questions with an
answer a computer can check, and scores some baselines on them. It is a first
version for the Project Mirror proof of concept.

## What a task is

**One task = one epoch that one annotator scored by hand**: every epoch YASA
flagged as uncertain, plus the confident YASA epochs the annotator chose to correct.

The model is told what was on the annotator's screen, as text, and must answer
the sleep stage of that epoch: W, N1, N2, N3 or R.

**The right answer is the BOAS 3-scorer consensus** (`stage_true`), not the
simulated annotator's label. The simulated annotator is wrong about 20% of the time,
so the reasoning in a task can point the wrong way. That is on purpose: it tests
whether the model checks the evidence or just copies the human.

Every epoch comes in two variants, so we can measure what the reasoning adds:

| variant | the model sees |
|---|---|
| `obs` | Patient age and sex. A table with the descriptors of the target epoch and 2 epochs on each side (band powers, spindles, slow waves, K-complexes, eye movements, chin EMG, arousal and artifact flags). YASA's stage and confidence for each row, plus YASA's probabilities for the target epoch. |
| `obs+trace` | The same, plus the annotator's think-aloud and tool use for that epoch, up to the moment they set the label. Every stage name in the speech is masked as `[STAGE]`. |

The model must end its reply with `<stage>X</stage>`. The reward is 1 if X equals the
consensus and 0 otherwise. A missing tag also scores 0. See `reward.py`.

Example (`obs+trace`, abbreviated):

```
TARGET epoch: 594 (onset 17820 s) - flagged by YASA as uncertain.
| epoch | YASA (conf) | delta% | theta% | alpha% | ... | EMG | arous | artifact |
| 593 | W (0.93) | 49 | 20 | 10 | ... | 10.7 | 0 | electrode_pop |
| **TARGET** | W (0.49) | 40 | 16 | 24 | ... | 3.1 | 0 | none |
...
The scorer's notes for this epoch, in order, up to the moment they chose a label:
- zooms to a 120 s window
- says: "eh, i zoom out, it's well, better with the context."
- looks at PSG_EMG for 7 s
- says: "i can't be completely sure, but the majority cioè of the evidence diciamo, points to [STAGE],"
```

## Files

| file | what it does |
|---|---|
| `build_tasks.py` | Builds the tasks from `data/` and writes them to `out/`. Uses only the Python standard library and takes a few seconds. |
| `reward.py` | The automatic check. |
| `baselines.py` | Scores YASA, the simulated annotator, "always N2" and a small feature model. It can also score LLM prediction files. Writes `out/baselines.md`. Needs scikit-learn. |
| `run_llm.py` | Runs any model behind an OpenAI-compatible API (OpenAI, OpenRouter, Prime Intellect, a local vLLM or Ollama) on the tasks. A rerun resumes where it stopped. |
| `environment/` | The same tasks as a Prime Intellect / `verifiers` taskset, for the Environments Hub and GRPO training with prime-rl. |
| `out/eval_small.jsonl` | A fixed evaluation set: 125 flagged test epochs, up to 30 per stage, in both variants (250 tasks). |
| `out/tasks_all.jsonl` | All tasks: 4,838 epochs, so 9,676 tasks. This file is not committed, so rebuild it with `build_tasks.py`. |

```bash
python3 mirror_tasks/build_tasks.py
pip install scikit-learn && python3 mirror_tasks/baselines.py
OPENAI_API_KEY=... OPENAI_BASE_URL=... python3 mirror_tasks/run_llm.py --model <model>
python3 mirror_tasks/baselines.py --preds mirror_tasks/out/preds_<model>.jsonl
```

Each task is one JSON line: `id`, `split`, `variant`, `prompt` (chat messages),
`answer` and `info`. `info` holds the annotator, night, epoch, flag, YASA stage and
confidence, and the annotator's own label. This is the usual prompt/answer layout,
so it also loads into TRL or `datasets` without changes.

## Baselines (first results)

All numbers are on held-out nights. Full tables are in `out/baselines.md`.

**Balanced accuracy** is the average of the per-stage hit rates. It is the number
to watch: 77% of the flagged test epochs are N2, so answering "N2" every time
already gets 77% plain accuracy.

| system | test flagged: accuracy | test flagged: balanced acc | eval_small: accuracy | eval_small: balanced acc |
|---|---|---|---|---|
| YASA (its top stage) | 0.54 | 0.72 | 0.67 | 0.73 |
| Simulated annotator's own label | 0.78 | 0.83 | 0.80 | 0.83 |
| Always N2 | 0.77 | 0.20 | 0.24 | 0.20 |
| Feature model (gradient-boosted trees on the same numbers, trained on train nights) | 0.83 | 0.48 | 0.56 | 0.47 |
| Off-the-shelf LLM | *not run yet: needs an API key, see below* | | | |

What these numbers say:

- **YASA is right only about half the time on the epochs it flags.** That is expected, since those are its uncertain cases.
- **The simulated human beats YASA by about 10 points** of balanced accuracy, and that is the gap the co-pilot should close.
- **The descriptor numbers alone are weak evidence.** A model trained on them reaches high plain accuracy by leaning on N2, but almost never gets W or N3 right. So an LLM that only sees the `obs` table should struggle, and the interesting comparison is `obs` against `obs+trace`.

## Design choices and guesses

- **Epoch of the speech (guess).** Speech is not tagged with an epoch. We use the epoch of the last `goto_epoch`, `next_flagged` or `pan` before it. If an epoch was visited several times, only the last visit that set its label is used.
- **Cut point.** The trace stops at the first `set_label` of that visit. Comments, undos and corrections after the label are left out, because they usually repeat the answer.
- **Masking.** Stage names are masked with regular expressions, which cover ASR spellings ("n to", "and three"), fillers inside a name ("stage okay two") and synonyms ("slow wave sleep"). Plural "REMs" (eye movements, an observation) is kept. A spot check of the remaining text found no stage names, but a regex will miss some.
- **The trace still hints at the answer.** Observations such as "vertex waves, so [STAGE]" or "low chin, sawtooth" point strongly to a stage. That is real reasoning, not a leak, but it means `obs+trace` is partly a reading-comprehension test.
- **Splits are by night.** The 3 shared nights scored by all 5 annotators are the test set, so each test epoch has 5 different traces. sub-9, sub-28 and sub-47 are dev, and the other 14 nights are train.
- **Disconnection epochs.** Epochs where the consensus is a disconnection are dropped (there were none among the hand-scored epochs).
- **The reward has no partial credit.** N1 instead of N2 scores 0. A softer reward is a later option, for example one weighted by how often human experts confuse the two stages.
- **The model sees neighbours' YASA labels, never their consensus labels.** That matches what the hypnogram shows on screen.

## Things to know before trusting the numbers

1. **Corrected (unflagged) epochs give the answer away.** The simulated annotators only correct confident YASA epochs when YASA is actually wrong: YASA scores 0% on them. So the existence of such a task tells the model "not YASA's stage". `eval_small` is therefore flagged-only. The real study will have a weaker version of the same bias, so it should be logged.
2. **N3 is almost missing.** It appears in 48 of 4,838 epochs, and only 5 flagged test epochs are N3, so N3 recall numbers mean little.
3. **The annotators are simulated from the consensus.** Their accuracy and the content of their speech are generated with knowledge of the right answer (see the repo README). Results on `obs+trace` will look better here than with real experts.
4. **The LLM sees numbers, not the signal.** The annotator saw the waveforms. A later version could give the model the same tools as the human (`measure`, `zoom`, ...) and grade the final label: a multi-turn environment.

## Next steps

- Run 1 or 2 off-the-shelf models with `run_llm.py`, for example a small Qwen model (the kind you would fine-tune) and one frontier model. Compare `obs` with `obs+trace`, and check `agrees_with_annotator` to see whether models copy human errors.
- Train with GRPO on the train split through `environment/`, then evaluate on test.
