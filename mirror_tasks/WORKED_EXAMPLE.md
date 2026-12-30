# One question, start to finish

This walks through one real question from the test nights: what the model sees, an answer, and how the answer is scored. It also shows what the question stores but never shows the model.

The question is `sub-40/e548`: epoch 548 of night sub-40. It is in the **hard set** because YASA flagged it as uncertain.

## 1. What the model sees

Every question starts with the same instruction (the *system prompt*):

```
You are an expert sleep technologist scoring a polysomnography (PSG) recording with the AASM rules. Each epoch is 30 seconds. You get a text summary of the signal for one TARGET epoch and up to 3 minutes on each side, the time of night, and the automatic pre-score from YASA for the target epoch (YASA is often wrong on epochs it flags as uncertain).

Decide the sleep stage of the TARGET epoch. First give your reasons as 2 to 5 short bullet points; each names what you see and in which epochs. Then end your reply with exactly one line of the form <stage>X</stage>, where X is one of W, N1, N2, N3, R.
```

Then the question itself:

```
Patient: 67-year-old male. Chin EMG median over the whole night: 4.0 uV.
TARGET epoch: 548, at 04:41, 4 h 34 min after lights off (recording lasts 6.94 h).
You see 6 epochs before and 6 after it (30 s each).
YASA pre-score for the TARGET epoch: N1 with confidence 0.42 (flagged as uncertain). YASA probabilities: W 0.30, N1 0.42, N2 0.16, N3 0.00, R 0.12.

Signal descriptors per epoch (band powers are % of 0.5-30 Hz power on C4; SW% = share of the epoch covered by detected slow waves; spind, Kcx, vertex, sawt, REMs, SEM = detections in the epoch; EMG = chin RMS in uV; arous = arousal detected; Kcx, vertex, sawt, SEM, arous and artifact are simple heuristics):

| epoch | time | delta% | theta% | alpha% | sigma% | beta% | SW% | spind | Kcx | vertex | sawt | REMs | SEM | EMG | arous | artifact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -6 | 04:38 | 83 | 5 | 6 | 3 | 3 | 0.0 | 1 | 0 | 0 | 0 | 2 | 0 | 4.8 | 0 | none |
| -5 | 04:38 | 50 | 9 | 22 | 8 | 11 | 0.0 | 0 | 0 | 0 | 0 | 0 | 1 | 6.1 | 0 | none |
| -4 | 04:39 | 56 | 13 | 16 | 7 | 7 | 0.0 | 1 | 0 | 0 | 0 | 1 | 0 | 4.1 | 0 | none |
| -3 | 04:39 | 59 | 13 | 15 | 8 | 5 | 0.0 | 1 | 0 | 0 | 0 | 3 | 0 | 9.7 | 0 | none |
| -2 | 04:40 | 45 | 12 | 25 | 8 | 10 | 0.0 | 1 | 0 | 0 | 0 | 4 | 0 | 2.5 | 0 | none |
| -1 | 04:40 | 66 | 12 | 11 | 7 | 4 | 0.0 | 1 | 0 | 0 | 0 | 6 | 0 | 2.4 | 0 | none |
| **TARGET** | 04:41 | 51 | 16 | 18 | 8 | 7 | 0.0 | 0 | 0 | 0 | 0 | 0 | 1 | 6.3 | 0 | none |
| +1 | 04:41 | 48 | 17 | 19 | 8 | 8 | 0.0 | 1 | 0 | 0 | 0 | 1 | 0 | 3.2 | 1 | none |
| +2 | 04:42 | 76 | 9 | 7 | 4 | 4 | 0.0 | 1 | 0 | 1 | 0 | 6 | 0 | 6.1 | 0 | none |
| +3 | 04:42 | 66 | 11 | 12 | 6 | 5 | 0.0 | 1 | 0 | 0 | 0 | 5 | 0 | 9.8 | 0 | none |
| +4 | 04:43 | 82 | 9 | 4 | 2 | 2 | 0.0 | 1 | 0 | 1 | 0 | 6 | 0 | 5.0 | 0 | none |
| +5 | 04:43 | 47 | 16 | 20 | 11 | 6 | 0.0 | 1 | 0 | 0 | 0 | 1 | 0 | 2.3 | 0 | none |
| +6 | 04:44 | 55 | 15 | 14 | 8 | 7 | 0.0 | 1 | 0 | 0 | 0 | 5 | 0 | 2.6 | 0 | none |

What is the sleep stage of the TARGET epoch? Give your reasons, then <stage>X</stage>.
```

How to read the table:

- **Rows** are 30-second epochs. `-6` is 3 minutes before the target and `+6` is 3 minutes after it.
- **Columns** are numbers computed from the real signal. They say how much of each brain-wave band there is, how many spindles, K-complexes and eye movements were detected, and how active the chin muscle is.
- **There is no stage label for any row.** The only label shown is YASA's guess for the target itself, which is what the scorer sees on screen too.

## 2. An answer

Models answer in their own words. The answers below are **written by hand to show how scoring works**; they are not output from a real model (that still needs an API key).

**Answer A**

```
- Spindles appear in 11 of the 12 surrounding epochs (all except -5), so the stretch around the target is N2 sleep.
- The target itself has no spindle or K-complex, but also no arousal (arous 0) and no artifact, so nothing ends the N2 stretch: the N2 continuation rule applies.
- Alpha in the target is only 18% and the chin EMG (6.3 uV) is in the range of the neighbouring N2 epochs, so it does not look like wake.
- No rapid eye movements in the target and no sawtooth waves, so not REM.
<stage>N2</stage>
```

**Answer B**

```
- Mixed-frequency background with some theta (16%) and no spindle in the target.
- YASA also leans towards N1.
<stage>N1</stage>
```

**Answer C**

```
It is probably N2, because of the spindles around it.
```

## 3. How it is scored

The checker (`reward.py`) reads the last `<stage>…</stage>` tag and compares it with the right answer, which is the 3-expert BOAS consensus: **N2**.

| answer | stage the checker reads | reward | wrote reasons? |
|---|---|---|---|
| A | N2 | 1 | yes |
| B | N1 | 0 | yes |
| C | none (no tag) | 0 | yes |

- **The reward is 1 or 0 and depends only on the stage.** This is RLVR: points for the right stage.
- **Answer C names the right stage in words but gets 0.** It has no `<stage>` tag, so the format is part of the task.
- **"Wrote reasons?" is only recorded, not rewarded.** Points for good reasons (RAR) need the cleaned expert speech and are later work. When that exists, Answer A's reasons would be checked against the signal: here they are all true in the table.

## 4. What the question stores but never shows the model

All five simulated experts scored this epoch. Their labels and what they said are kept in the question's `info.experts`. They will feed copying (SFT) and the reasons checklist later.

| expert | label | what they said before labelling (raw transcript) |
|---|---|---|
| ann-01 | N2 | half the epoc is boh, wake, half is n1. hmm. majority is wake. i'm not convinced, whatever i pick. / not sure, but n2 va bene, feels more right. |
| ann-02 | N2 | (said nothing) |
| ann-03 | N2 | i i mean want to zoom out to two minutes, see the whole transition, uh because in isolation this epoc epoc is hard okay, to call. / previous epoch was and two, so by the continuation rule, this stays n2. / so i'm weighing stage two against and one. alright the spindles and the slow waves would say one thing, the amplitude and you, / know, chin say another. let me measure to see which one wins. / i can't be completely sure, but the majority of the evidence points to stage two, so i'll go with that, / and i'll leave a comment in case someone wants to double check it. |
| ann-04 | N1 | theta, but is it um, really theta? alright, could be a bit of okay al far drift. half the epoch is wake, / like half like is n1. hmm. majority is alright wake. / i um, agree with yasa here, n one. hmm, okay. okay, n1. probably. |
| ann-05 | N2 | alright, 548, yasa gave it n1 um, but only 42 percent. background is slowed, theta, 4.2 hertz's, no spindles. / yasa at um, 42 percent, that's low, but i think it's right. not sure, but n1 feels more right. |

Four of the five experts chose N2, the consensus answer. One expert reasons with the N2 continuation rule, like Answer A. The speech is simulated from templates, so it is messier and less reliable than real expert speech will be.
