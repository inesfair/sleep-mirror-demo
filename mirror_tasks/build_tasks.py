#!/usr/bin/env python3
"""Turn the 20 demo nights into sleep-staging questions with a checkable answer.

One question = one epoch. The model sees that epoch plus 3 minutes on each side
(6 epochs before, 6 after; fewer at the start and end of the night), the time of
night, and YASA's pre-score for the target epoch only. It must give its reasons and
the stage. The stage is checked against the 3-scorer BOAS consensus (`stage_true`).
The model never sees any expert or consensus label, for any epoch.

Two sets:
  hard  every epoch YASA flagged as uncertain (confidence < 0.60)
  easy  a random sample of unflagged epochs, the same number per night as flagged.
        Random, NOT the unflagged epochs annotators chose to correct: those give
        the answer away (the simulated annotators only correct real YASA errors).

What the simulated experts did and said on each flagged epoch is stored in the
task's `info.experts` (raw, unmasked): material for SFT and for the reasons rubric
later. It is never part of the prompt.

Design choices are marked "CHOICE:" in the code and listed in README.md.

Usage:  python3 mirror_tasks/build_tasks.py            (writes mirror_tasks/out/)
Stdlib only.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "mirror_tasks", "out")

STAGES = ["W", "N1", "N2", "N3", "R"]

# CHOICE: split by whole night, so no night appears in two splits. The 3 shared
# nights (scored by all 5 annotators) are the test set. Dev = 3 unique nights.
DEV_NIGHTS = {"sub-28", "sub-47", "sub-9"}  # one per annotator group, picked once, fixed

SYSTEM_PROMPT = (
    "You are an expert sleep technologist scoring a polysomnography (PSG) recording "
    "with the AASM rules. Each epoch is 30 seconds. You get a text summary of the signal "
    "for one TARGET epoch and up to 3 minutes on each side, the time of night, and the "
    "automatic pre-score from YASA for the target epoch (YASA is often wrong on epochs "
    "it flags as uncertain).\n\n"
    "Decide the sleep stage of the TARGET epoch. First give your reasons as 2 to 5 short "
    "bullet points; each names what you see and in which epochs. Then end your reply with "
    "exactly one line of the form <stage>X</stage>, where X is one of W, N1, N2, N3, R."
)
CONTEXT = 6  # CHOICE: 3 minutes = 6 epochs on each side (plan, short version, section 1)
EASY_SEED = 7


# ---------------------------------------------------------------- loading

def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_night(night):
    d = os.path.join(DATA, "dataset", night)
    feats = {int(r["epoch"]): r for r in read_tsv(os.path.join(d, f"{night}_epoch_features.tsv"))}
    yasa = {int(r["epoch"]): r for r in read_tsv(os.path.join(d, f"{night}_yasa.tsv"))}
    emg = sorted(float(r["emg_rms"]) for r in feats.values() if r["emg_rms"])
    return {"feats": feats, "yasa": yasa, "emg_median": emg[len(emg) // 2]}


def load_events(annotator, night):
    files = sorted(
        glob.glob(os.path.join(DATA, "study", "sessions", annotator, night, "session-*.jsonl")),
        key=lambda p: int(re.search(r"session-(\d+)", p).group(1)),
    )
    events = []
    for k, path in enumerate(files, 1):
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                e["_session"] = k
                events.append(e)
    return events


# ---------------------------------------------------------------- stage masking

def _stage_pattern():
    pb = json.load(open(os.path.join(DATA, "study", "phrasebank.json")))
    conf = pb["asr_confusions"]
    words = [
        r"n ?[123]", r"stage (?:one|two|three|1|2|3|w|r)", r"n (?:one|two|three|to)",
        r"wake(?:fulness)?", r"awake", r"rem(?: sleep)?", r"non ?rem", r"nrem",
        r"(?:stage )?r", r"w",
    ]
    for key in ("n1", "n2", "n3", "rem", "nonrem"):
        words += [re.escape(v) for v in conf.get(key, [])]
    # CHOICE: plural "REMs" / "rem's" (rapid eye movements, an observation) are kept;
    # the singular stage word is masked. "w"/"r" are masked only as whole words.
    alt = "|".join(sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![\w'])(?:{alt})(?![\w'])(?!s\b)", re.IGNORECASE)


STAGE_RE = _stage_pattern()


# Stage names split by fillers or ASR noise ("stage okay two", "n boh three") and
# stage synonyms ("slow wave sleep") that the word list above misses.
SPLIT_RE = re.compile(
    r"(?<![\w'])(?:stage|n|\[STAGE\])(?:[ ,]+\w+){0,2}?[ ,]+(?:one|two|three|[123])(?![\w'])"
    r"|(?<![\w'])(?:slow[- ]wave sleep|sws|deep sleep|light sleep|paradoxical sleep)(?![\w'])",
    re.IGNORECASE,
)


def mask_stages(text):
    out, n = STAGE_RE.subn("[STAGE]", text)
    out, n2 = SPLIT_RE.subn("[STAGE]", out)
    return out, n + n2


# ---------------------------------------------------------------- trace rendering

def render_event(e, call_by_id, mask=False):
    """One line of an expert's episode, or None to skip. mask=True hides stage names."""
    _mask = mask_stages if mask else (lambda x: (x, 0))
    t = e["type"]
    if t == "transcript":
        text, n = _mask(e["text"].strip())
        return f'says: "{text}"', n
    if t == "tool_call":
        a, tool = e["args"], e["tool"]
        if tool == "zoom":
            return f"zooms to a {a['window_s']} s window", 0
        if tool == "toggle_channel":
            return f"{'shows' if a['visible'] else 'hides'} {a['channel']}", 0
        if tool == "set_scale":
            return f"sets scale of {a.get('channel', 'all')} to {a.get('uv_per_div')} uV/div", 0
        if tool == "apply_filter":
            return f"applies {a['kind']} {a['hz']} Hz filter on {a['channel']}", 0
        if tool == "show_spectrogram":
            return f"opens the spectrogram of {a.get('channel', '?')}", 0
        if tool == "mark_event":
            ch = f" on {a['channel']}" if a.get("channel") else ""
            return f"marks a {a['kind']} event at {a['onset_s']} s, {a['duration_s']} s long{ch}", 0
        if tool == "add_comment":  # comments are written after the label; cut before
            text, n = _mask(a["text"])
            return f'comments: "{text}"', n
        return None, 0  # navigation, measure (rendered from its result), undo
    if t == "tool_result":
        call = call_by_id.get(e["call_id"])
        if call and call["tool"] == "measure":
            a, r = call["args"], e["result"]
            return (
                f"measures {a['channel']} from {a['t0_s']} to {a['t1_s']} s: "
                f"{r['peak_to_peak_uv']} uV peak-to-peak, dominant {r['dominant_hz']} Hz"
            ), 0
        return None, 0
    if t == "ui" and e.get("kind") == "dwell" and e.get("duration_s", 0) >= 2 and e.get("channel"):
        return f"looks at {e['channel']} for {round(e['duration_s'])} s", 0
    return None, 0


def split_visits(events):
    """Attribute each event to the epoch on screen. CHOICE: speech is not tagged
    with an epoch, so we use the epoch of the last goto_epoch / next_flagged / pan
    result before it. A 'visit' is a run of events on the same epoch."""
    visits, cur, buf = [], None, []
    for e in events:
        if e["type"] == "tool_result":
            r = e.get("result") or {}
            new = r.get("epoch") if set(r) == {"epoch"} else (r.get("viewport") or {}).get("start_epoch")
            if new is not None and new != cur:
                if buf:
                    visits.append((cur, buf))
                cur, buf = new, []
                continue
        if e["type"] in ("session_start", "session_end", "pause"):
            continue
        buf.append(e)
    if buf:
        visits.append((cur, buf))
    return visits


def reasoning_for_epoch(visits, epoch, undone):
    """Events of the last visit in which `epoch` received an effective set_label,
    cut just before the first set_label of that visit. CHOICE: earlier visits to the
    same epoch are dropped; anything said after the label (comments, corrections)
    is dropped."""
    chosen = None
    for ep, evs in visits:
        if ep != epoch:
            continue
        if any(
            e["type"] == "tool_call" and e["tool"] == "set_label" and e["call_id"] not in undone
            for e in evs
        ):
            chosen = evs
    if chosen is None:
        return None
    cut = []
    for e in chosen:
        if e["type"] == "tool_call" and e["tool"] == "set_label":
            break
        cut.append(e)
    return cut


# ---------------------------------------------------------------- prompt rendering

FEAT_COLS = [
    ("rel_delta", "delta%"), ("rel_theta", "theta%"), ("rel_alpha", "alpha%"),
    ("rel_sigma", "sigma%"), ("rel_beta", "beta%"), ("slow_wave_pct", "SW%"),
    ("spindles", "spind"), ("k_complexes", "Kcx"), ("vertex_waves", "vertex"),
    ("sawtooth", "sawt"), ("rem_count", "REMs"), ("sem", "SEM"), ("emg_rms", "EMG"),
    ("arousal", "arous"), ("artifact", "artifact"),
]


def fmt_feat(r, col):
    v = r.get(col, "")
    if col.startswith("rel_") and v:
        return str(round(float(v) * 100))
    return v or "-"


def clock(lights_off, seconds):
    h, m = map(int, lights_off.split(":"))
    total = (h * 60 + m + int(seconds // 60)) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def time_of_night(meta, epoch):
    """CHOICE: time of night = clock time (lights-off + elapsed) and time since
    lights off. BOAS recordings start at lights off."""
    s = epoch * 30
    h, m = int(s // 3600), int(s % 3600 // 60)
    return clock(meta["lights_off"], s), f"{h} h {m:02d} min after lights off (recording lasts {meta['hours']} h)"


def patient(meta):
    age = f"{meta['age']}-year-old" if meta.get("age") not in (None, "", "None") else "age not recorded,"
    sex = {"F": "female", "M": "male"}.get(meta.get("sex"), "sex not recorded")
    return f"{age} {sex}"


def window(nd, epoch):
    eps = [e for e in range(epoch - CONTEXT, epoch + CONTEXT + 1) if e in nd["feats"]]
    return eps, epoch - eps[0], eps[-1] - epoch


def render_prompt(meta, nd, epoch, flagged):
    eps, before, after = window(nd, epoch)
    clk, since = time_of_night(meta, epoch)
    edge = ""
    if before < CONTEXT:
        edge += f" The recording starts {before} epoch(s) before the target."
    if after < CONTEXT:
        edge += f" The recording ends {after} epoch(s) after the target."
    y = nd["yasa"][epoch]
    probs = ", ".join(f"{s} {float(y['p_' + s]):.2f}" for s in STAGES)
    lines = [
        f"Patient: {patient(meta)}. Chin EMG median over the whole night: {nd['emg_median']} uV.",
        f"TARGET epoch: {epoch}, at {clk}, {since}.",
        f"You see {before} epochs before and {after} after it (30 s each).{edge}",
        f"YASA pre-score for the TARGET epoch: {y['yasa_stage']} with confidence {float(y['confidence']):.2f}"
        f"{' (flagged as uncertain)' if flagged else ''}. YASA probabilities: {probs}.",
        "",
        "Signal descriptors per epoch (band powers are % of 0.5-30 Hz power on C4; SW% = share of the "
        "epoch covered by detected slow waves; spind, Kcx, vertex, sawt, REMs, SEM = detections in the "
        "epoch; EMG = chin RMS in uV; arous = arousal detected; Kcx, vertex, sawt, SEM, arous and "
        "artifact are simple heuristics):",
        "",
        "| epoch | time | " + " | ".join(h for _, h in FEAT_COLS) + " |",
        "|" + "---|" * (len(FEAT_COLS) + 2),
    ]
    # CHOICE: no label of any kind for the context epochs, not even YASA's: 82% of
    # flagged epochs share the previous epoch's stage, so a neighbour's label is
    # nearly the answer. YASA's pre-score is shown for the target only, as on screen.
    for ep in eps:
        r = nd["feats"][ep]
        rel = "**TARGET**" if ep == epoch else f"{ep - epoch:+d}"
        lines.append(f"| {rel} | {clock(meta['lights_off'], ep * 30)} | "
                     + " | ".join(fmt_feat(r, c) for c, _ in FEAT_COLS) + " |")
    lines += ["", "What is the sleep stage of the TARGET epoch? Give your reasons, then <stage>X</stage>."]
    return "\n".join(lines)


# ---------------------------------------------------------------- expert episodes

def expert_episodes(assign):
    """{(night, epoch): [{annotator, label, notes}]} for every epoch an annotator
    labelled by hand. Notes are raw (unmasked) and stop at the label."""
    out = defaultdict(list)
    for annotator, nights in sorted(assign["assignment"].items()):
        for night in nights:
            events = load_events(annotator, night)
            call_by_id = {e["call_id"]: e for e in events if e["type"] == "tool_call"}
            undone = {e["result"]["undone_call_id"] for e in events
                      if e["type"] == "tool_result" and "undone_call_id" in (e.get("result") or {})}
            visits = split_visits(events)
            for row in read_tsv(os.path.join(DATA, "study", "annotations", f"{annotator}_{night}.tsv")):
                if row["source"] != "human":
                    continue
                epoch = int(row["epoch"])
                cut = reasoning_for_epoch(visits, epoch, undone) or []
                notes = [l for l in (render_event(e, call_by_id)[0] for e in cut) if l]
                out[(night, epoch)].append({"annotator": annotator, "label": row["final_stage"], "notes": notes})
    return out


# ---------------------------------------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    meta_by_night = {n["night"]: n for n in json.load(open(os.path.join(DATA, "dataset", "nights.json")))}
    assign = json.load(open(os.path.join(DATA, "study", "assignment.json")))
    shared = set(assign["shared_nights"])
    experts = expert_episodes(assign)
    rng = random.Random(EASY_SEED)
    tasks, skipped = [], Counter()

    for night in sorted(meta_by_night, key=lambda n: int(n.split("-")[1])):
        meta, nd = meta_by_night[night], load_night(night)
        split = "test" if night in shared else "dev" if night in DEV_NIGHTS else "train"
        valid = [e for e, r in sorted(nd["feats"].items()) if r["stage_true"] in STAGES]
        skipped["consensus_not_a_stage"] += len(nd["feats"]) - len(valid)
        flagged = [e for e in valid if nd["yasa"][e]["flagged"] == "1"]
        unflagged = [e for e in valid if nd["yasa"][e]["flagged"] != "1"]
        # CHOICE: easy set = as many random unflagged epochs as the night has flagged ones
        easy = sorted(rng.sample(unflagged, min(len(flagged), len(unflagged))))
        for set_name, epochs in (("hard", flagged), ("easy", easy)):
            for epoch in epochs:
                y = nd["yasa"][epoch]
                eps, before, after = window(nd, epoch)
                clk, _ = time_of_night(meta, epoch)
                tasks.append({
                    "id": f"{night}/e{epoch}",
                    "split": split,
                    "set": set_name,
                    "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": render_prompt(meta, nd, epoch, set_name == "hard")}],
                    "answer": nd["feats"][epoch]["stage_true"],
                    "info": {
                        "night": night, "epoch": epoch, "flagged": set_name == "hard",
                        "clock": clk, "hours_after_lights_off": round(epoch * 30 / 3600, 2),
                        "context_before": before, "context_after": after,
                        "yasa_stage": y["yasa_stage"], "yasa_conf": float(y["confidence"]),
                        "experts": experts.get((night, epoch), []),
                    },
                })

    with open(os.path.join(OUT, "tasks_all.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    # CHOICE: a small fixed evaluation set for LLM baselines, from the test nights:
    # hard = up to 30 flagged epochs per consensus stage (so rare stages are not
    # swamped by N2), easy = 60 random easy-set epochs. Seeded.
    rng = random.Random(42)
    test = [t for t in tasks if t["split"] == "test"]
    picked = []
    for s in STAGES:
        pool = sorted((t for t in test if t["set"] == "hard" and t["answer"] == s), key=lambda t: t["id"])
        rng.shuffle(pool)
        picked += pool[:30]
    easy_pool = sorted((t for t in test if t["set"] == "easy"), key=lambda t: t["id"])
    rng.shuffle(easy_pool)
    picked += easy_pool[:60]
    with open(os.path.join(OUT, "eval_small.jsonl"), "w") as f:
        for t in picked:
            f.write(json.dumps(t) + "\n")

    def count(ts, key):
        return dict(Counter(key(t) for t in ts))

    summary = {
        "n_tasks": len(tasks),
        "by_set": count(tasks, lambda t: t["set"]),
        "by_set_and_split": count(tasks, lambda t: f"{t['set']}/{t['split']}"),
        "hard_by_answer": count([t for t in tasks if t["set"] == "hard"], lambda t: t["answer"]),
        "easy_by_answer": count([t for t in tasks if t["set"] == "easy"], lambda t: t["answer"]),
        "hard_with_expert_notes": sum(bool(t["info"]["experts"]) for t in tasks if t["set"] == "hard"),
        "short_context": sum(t["info"]["context_before"] < CONTEXT or t["info"]["context_after"] < CONTEXT for t in tasks),
        "eval_small": {"n": len(picked), "by_set": count(picked, lambda t: t["set"]),
                       "hard_by_answer": count([t for t in picked if t["set"] == "hard"], lambda t: t["answer"])},
        "skipped": dict(skipped),
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
