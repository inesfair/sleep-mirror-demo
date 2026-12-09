#!/usr/bin/env python3
"""Cut the simulated annotation sessions into small sleep-staging tasks with a
checkable answer.

One task = one epoch that one annotator scored by hand (every flagged epoch, plus
the confident YASA epochs they chose to correct). The model gets what the
annotator had on screen, summarised as text, and must answer the sleep stage.
The answer is checked against the 3-scorer BOAS consensus (`stage_true`).

Two variants of every task:
  obs        epoch descriptors of the epoch and its neighbours, YASA's pre-score,
             patient age/sex
  obs+trace  the same, plus the annotator's think-aloud and tool use for that
             epoch up to (not including) the moment they set the label, with every
             stage name masked as [STAGE] so the answer is not read off the text

Design choices are marked "CHOICE:" in the code and listed in README.md.

Usage:  python3 mirror_tasks/build_tasks.py            (writes mirror_tasks/out/)
Stdlib only.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "mirror_tasks", "out")

STAGES = ["W", "N1", "N2", "N3", "R"]

# CHOICE: split by night, so no night appears in two splits. The 3 shared nights
# (scored by all 5 annotators) are the test set: each test epoch then has 5
# different reasoning traces for the same ground truth. Dev = 3 unique nights.
DEV_NIGHTS = {"sub-28", "sub-47", "sub-9"}  # one per annotator group, picked once, fixed

SYSTEM_PROMPT = (
    "You are an expert sleep technologist scoring a polysomnography (PSG) recording "
    "with the AASM rules. Each epoch is 30 seconds. You get a text summary of what is "
    "on screen for one epoch and its neighbours, the automatic pre-score from YASA, "
    "and sometimes the notes of a human scorer who looked at the same epoch (their "
    "stage names are hidden as [STAGE]). The human notes can be wrong.\n\n"
    "Decide the stage of the TARGET epoch. Think briefly, then end your reply with "
    "exactly one line of the form <stage>X</stage>, where X is one of W, N1, N2, N3, R."
)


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

def render_event(e, call_by_id):
    """One line of the 'reasoning so far', or None to skip."""
    t = e["type"]
    if t == "transcript":
        text, n = mask_stages(e["text"].strip())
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
            text, n = mask_stages(a["text"])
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


def render_obs(night_meta, nd, epoch, flagged):
    lines = [
        f"Recording {night_meta['night']}: {night_meta['age']}-year-old {night_meta['sex']}. "
        f"Chin EMG median over the night: {nd['emg_median']} uV.",
        f"TARGET epoch: {epoch} (onset {epoch * 30} s){' - flagged by YASA as uncertain' if flagged else ''}.",
        "",
        "Epoch descriptors computed from the signal (band powers are % of 0.5-30 Hz power on C4; "
        "SW% = share of the epoch covered by detected slow waves; counts are detections in the epoch; "
        "EMG = chin RMS in uV; Kcx, vertex, sawt, SEM, arous, artifact are simple heuristics):",
        "",
        "| epoch | YASA (conf) | " + " | ".join(h for _, h in FEAT_COLS) + " |",
        "|" + "---|" * (len(FEAT_COLS) + 2),
    ]
    # CHOICE: show 2 epochs either side (scorers always look at context). Neighbours
    # show YASA's label, which is what the hypnogram on screen shows; consensus of
    # neighbours is never shown.
    for ep in range(epoch - 2, epoch + 3):
        r = nd["feats"].get(ep)
        y = nd["yasa"].get(ep)
        if r is None or y is None:
            continue
        mark = "**TARGET**" if ep == epoch else str(ep)
        lines.append(
            f"| {mark} | {y['yasa_stage']} ({float(y['confidence']):.2f}) | "
            + " | ".join(fmt_feat(r, c) for c, _ in FEAT_COLS) + " |"
        )
    y = nd["yasa"][epoch]
    probs = ", ".join(f"{s} {float(y['p_' + s]):.2f}" for s in STAGES)
    lines += ["", f"YASA probabilities for the target epoch: {probs}."]
    return "\n".join(lines)


def render_trace(lines):
    if not lines:
        return "The scorer's notes for this epoch: (the scorer set the label without saying or doing anything first)."
    return "The scorer's notes for this epoch, in order, up to the moment they chose a label:\n" + "\n".join(
        f"- {l}" for l in lines
    )


# ---------------------------------------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    nights_meta = {n["night"]: n for n in json.load(open(os.path.join(DATA, "dataset", "nights.json")))}
    assign = json.load(open(os.path.join(DATA, "study", "assignment.json")))
    shared = set(assign["shared_nights"])
    night_cache = {}
    tasks, skipped = [], Counter()

    for annotator, nights in sorted(assign["assignment"].items()):
        for night in nights:
            nd = night_cache.setdefault(night, load_night(night))
            split = "test" if night in shared else "dev" if night in DEV_NIGHTS else "train"
            events = load_events(annotator, night)
            call_by_id = {e["call_id"]: e for e in events if e["type"] == "tool_call"}
            undone = {e["result"]["undone_call_id"] for e in events
                      if e["type"] == "tool_result" and "undone_call_id" in (e.get("result") or {})}
            visits = split_visits(events)
            ann = read_tsv(os.path.join(DATA, "study", "annotations", f"{annotator}_{night}.tsv"))
            for row in ann:
                if row["source"] != "human":
                    continue
                epoch = int(row["epoch"])
                truth = nd["feats"][epoch]["stage_true"]
                if truth not in STAGES:  # CHOICE: drop disconnection epochs (no stage)
                    skipped["consensus_not_a_stage"] += 1
                    continue
                cut = reasoning_for_epoch(visits, epoch, undone)
                if cut is None:
                    skipped["no_label_visit_found"] += 1
                    continue
                trace_lines, n_masked = [], 0
                for e in cut:
                    line, n = render_event(e, call_by_id)
                    if line:
                        trace_lines.append(line)
                        n_masked += n
                flagged = row["flagged"] == "1"
                y = nd["yasa"][epoch]
                obs = render_obs(nights_meta[night], nd, epoch, flagged)
                base_id = f"{annotator}/{night}/e{epoch}"
                info = {
                    "annotator": annotator, "night": night, "epoch": epoch, "flagged": flagged,
                    "yasa_stage": y["yasa_stage"], "yasa_conf": float(y["confidence"]),
                    "annotator_label": row["final_stage"],
                    "n_trace_lines": len(trace_lines), "n_stage_mentions_masked": n_masked,
                    "n_speech_lines": sum(l.startswith("says") for l in trace_lines),
                }
                for variant, user in (
                    ("obs", obs + "\n\nWhat is the stage of the TARGET epoch?"),
                    ("obs+trace", obs + "\n\n" + render_trace(trace_lines)
                     + "\n\nWhat is the stage of the TARGET epoch?"),
                ):
                    tasks.append({
                        "id": f"{base_id}/{variant}",
                        "split": split,
                        "variant": variant,
                        "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": user}],
                        "answer": truth,
                        "info": info,
                    })

    with open(os.path.join(OUT, "tasks_all.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    # CHOICE: a fixed, small eval set for LLM baselines: up to 30 FLAGGED test-split
    # epochs per consensus stage (both variants), so rare stages are not swamped by
    # N2. Flagged only, because for corrected (unflagged) epochs the mere fact that
    # the annotator touched them tells you YASA was wrong (see README). Seeded.
    rng = random.Random(42)
    by_stage = defaultdict(list)
    for t in tasks:
        if t["split"] == "test" and t["variant"] == "obs" and t["info"]["flagged"]:
            by_stage[t["answer"]].append(t)
    picked, per_stage = [], 30
    for s in STAGES:
        pool = sorted(by_stage[s], key=lambda t: hashlib.md5(t["id"].encode()).hexdigest())
        rng.shuffle(pool)
        picked += pool[:per_stage]
    picked_ids = {t["id"].rsplit("/", 1)[0] for t in picked}
    eval_set = [t for t in tasks if t["split"] == "test" and t["id"].rsplit("/", 1)[0] in picked_ids]
    with open(os.path.join(OUT, "eval_small.jsonl"), "w") as f:
        for t in eval_set:
            f.write(json.dumps(t) + "\n")

    n_epochs = len(tasks) // 2
    summary = {
        "n_tasks": len(tasks), "n_scored_epochs": n_epochs,
        "by_split": Counter(t["split"] for t in tasks if t["variant"] == "obs"),
        "flagged": sum(t["info"]["flagged"] for t in tasks if t["variant"] == "obs"),
        "by_answer": Counter(t["answer"] for t in tasks if t["variant"] == "obs"),
        "eval_small": {"n_tasks": len(eval_set), "by_answer": Counter(t["answer"] for t in eval_set if t["variant"] == "obs")},
        "skipped": skipped,
        "empty_traces": sum(t["info"]["n_trace_lines"] == 0 for t in tasks if t["variant"] == "obs"),
        "stage_mentions_masked": sum(t["info"]["n_stage_mentions_masked"] for t in tasks if t["variant"] == "obs"),
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
