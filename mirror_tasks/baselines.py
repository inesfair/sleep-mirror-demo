#!/usr/bin/env python3
"""Score reference baselines on the questions (no LLM needed).

  YASA            YASA's pre-score for the target epoch (the model sees it too)
  Simulated expert  each simulated annotator's own final label (hard set only:
                  the annotators did not review unflagged epochs)
  Always N2       the most common stage
  Feature model   gradient-boosted trees on the same numbers the LLM sees (the
                  13-epoch window + YASA's probabilities for the target), trained on
                  every epoch of the train nights, scored on dev and test nights

Shortcut check (not allowed in the questions, shown to explain why):
  Previous epoch's consensus label, and previous epoch's YASA stage.

Optionally also scores LLM prediction files written by run_llm.py:
  python3 mirror_tasks/baselines.py --preds mirror_tasks/out/preds_<model>.jsonl

Writes mirror_tasks/out/baselines.md. Needs scikit-learn for the feature model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tasks import CONTEXT, OUT, load_night  # noqa: E402
from reward import STAGES, parse_stage  # noqa: E402

FEATS = ["rel_delta", "rel_theta", "rel_alpha", "rel_sigma", "rel_beta", "slow_wave_pct",
         "spindles", "k_complexes", "vertex_waves", "sawtooth", "rem_count", "sem", "arousal"]


def load(path):
    return [json.loads(l) for l in open(path)]


def metrics(pairs):
    """pairs: (pred, truth). Accuracy and balanced accuracy (mean per-stage recall
    over the stages present)."""
    if not pairs:
        return None
    rec = {}
    for s in STAGES:
        sub = [p for p, t in pairs if t == s]
        if sub:
            rec[s] = sum(p == s for p in sub) / len(sub)
    return {"n": len(pairs), "acc": sum(p == t for p, t in pairs) / len(pairs),
            "bal": sum(rec.values()) / len(rec), "recall": rec}


def feature_vector(nd, epoch):
    v = []
    for ep in range(epoch - CONTEXT, epoch + CONTEXT + 1):
        r = nd["feats"].get(ep)
        if r is None:  # outside the recording
            v += [0.0] * (len(FEATS) + 3)
            continue
        v += [float(r[c] or 0) for c in FEATS]
        v.append(float(r["emg_rms"] or 0) / max(nd["emg_median"], 1e-6))
        v.append(0.0 if r["artifact"] in ("", "none") else 1.0)
        v.append(1.0)  # present
    y = nd["yasa"][epoch]
    v += [float(y["p_" + s]) for s in STAGES]
    v.append(epoch * 30 / 3600)  # time of night
    return v


def feature_model(tasks, cache):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y = [], []
    for night in sorted({t["info"]["night"] for t in tasks if t["split"] == "train"}):
        nd = cache[night]
        for ep, r in nd["feats"].items():
            if r["stage_true"] in STAGES:
                X.append(feature_vector(nd, ep))
                y.append(r["stage_true"])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         class_weight="balanced", random_state=0)
    clf.fit(X, y)
    ev = [t for t in tasks if t["split"] != "train"]
    preds = clf.predict([feature_vector(cache[t["info"]["night"]], t["info"]["epoch"]) for t in ev])
    return {t["id"]: p for t, p in zip(ev, preds)}


def row(name, m):
    if m is None:
        return f"| {name} | - | - | - |" + " - |" * len(STAGES)
    rec = " | ".join(f"{m['recall'][s]:.2f}" if s in m["recall"] else "-" for s in STAGES)
    return f"| {name} | {m['n']} | {m['bal']:.2f} | {m['acc']:.2f} | {rec} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="*", default=[], help="prediction files from run_llm.py")
    args = ap.parse_args()

    tasks = load(os.path.join(OUT, "tasks_all.jsonl"))
    small = {t["id"] for t in load(os.path.join(OUT, "eval_small.jsonl"))}
    cache = {n: load_night(n) for n in sorted({t["info"]["night"] for t in tasks})}
    fm = feature_model(tasks, cache)

    def prev(t, kind):
        nd, ep = cache[t["info"]["night"]], t["info"]["epoch"] - 1
        if ep not in nd["feats"]:
            return None
        return nd["feats"][ep]["stage_true"] if kind == "consensus" else nd["yasa"][ep]["yasa_stage"]

    llm = []
    for path in args.preds:
        preds = {r["id"]: parse_stage(r["completion"]) or "none" for r in load(path)}
        llm.append((os.path.basename(path).removeprefix("preds_").removesuffix(".jsonl"), preds))

    def pairs_for(ts, f):
        return [(p, t["answer"]) for t in ts if (p := f(t)) is not None]

    def expert_pairs(ts):
        return [(e["label"], t["answer"]) for t in ts for e in t["info"]["experts"]]

    slices = [
        ("Hard set (flagged epochs), test nights", lambda t: t["set"] == "hard" and t["split"] == "test"),
        ("Easy set (random unflagged epochs), test nights", lambda t: t["set"] == "easy" and t["split"] == "test"),
        ("Hard set, dev nights", lambda t: t["set"] == "hard" and t["split"] == "dev"),
        ("eval_small, hard part (stage-balanced, test nights)", lambda t: t["id"] in small and t["set"] == "hard"),
        ("eval_small, easy part (test nights)", lambda t: t["id"] in small and t["set"] == "easy"),
    ]
    head = ("| system | n | balanced acc | accuracy | " + " | ".join(f"recall {s}" for s in STAGES)
            + " |\n|" + "---|" * (4 + len(STAGES)))
    out = ["# Baselines", "",
           "Ground truth = BOAS 3-scorer consensus. **Balanced accuracy** = average of the per-stage "
           "hit rates, so rare stages count as much as N2; it is the main number. Accuracy = share of "
           "exact matches. n = number of answers scored (for the simulated experts: one per "
           "expert per epoch).", ""]
    for title, f in slices:
        ts = [t for t in tasks if f(t)]
        out += [f"## {title}", "", head,
                row("YASA (pre-score for the target)", metrics(pairs_for(ts, lambda t: t["info"]["yasa_stage"]))),
                row("Simulated experts' labels", metrics(expert_pairs(ts)) if ts and ts[0]["set"] == "hard" else None),
                row("Always N2", metrics(pairs_for(ts, lambda t: "N2"))),
                row("Feature model (trained on train nights)", metrics(pairs_for(ts, lambda t: fm.get(t["id"])))),
                ]
        for name, preds in llm:
            out.append(row(f"LLM {name}", metrics(pairs_for(ts, lambda t: preds.get(t["id"])))))
        out.append("")

    hard = [t for t in tasks if t["set"] == "hard"]
    out += ["## Why the questions show no labels for neighbouring epochs", "",
            "All flagged epochs, all 20 nights. These shortcuts are not available to the model.", "", head,
            row("Copy the previous epoch's consensus label", metrics(pairs_for(hard, lambda t: prev(t, "consensus")))),
            row("Copy the previous epoch's YASA stage", metrics(pairs_for(hard, lambda t: prev(t, "yasa")))),
            row("YASA for the epoch itself (shown to the model)", metrics(pairs_for(hard, lambda t: t["info"]["yasa_stage"]))),
            ""]
    text = "\n".join(out) + "\n"
    open(os.path.join(OUT, "baselines.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
