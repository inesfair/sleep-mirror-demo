#!/usr/bin/env python3
"""Score reference baselines on the tasks (no LLM needed).

  yasa          YASA's most likely stage (what the annotator saw as pre-score)
  annotator     the simulated annotator's own final label (the 'human' reference)
  always_N2     the most common stage
  feature_model gradient-boosted trees on the same numbers the LLM sees (target
                epoch + 2 neighbours, YASA probabilities), trained on the train
                nights only, evaluated on dev/test nights

Optionally also scores LLM prediction files written by run_llm.py:
  python3 mirror_tasks/baselines.py --preds mirror_tasks/out/preds_<model>.jsonl

Writes mirror_tasks/out/baselines.md. Needs numpy + scikit-learn for feature_model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tasks import DATA, OUT, load_night  # noqa: E402
from reward import STAGES, parse_stage  # noqa: E402


def load(path):
    return [json.loads(l) for l in open(path)]


def metrics(pairs):
    """pairs: list of (pred, truth). Accuracy, balanced accuracy (mean recall over the
    stages present), per-stage recall."""
    n = len(pairs)
    if n == 0:
        return {}
    acc = sum(p == t for p, t in pairs) / n
    rec = {}
    for s in STAGES:
        sub = [p for p, t in pairs if t == s]
        if sub:
            rec[s] = sum(p == s for p in sub) / len(sub)
    return {"n": n, "acc": acc, "bal_acc": sum(rec.values()) / len(rec), "recall": rec}


def feature_vector(nd, epoch):
    cols = ["rel_delta", "rel_theta", "rel_alpha", "rel_sigma", "rel_beta", "slow_wave_pct",
            "spindles", "k_complexes", "vertex_waves", "sawtooth", "rem_count", "sem", "arousal"]
    v = []
    for ep in range(epoch - 2, epoch + 3):
        r = nd["feats"].get(ep) or nd["feats"][epoch]
        v += [float(r[c] or 0) for c in cols]
        v.append(float(r["emg_rms"] or 0) / max(nd["emg_median"], 1e-6))
        v.append(0.0 if r["artifact"] in ("", "none") else 1.0)
        y = nd["yasa"].get(ep) or nd["yasa"][epoch]
        v += [float(y["p_" + s]) for s in STAGES]
    return v


def feature_model_preds(tasks):
    from sklearn.ensemble import HistGradientBoostingClassifier

    cache = {}
    def vec(t):
        i = t["info"]
        nd = cache.setdefault(i["night"], load_night(i["night"]))
        return feature_vector(nd, i["epoch"])

    # CHOICE: train on every *epoch* of the train nights (not just the annotated
    # ones) - this is the cheap supervised reference a sleep lab could build anyway.
    X, y = [], []
    for night in sorted({t["info"]["night"] for t in tasks if t["split"] == "train"}):
        nd = cache.setdefault(night, load_night(night))
        for ep, r in nd["feats"].items():
            if r["stage_true"] in STAGES:
                X.append(feature_vector(nd, ep))
                y.append(r["stage_true"])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)
    clf.fit(X, y)
    eval_tasks = [t for t in tasks if t["split"] != "train"]
    preds = clf.predict([vec(t) for t in eval_tasks])
    return {t["id"].rsplit("/", 1)[0]: p for t, p in zip(eval_tasks, preds)}


def fmt(m):
    if not m:
        return "| - | - | - |" + " - |" * len(STAGES)
    rec = " | ".join(f"{m['recall'][s]:.2f}" if s in m["recall"] else "-" for s in STAGES)
    return f"| {m['n']} | {m['acc']:.2f} | {m['bal_acc']:.2f} | {rec} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="*", default=[], help="prediction files from run_llm.py")
    args = ap.parse_args()

    tasks = load(os.path.join(OUT, "tasks_all.jsonl"))
    small_ids = {t["id"] for t in load(os.path.join(OUT, "eval_small.jsonl"))}
    obs = [t for t in tasks if t["variant"] == "obs"]  # one row per scored epoch
    fm = feature_model_preds(obs)

    systems = {
        "YASA (argmax)": lambda t: t["info"]["yasa_stage"],
        "Simulated annotator's label": lambda t: t["info"]["annotator_label"],
        "Always N2": lambda t: "N2",
        "Feature model (trained on train nights)": lambda t: fm.get(t["id"].rsplit("/", 1)[0]),
    }

    slices = {
        "test, all scored epochs": lambda t: t["split"] == "test",
        "test, flagged only": lambda t: t["split"] == "test" and t["info"]["flagged"],
        "test, corrected confident YASA epochs": lambda t: t["split"] == "test" and not t["info"]["flagged"],
        "eval_small (stage-balanced)": lambda t: t["id"] in small_ids,
        "dev": lambda t: t["split"] == "dev",
    }

    head = "| system | n | accuracy | balanced acc | " + " | ".join(f"recall {s}" for s in STAGES) + " |\n|" + "---|" * (4 + len(STAGES))
    out = ["# Baselines on the checkable sleep-staging tasks", "",
           "Ground truth = BOAS 3-scorer consensus. Accuracy = share of exact matches. "
           "Balanced accuracy = average of per-stage recall, so rare stages (N1, N3, W) count as much as N2.", ""]
    for sname, sf in slices.items():
        out += [f"## {sname}", "", head]
        for name, f in systems.items():
            pairs = [(f(t), t["answer"]) for t in obs if sf(t)]
            pairs = [(p, a) for p, a in pairs if p is not None]
            out.append(f"| {name} " + fmt(metrics(pairs)))
        for path in args.preds:
            preds = defaultdict(dict)
            for r in load(path):
                preds[r["variant"]][r["id"].rsplit("/", 1)[0]] = parse_stage(r["completion"])
            model = os.path.basename(path).removeprefix("preds_").removesuffix(".jsonl")
            for variant, pv in sorted(preds.items()):
                pairs = [(pv[k], t["answer"]) for t in obs if sf(t) and (k := t["id"].rsplit("/", 1)[0]) in pv]
                if pairs:
                    out.append(f"| LLM {model} [{variant}] " + fmt(metrics([(p or "none", a) for p, a in pairs])))
        out.append("")

    # how often the simulated annotator and YASA are right/wrong together on test
    test = [t for t in obs if t["split"] == "test"]
    c = Counter((t["info"]["annotator_label"] == t["answer"], t["info"]["yasa_stage"] == t["answer"]) for t in test)
    out += ["## Who is right on the test epochs", "",
            "| annotator right | YASA right | epochs |", "|---|---|---|"]
    for k in [(True, True), (True, False), (False, True), (False, False)]:
        out.append(f"| {k[0]} | {k[1]} | {c[k]} |")
    text = "\n".join(out) + "\n"
    open(os.path.join(OUT, "baselines.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
